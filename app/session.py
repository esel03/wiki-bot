"""A single voice conversation. This module has no HTTP/framework dependency."""
import asyncio
import logging
from contextlib import aclosing
from dataclasses import dataclass

from app.contracts import (
    AnswerEvent, AudioEndEvent, AudioStartEvent, Component, DialogueEngine, DialogueReply, DialogueRequest, ErrorCode,
    ErrorEvent, EventSink, InputAudio, InterruptedTurn, MAX_ANSWER_CHARS, MAX_ANSWER_FRAGMENTS, ModuleError, OutputAudio,
    PartialAnswerEvent, Progress, Question, Source, SpeechRecognizer, PCMOutputChunk, SpeechRequest,
    SegmentEndEvent, SegmentStartEvent, SpeechSynthesizer, Stage, StatusEvent, StreamingDialogueEngine, StreamingSpeechSynthesizer,
    Transcript, TranscriptEvent, Turn, TurnDoneEvent, require_result,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Services:
    stt: SpeechRecognizer
    tts: SpeechSynthesizer
    dialogue: DialogueEngine


def failure_message(stage: Stage, error: ModuleError | None = None) -> str:
    if error and error.component == Component.KNOWLEDGE and error.code == ErrorCode.ACCESS_DENIED:
        return "Википедия ограничила доступ. Проверь настройки User-Agent."
    return {
        "transcribing": "Распознавание речи сейчас недоступно. Попробуй ещё раз.",
        "planning": "Языковая модель сейчас не ответила. Попробуй ещё раз.",
        "searching": "Википедия сейчас недоступна. Попробуй ещё раз.",
        "answering": "Не удалось подготовить ответ. Попробуй ещё раз.",
        "synthesizing": "Не удалось озвучить ответ. Текст доступен выше.",
    }.get(stage, "Не удалось обработать вопрос. Попробуй ещё раз.")


class VoiceSession:
    def __init__(self, services: Services, history_turns: int, max_question_chars: int, *, stream_answer: bool = False):
        self.services = services
        self.history_turns = history_turns
        self.max_question_chars = max_question_chars
        self.stream_answer = stream_answer
        self._history: tuple[Turn, ...] = ()
        self._interrupted: InterruptedTurn | None = None

    def remember(self, question: str, answer: str):
        self._retain_interruption()
        self._history = (*self._history, Turn(question=question, answer=answer))[-self.history_turns:]
        self._interrupted = None

    def remember_interruption(self, question: str, heard_text: str):
        self._retain_interruption()
        self._interrupted = InterruptedTurn(question=question, heard_text=heard_text)

    def _retain_interruption(self):
        if self._interrupted and self._interrupted.heard_text:
            turn = Turn(question=self._interrupted.question, answer=self._interrupted.heard_text)
            self._history = (*self._history, turn)[-self.history_turns:]

    async def process(
        self, utterance: InputAudio | Question | Transcript, emit: EventSink, *, stream_audio: bool = False,
        playback_tracking: bool = False,
    ) -> None:
        stage: Stage = "ready"

        async def progress(state: Stage):
            nonlocal stage
            stage = state
            await emit(StatusEvent(state=state))

        try:
            if isinstance(utterance, InputAudio):
                await progress("transcribing")
                recognized = require_result(
                    await self.services.stt.transcribe(utterance), Transcript, Component.STT,
                )
                question_text = recognized.text.strip()
            else:
                question_text = utterance.text
            if not question_text or len(question_text) > self.max_question_chars:
                await emit(ErrorEvent(message="Не удалось разобрать вопрос. Попробуй ещё раз."))
                return
            question = Question(text=question_text)
            await emit(TranscriptEvent(text=question.text))
            request = DialogueRequest(question=question, history=self._history, interrupted=self._interrupted)
            if stream_audio and self.stream_answer and isinstance(self.services.dialogue, StreamingDialogueEngine):
                await self._progressive_reply(request, progress, emit, playback_tracking=playback_tracking)
                return
            reply = require_result(
                await self.services.dialogue.respond(request, progress), DialogueReply, Component.DIALOGUE,
            )
            await emit(AnswerEvent(text=reply.text, sources=reply.sources))
            if not playback_tracking:
                self.remember(question.text, reply.text)
            await progress("synthesizing")
            speech_request = SpeechRequest(text=reply.text)
            if stream_audio:
                if not isinstance(self.services.tts, StreamingSpeechSynthesizer):
                    raise ModuleError(Component.TTS, ErrorCode.UNAVAILABLE)
                await emit(AudioStartEvent())
                try:
                    await self._stream_pcm(speech_request, emit, index=1 if playback_tracking else None)
                finally:
                    await emit(AudioEndEvent())
            else:
                audio = require_result(
                    await self.services.tts.synthesize(speech_request), OutputAudio, Component.TTS,
                )
                await emit(audio)
        except ModuleError as error:
            logger.warning("Conversation provider failure at %s: %s", stage, error)
            if stage == "synthesizing" and error.component != Component.TTS:
                stage = "answering"
            await emit(ErrorEvent(message=failure_message(stage, error)))
        except Exception:
            logger.exception("Conversation turn failed at %s", stage)
            await emit(ErrorEvent(message=failure_message(stage)))
        finally:
            await self.finish_turn(emit)

    async def _stream_pcm(self, request: SpeechRequest, emit: EventSink, *, index: int | None = None):
        tts = self.services.tts
        if not isinstance(tts, StreamingSpeechSynthesizer):
            raise ModuleError(Component.TTS, ErrorCode.UNAVAILABLE)
        if index is not None:
            await emit(SegmentStartEvent(index=index, text=request.text))
        transmitted = False
        audio = tts.stream(request)
        try:
            async for chunk in audio:
                await emit(require_result(chunk, PCMOutputChunk, Component.TTS))
                transmitted = True
        finally:
            close = getattr(audio, "aclose", None)
            if close is not None:
                await close()
        if not transmitted:
            raise ModuleError(Component.TTS, ErrorCode.INVALID_RESPONSE)
        if index is not None:
            await emit(SegmentEndEvent(index=index))

    async def _progressive_reply(self, request: DialogueRequest, progress: Progress, emit: EventSink, *, playback_tracking: bool):
        dialogue = self.services.dialogue
        assert isinstance(dialogue, StreamingDialogueEngine)
        # At most eight accepted fragments; synthesis consumes the queue in order
        # while the producer continues reading the model's SSE response.
        queue: asyncio.Queue[DialogueReply | None] = asyncio.Queue()
        send_lock = asyncio.Lock()

        async def send(event):
            async with send_lock:
                await emit(event)

        async def report(state):
            async with send_lock:
                await progress(state)

        async def produce():
            fragments: list[str] = []
            sources: dict[tuple[str, str], Source] = {}
            try:
                async with aclosing(dialogue.stream_reply(request, report)) as stream:
                    async for value in stream:
                        fragment = require_result(value, DialogueReply, Component.DIALOGUE)
                        fragments.append(fragment.text)
                        text = " ".join(fragments)
                        for source in fragment.sources:
                            sources[(source.title, source.url)] = source
                        if len(fragments) > MAX_ANSWER_FRAGMENTS or len(text) > MAX_ANSWER_CHARS or len(sources) > 3:
                            raise ModuleError(Component.DIALOGUE, ErrorCode.INVALID_RESPONSE)
                        await send(PartialAnswerEvent(text=text))
                        queue.put_nowait(fragment)
                if not fragments:
                    raise ModuleError(Component.DIALOGUE, ErrorCode.INVALID_RESPONSE)
                reply = DialogueReply(text=" ".join(fragments), sources=tuple(sources.values()))
                await send(AnswerEvent(text=reply.text, sources=reply.sources))
                if not playback_tracking:
                    self.remember(request.question.text, reply.text)
            finally:
                queue.put_nowait(None)

        producer = asyncio.create_task(produce())
        started = False
        failure = None
        index = 0
        try:
            while (fragment := await queue.get()) is not None:
                if failure:
                    continue
                if not started:
                    await report("synthesizing")
                    await send(AudioStartEvent())
                    started = True
                try:
                    index += 1
                    await self._stream_pcm(SpeechRequest(text=fragment.text), send, index=index if playback_tracking else None)
                except ModuleError as error:
                    failure = error
            await producer
            if failure:
                raise failure
        finally:
            if not producer.done():
                producer.cancel()
            await asyncio.gather(producer, return_exceptions=True)
            if started:
                await send(AudioEndEvent())

    @staticmethod
    async def finish_turn(emit: EventSink):
        await emit(StatusEvent(state="ready"))
        await emit(TurnDoneEvent())
