"""A single voice conversation. This module has no HTTP/framework dependency."""
import logging
from dataclasses import dataclass

from app.contracts import (
    AnswerEvent, AudioEndEvent, AudioStartEvent, Component, DialogueEngine, DialogueReply, DialogueRequest, ErrorCode,
    ErrorEvent, EventSink, InputAudio, ModuleError, OutputAudio, Question, SpeechRecognizer,
    PCMOutputChunk, SpeechRequest, SpeechSynthesizer, Stage, StatusEvent, StreamingSpeechSynthesizer, Transcript, TranscriptEvent,
    Turn, TurnDoneEvent, require_result,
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
    def __init__(self, services: Services, history_turns: int, max_question_chars: int):
        self.services = services
        self.history_turns = history_turns
        self.max_question_chars = max_question_chars
        self._history: tuple[Turn, ...] = ()

    async def process(
        self, utterance: InputAudio | Question | Transcript, emit: EventSink, *, stream_audio: bool = False,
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
            request = DialogueRequest(question=question, history=self._history)
            reply = require_result(
                await self.services.dialogue.respond(request, progress), DialogueReply, Component.DIALOGUE,
            )
            await emit(AnswerEvent(text=reply.text, sources=reply.sources))
            turn = Turn(question=question.text, answer=reply.text)
            self._history = (*self._history, turn)[-self.history_turns:]
            await progress("synthesizing")
            speech_request = SpeechRequest(text=reply.text)
            if stream_audio:
                if not isinstance(self.services.tts, StreamingSpeechSynthesizer):
                    raise ModuleError(Component.TTS, ErrorCode.UNAVAILABLE)
                await emit(AudioStartEvent())
                try:
                    transmitted = False
                    async for chunk in self.services.tts.stream(speech_request):
                        await emit(require_result(chunk, PCMOutputChunk, Component.TTS))
                        transmitted = True
                    if not transmitted:
                        raise ModuleError(Component.TTS, ErrorCode.INVALID_RESPONSE)
                finally:
                    await emit(AudioEndEvent())
            else:
                audio = require_result(
                    await self.services.tts.synthesize(speech_request), OutputAudio, Component.TTS,
                )
                await emit(audio)
        except ModuleError as error:
            logger.warning("Conversation provider failure at %s: %s", stage, error)
            await emit(ErrorEvent(message=failure_message(stage, error)))
        except Exception:
            logger.exception("Conversation turn failed at %s", stage)
            await emit(ErrorEvent(message=failure_message(stage)))
        finally:
            await self.finish_turn(emit)

    @staticmethod
    async def finish_turn(emit: EventSink):
        await emit(StatusEvent(state="ready"))
        await emit(TurnDoneEvent())
