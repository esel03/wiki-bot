"""WebSocket v2: one microphone utterance at a time, partial ASR and streamed PCM."""
from pydantic import TypeAdapter

from app.contracts import (
    Component, ErrorEvent, EventSink, MAX_INPUT_SECONDS, ModuleError, PCMInputChunk,
    PartialTranscriptEvent, Question, RecognitionStream, SpeechCancel, SpeechEnd, SpeechStart, StatusEvent,
    StreamInputEvent, StreamingSpeechRecognizer, TextQuestionEvent, Transcript, require_result,
)
from app.session import VoiceSession, failure_message

INPUT_EVENT = TypeAdapter(StreamInputEvent)


class StreamingTurn:
    def __init__(self, session: VoiceSession, emit: EventSink):
        self.session = session
        self.emit = emit
        self.recognition = None
        self.capturing = False
        self.failure = None
        self.bytes_received = 0
        self.last_partial = ""

    async def close_stream(self):
        if self.recognition:
            try:
                await self.recognition.close()
            finally:
                self.recognition = None

    async def handle(self, payload: str | bytes):
        if isinstance(payload, bytes):
            await self.feed(payload)
            return
        try:
            event = INPUT_EVENT.validate_json(payload)
        except ValueError:
            await self.emit(ErrorEvent(message="Некорректное сообщение диалога."))
            return
        if isinstance(event, SpeechStart):
            if self.capturing:
                return
            self.capturing = True
            self.failure = None
            self.bytes_received = 0
            self.last_partial = ""
            try:
                provider = self.session.services.stt
                if not isinstance(provider, StreamingSpeechRecognizer):
                    raise ValueError("Streaming recognizer unavailable")
                self.recognition = require_result(await provider.open_stream(), RecognitionStream, Component.STT)
            except (ModuleError, ValueError):
                self.failure = failure_message("transcribing")
        elif isinstance(event, SpeechEnd):
            if not self.capturing:
                await self.session.finish_turn(self.emit)
                return
            self.capturing = False
            await self.emit(StatusEvent(state="transcribing"))
            try:
                if self.failure:
                    await self.emit(ErrorEvent(message=self.failure))
                    await self.session.finish_turn(self.emit)
                    return
                result = require_result(await self.recognition.finish(), Transcript, Component.STT)
            except ModuleError as error:
                await self.emit(ErrorEvent(message=failure_message("transcribing", error)))
                await self.session.finish_turn(self.emit)
                return
            finally:
                await self.close_stream()
            await self.session.process(result, self.emit, stream_audio=True)
        elif isinstance(event, SpeechCancel):
            self.capturing = False
            await self.close_stream()
            await self.emit(ErrorEvent(message="Запись отменена."))
            await self.session.finish_turn(self.emit)
        elif isinstance(event, TextQuestionEvent) and not self.capturing:
            await self.session.process(Question(text=event.text), self.emit, stream_audio=True)

    async def feed(self, data: bytes):
        if not self.capturing or self.failure:
            return
        try:
            chunk = PCMInputChunk(data)
            self.bytes_received += len(data)
            if self.bytes_received > 32000 * MAX_INPUT_SECONDS:
                raise ValueError("Speech exceeds limit")
            recognized = require_result(await self.recognition.feed(chunk), Transcript, Component.STT)
            partial = recognized.text[:self.session.max_question_chars]
            if partial and partial != self.last_partial:
                self.last_partial = partial
                await self.emit(PartialTranscriptEvent(text=partial))
        except (ModuleError, ValueError):
            self.failure = "Не удалось обработать запись. Попробуй более короткий вопрос."
            await self.close_stream()
