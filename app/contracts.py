"""Provider-independent contracts, including the version 1 browser protocol."""
import io
import struct
import wave
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Literal, Protocol, TypeVar, runtime_checkable
from urllib.parse import urlsplit

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_QUESTION_CHARS = 2000
MAX_INPUT_SECONDS = 60
MAX_INPUT_BYTES = 2_000_000
MAX_ANSWER_CHARS = 1000
MAX_ANSWER_FRAGMENTS = 8


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


def nonempty(value: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError("Text must not be empty")
    return value


def web_url(value: str) -> str:
    parsed = urlsplit(value)
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Expected an absolute HTTP(S) URL")
    return value


QuestionText = Annotated[str, AfterValidator(nonempty), Field(max_length=MAX_QUESTION_CHARS)]
AnswerText = Annotated[str, AfterValidator(nonempty), Field(max_length=MAX_ANSWER_CHARS)]
SearchText = Annotated[str, AfterValidator(nonempty), Field(max_length=300)]
WebURL = Annotated[str, AfterValidator(web_url)]
PageID = Annotated[int, Field(gt=0)]


def validate_wav(data: bytes, sample_rate: int, max_seconds: int, max_bytes: int) -> None:
    if type(data) is not bytes or len(data) > max_bytes:
        raise ValueError("Invalid audio payload size or type")
    try:
        with wave.open(io.BytesIO(data), "rb") as audio:
            frames = audio.getnframes()
            if (
                audio.getnchannels() != 1
                or audio.getsampwidth() != 2
                or audio.getframerate() != sample_rate
                or audio.getcomptype() != "NONE"
                or not 0 < frames <= sample_rate * max_seconds
                or len(audio.readframes(frames)) != frames * 2
            ):
                raise ValueError("Invalid PCM WAV format or duration")
    except (wave.Error, EOFError, struct.error) as error:
        raise ValueError("Invalid WAV container") from error


@dataclass(frozen=True, slots=True)
class InputAudio:
    """Complete PCM16 little-endian WAV, mono, 16 kHz, maximum 60 seconds."""
    data: bytes

    def __post_init__(self):
        validate_wav(self.data, 16000, MAX_INPUT_SECONDS, MAX_INPUT_BYTES)


@dataclass(frozen=True, slots=True)
class OutputAudio:
    """Complete PCM16 little-endian WAV, mono, 24 kHz, maximum 300 seconds."""
    data: bytes

    def __post_init__(self):
        validate_wav(self.data, 24000, 300, 14_500_000)


def validate_pcm(data: bytes, max_bytes: int):
    if type(data) is not bytes or not 0 < len(data) <= max_bytes or len(data) % 2:
        raise ValueError("Invalid PCM chunk")


@dataclass(frozen=True, slots=True)
class PCMInputChunk:
    """Raw PCM16 little endian, mono 16 kHz, at most two seconds per frame."""
    data: bytes

    def __post_init__(self):
        validate_pcm(self.data, 64000)


@dataclass(frozen=True, slots=True)
class PCMOutputChunk:
    """Raw PCM16 little endian, mono 24 kHz, at most two seconds per frame."""
    data: bytes

    def __post_init__(self):
        validate_pcm(self.data, 96000)


@dataclass(frozen=True, slots=True)
class UtteranceStarted:
    audio: PCMInputChunk


@dataclass(frozen=True, slots=True)
class UtteranceAudio:
    audio: PCMInputChunk


@dataclass(frozen=True, slots=True)
class UtteranceEnded:
    pass


@dataclass(frozen=True, slots=True)
class UtteranceLimit:
    pass


UtteranceSignal = UtteranceStarted | UtteranceAudio | UtteranceEnded | UtteranceLimit


class VoiceActivityDetector(Protocol):
    """One 32 ms PCM16/16 kHz frame; independent recurrent state per conversation."""

    def probability(self, frame: PCMInputChunk) -> float: ...


class UtteranceDetector(Protocol):
    """Continuous input, ordered speech-boundary and speech-audio signals."""

    def feed(self, chunk: PCMInputChunk, *, assistant_active: bool = False) -> tuple[UtteranceSignal, ...]: ...


DetectorFactory = Callable[[], UtteranceDetector]


class Question(ContractModel):
    text: QuestionText


class Transcript(ContractModel):
    # Empty text explicitly means no intelligible speech was recognized.
    text: str

    @field_validator("text")
    @classmethod
    def normalized(cls, value: str) -> str:
        return value.strip()


class SpeechRequest(ContractModel):
    text: AnswerText


class Source(ContractModel):
    title: Annotated[str, AfterValidator(nonempty)]
    url: WebURL


class Page(Source):
    id: PageID
    excerpt: Annotated[str, AfterValidator(nonempty), Field(max_length=12000)]


class SearchRequest(ContractModel):
    query: SearchText


class SearchResult(ContractModel):
    pages: Annotated[tuple[Page, ...], Field(max_length=3)]

    @model_validator(mode="after")
    def unique_pages(self):
        if len({page.id for page in self.pages}) != len(self.pages):
            raise ValueError("Duplicate page IDs")
        return self


class Turn(ContractModel):
    question: QuestionText
    answer: AnswerText


class InterruptedTurn(ContractModel):
    question: QuestionText
    heard_text: Annotated[str, Field(max_length=MAX_ANSWER_CHARS)]


class DialogueRequest(ContractModel):
    question: Question
    history: tuple[Turn, ...]
    interrupted: InterruptedTurn | None = None


class AnswerRequest(DialogueRequest):
    pages: Annotated[tuple[Page, ...], Field(min_length=1, max_length=3)]

    @field_validator("pages")
    @classmethod
    def unique_pages(cls, pages: tuple[Page, ...]) -> tuple[Page, ...]:
        if len({page.id for page in pages}) != len(pages):
            raise ValueError("Duplicate page IDs")
        return pages


class Plan(ContractModel):
    # Deliberately keep the JSON structure supported by llama.cpp output schemas.
    action: Literal["search", "clarify", "off_topic", "social"]
    query: str
    reply: str

    @model_validator(mode="after")
    def consistent_action(self):
        if self.action == "search":
            if not self.query.strip() or len(self.query.strip()) > 300 or self.reply.strip():
                raise ValueError("Search requires a query and an empty reply")
        elif self.query.strip() or not self.reply.strip() or len(self.reply.strip()) > 800:
            raise ValueError("Non-search actions require a reply and an empty query")
        return self


class Answer(ContractModel):
    text: str
    source_ids: tuple[int, ...]

    @model_validator(mode="after")
    def valid_answer(self):
        if not self.text.strip() or len(self.text.strip()) > MAX_ANSWER_CHARS:
            raise ValueError("Invalid answer text")
        if (
            len(self.source_ids) > 3
            or any(page_id <= 0 for page_id in self.source_ids)
            or len(set(self.source_ids)) != len(self.source_ids)
        ):
            raise ValueError("Invalid source IDs")
        return self


class DialogueReply(ContractModel):
    text: AnswerText
    sources: Annotated[tuple[Source, ...], Field(max_length=3)] = ()


PromptStage = Literal["plan", "answer", "answer_stream"]
DialogueStage = Literal["planning", "searching", "answering"]
Stage = Literal["ready", "transcribing", "planning", "searching", "answering", "synthesizing"]
Progress = Callable[[DialogueStage], Awaitable[None]]


class Component(StrEnum):
    VAD = "vad"
    STT = "stt"
    TTS = "tts"
    LLM = "llm"
    KNOWLEDGE = "knowledge"
    PROMPTS = "prompts"
    DIALOGUE = "dialogue"


class ErrorCode(StrEnum):
    UNAVAILABLE = "unavailable"
    TIMEOUT = "timeout"
    ACCESS_DENIED = "access_denied"
    INVALID_RESPONSE = "invalid_response"


class ModuleError(RuntimeError):
    """Stable provider failure; implementation-specific exception is the cause."""

    def __init__(self, component: Component, code: ErrorCode):
        self.component = component
        self.code = code
        super().__init__(f"{component.value}: {code.value}")


Result = TypeVar("Result")


def require_result(value: object, expected: type[Result], component: Component) -> Result:
    # Protocol annotations alone do not verify objects returned by alternate providers.
    if not isinstance(value, expected):
        raise ModuleError(component, ErrorCode.INVALID_RESPONSE)
    return value


class SpeechRecognizer(Protocol):
    async def transcribe(self, audio: InputAudio) -> Transcript: ...


class SpeechSynthesizer(Protocol):
    async def synthesize(self, request: SpeechRequest) -> OutputAudio: ...


@runtime_checkable
class RecognitionStream(Protocol):
    async def feed(self, chunk: PCMInputChunk) -> Transcript: ...
    async def finish(self) -> Transcript: ...
    async def close(self) -> None: ...


@runtime_checkable
class StreamingSpeechRecognizer(SpeechRecognizer, Protocol):
    async def open_stream(self) -> RecognitionStream: ...


@runtime_checkable
class StreamingSpeechSynthesizer(SpeechSynthesizer, Protocol):
    def stream(self, request: SpeechRequest) -> AsyncIterator[PCMOutputChunk]: ...


class KnowledgeSource(Protocol):
    async def search(self, request: SearchRequest) -> SearchResult: ...


class PromptProvider(Protocol):
    def load(self, stage: PromptStage) -> str: ...


class LanguageModel(Protocol):
    async def plan(self, request: DialogueRequest) -> Plan: ...

    async def answer(self, request: AnswerRequest) -> Answer: ...


@runtime_checkable
class StreamingLanguageModel(LanguageModel, Protocol):
    """Complete, independently attributable phrases in spoken order; normal EOF commits the answer."""

    def stream_answer(self, request: AnswerRequest) -> AsyncGenerator[Answer, None]: ...


class DialogueEngine(Protocol):
    async def respond(self, request: DialogueRequest, progress: Progress) -> DialogueReply: ...


@runtime_checkable
class StreamingDialogueEngine(DialogueEngine, Protocol):
    def stream_reply(self, request: DialogueRequest, progress: Progress) -> AsyncGenerator[DialogueReply, None]: ...


# WebSocket v1 keeps the original wire format, with JSON events and binary WAV.
class ReadyEvent(ContractModel):
    type: Literal["ready"] = "ready"


class StatusEvent(ContractModel):
    type: Literal["status"] = "status"
    state: Stage


class TranscriptEvent(ContractModel):
    type: Literal["transcript"] = "transcript"
    text: QuestionText


class AnswerEvent(ContractModel):
    type: Literal["answer"] = "answer"
    text: AnswerText
    sources: tuple[Source, ...]


class PartialAnswerEvent(ContractModel):
    type: Literal["answer_partial"] = "answer_partial"
    text: AnswerText


class ErrorEvent(ContractModel):
    type: Literal["error"] = "error"
    message: Annotated[str, AfterValidator(nonempty)]


class TurnDoneEvent(ContractModel):
    type: Literal["turn_done"] = "turn_done"

class PartialTranscriptEvent(ContractModel):
    type: Literal["transcript_partial"] = "transcript_partial"
    text: str


class AudioStartEvent(ContractModel):
    type: Literal["audio_start"] = "audio_start"
    sample_rate: Literal[24000] = 24000
    format: Literal["pcm_s16le"] = "pcm_s16le"
    channels: Literal[1] = 1


class AudioEndEvent(ContractModel):
    type: Literal["audio_end"] = "audio_end"


class SegmentStartEvent(ContractModel):
    type: Literal["segment_start"] = "segment_start"
    index: Annotated[int, Field(ge=1, le=MAX_ANSWER_FRAGMENTS)]
    text: AnswerText


class SegmentEndEvent(ContractModel):
    type: Literal["segment_end"] = "segment_end"
    index: Annotated[int, Field(ge=1, le=MAX_ANSWER_FRAGMENTS)]


class TurnStartedEvent(ContractModel):
    type: Literal["turn_started"] = "turn_started"
    mode: Literal["voice", "text"]


class SpeechEndedEvent(ContractModel):
    type: Literal["speech_ended"] = "speech_ended"


class TurnCancelledEvent(ContractModel):
    type: Literal["turn_cancelled"] = "turn_cancelled"
    heard_text: Annotated[str, Field(max_length=MAX_ANSWER_CHARS)] = ""


TurnID = Annotated[int, Field(ge=1, le=2**32 - 1)]


class SegmentPlayedEvent(ContractModel):
    type: Literal["segment_played"] = "segment_played"
    turn_id: TurnID
    index: Annotated[int, Field(ge=1, le=MAX_ANSWER_FRAGMENTS)]


class PlaybackDoneEvent(ContractModel):
    type: Literal["playback_done"] = "playback_done"
    turn_id: TurnID


class StopTurnEvent(ContractModel):
    type: Literal["stop"] = "stop"
    turn_id: TurnID


class SpeechStart(ContractModel):
    type: Literal["speech_start"]


class SpeechEnd(ContractModel):
    type: Literal["speech_end"]


class SpeechCancel(ContractModel):
    type: Literal["speech_cancel"]


class TextQuestionEvent(ContractModel):
    type: Literal["question"]
    text: QuestionText


StreamInputEvent = Annotated[SpeechStart | SpeechEnd | SpeechCancel | TextQuestionEvent, Field(discriminator="type")]
ContinuousInputEvent = Annotated[TextQuestionEvent | SegmentPlayedEvent | PlaybackDoneEvent | StopTurnEvent, Field(discriminator="type")]

SessionEvent = (
    ReadyEvent | StatusEvent | TranscriptEvent | AnswerEvent | ErrorEvent | TurnDoneEvent
    | OutputAudio | PartialTranscriptEvent | PartialAnswerEvent | AudioStartEvent | AudioEndEvent | PCMOutputChunk
    | SegmentStartEvent | SegmentEndEvent
)
EventSink = Callable[[SessionEvent], Awaitable[None]]
ContinuousEvent = SessionEvent | TurnStartedEvent | SpeechEndedEvent | TurnCancelledEvent
ContinuousEventSink = Callable[[int, ContinuousEvent], Awaitable[None]]
