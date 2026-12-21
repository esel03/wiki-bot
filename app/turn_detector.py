"""Audio-only endpointing; the conversation coordinator owns interruption policy."""
from collections import deque
from math import ceil

from app.config import Settings
from app.contracts import (
    Component, ErrorCode, MAX_INPUT_SECONDS, ModuleError, PCMInputChunk, UtteranceAudio, UtteranceEnded, UtteranceLimit,
    UtteranceSignal, UtteranceStarted, VoiceActivityDetector,
)

FRAME_BYTES = 1024
FRAME_MS = 32


class AcousticTurnDetector:
    def __init__(self, vad: VoiceActivityDetector, settings: Settings):
        if settings.vad_end_threshold >= min(settings.vad_speech_threshold, settings.vad_barge_in_threshold):
            raise ValueError("VAD end threshold must be lower than start thresholds")
        self.vad = vad
        self.start_threshold = settings.vad_speech_threshold
        self.barge_threshold = settings.vad_barge_in_threshold
        self.end_threshold = settings.vad_end_threshold
        self.min_speech = ceil(settings.vad_min_speech_ms / FRAME_MS)
        self.end_silence = ceil(settings.vad_end_silence_ms / FRAME_MS)
        self.pre_roll = deque(maxlen=ceil(settings.vad_pre_roll_ms / FRAME_MS) + self.min_speech)
        self.remainder = bytearray()
        self.candidate = 0
        self.active_frames = 0
        self.silence: list[PCMInputChunk] = []
        self.suppressed = False
        self.quiet = 0

    def feed(self, chunk: PCMInputChunk, *, assistant_active: bool = False) -> tuple[UtteranceSignal, ...]:
        self.remainder.extend(chunk.data)
        events: list[UtteranceSignal] = []
        while len(self.remainder) >= FRAME_BYTES:
            frame = PCMInputChunk(bytes(self.remainder[:FRAME_BYTES]))
            del self.remainder[:FRAME_BYTES]
            self._frame(frame, assistant_active, events)
        return tuple(events)

    def _frame(self, frame: PCMInputChunk, assistant_active: bool, events: list[UtteranceSignal]):
        probability = self.vad.probability(frame)
        if not isinstance(probability, (int, float)) or not 0 <= probability <= 1:
            raise ModuleError(Component.VAD, ErrorCode.INVALID_RESPONSE)
        if self.suppressed:
            self.quiet = self.quiet + 1 if probability < self.end_threshold else 0
            if self.quiet >= self.end_silence:
                self.suppressed = False
                self.quiet = 0
            return
        if not self.active_frames:
            self.pre_roll.append(frame.data)
            threshold = self.barge_threshold if assistant_active else self.start_threshold
            self.candidate = self.candidate + 1 if probability >= threshold else 0
            if self.candidate >= self.min_speech:
                self.active_frames = len(self.pre_roll)
                events.append(UtteranceStarted(PCMInputChunk(b"".join(self.pre_roll))))
                self.pre_roll.clear()
                self.candidate = 0
            return
        self.active_frames += 1
        if self.active_frames * FRAME_MS > MAX_INPUT_SECONDS * 1000:
            self.active_frames = 0
            self.silence.clear()
            self.suppressed = True
            events.append(UtteranceLimit())
            return
        if probability < self.end_threshold:
            self.silence.append(frame)
            if len(self.silence) >= self.end_silence:
                # Preserve a short natural tail; do not make ASR decode 1.8 s of silence.
                events.extend(UtteranceAudio(item) for item in self.silence[:5])
                events.append(UtteranceEnded())
                self.silence.clear()
                self.active_frames = 0
            return
        events.extend(UtteranceAudio(item) for item in self.silence)
        self.silence.clear()
        events.append(UtteranceAudio(frame))
