"""CPU Silero VAD. Share immutable ONNX weights, never recurrent state."""
from pathlib import Path

from app.contracts import Component, ErrorCode, ModuleError, PCMInputChunk


class SileroModel:
    def __init__(self, path: Path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])

    def create(self):
        return SileroVAD(self.session)


class SileroVAD:
    def __init__(self, session):
        import numpy as np

        self.session = session
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros(64, dtype=np.float32)
        self.sample_rate = np.array(16000, dtype=np.int64)

    def probability(self, frame: PCMInputChunk) -> float:
        import numpy as np

        if len(frame.data) != 1024:
            raise ValueError("Silero expects 512 PCM samples")
        samples = np.frombuffer(frame.data, dtype="<i2").astype(np.float32) / 32768
        audio = np.concatenate((self.context, samples))[None, :]
        try:
            output, state = self.session.run(["output", "stateN"], {
                "input": audio, "state": self.state, "sr": self.sample_rate,
            })
        except Exception as error:
            raise ModuleError(Component.VAD, ErrorCode.UNAVAILABLE) from error
        self.state = state
        self.context = samples[-64:].copy()
        probability = float(output[0, 0])
        if not 0 <= probability <= 1:
            raise ModuleError(Component.VAD, ErrorCode.INVALID_RESPONSE)
        return probability
