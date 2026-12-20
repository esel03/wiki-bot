import io
import math
import shutil
import struct
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from app.contracts import SpeechRequest
from app.tts_profile import load_voice
from app.tts_worker import TTSWorker, pcm_wave, tempo


class VoiceProfiles(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        root = Path(__file__).resolve().parents[1] / "config"
        for name in ("tts.toml", "tts-models.toml"):
            shutil.copyfile(root / name, self.directory / name)
        self.example = (self.directory / "tts.toml").read_text()

    def set_active(self, name):
        path = self.directory / "tts.toml"
        example = self.example
        path.write_text(example.replace('active = "studio"', f'active = "{name}"'))

    def test_default_and_model_switch(self):
        studio = load_voice(self.directory)
        self.assertEqual(studio.model.mode, "custom")
        self.assertTrue(studio.model.supports_instruct)
        self.assertTrue(studio.model.streaming)
        self.set_active("preset")
        self.assertEqual(load_voice(self.directory).profile.voice, "Serena")
        self.set_active("designed")
        self.assertEqual(load_voice(self.directory).model.mode, "design")
        self.set_active("native")
        self.assertFalse(load_voice(self.directory).model.streaming)

    def test_clone_file_only_and_private_path(self):
        self.set_active("clone-file")
        with self.assertRaises(ValueError):
            load_voice(self.directory)
        assets = self.directory / "tts-assets"
        assets.mkdir()
        (assets / "demo.wav").write_bytes(pcm_wave(b"\x00\x00" * 48000).data)
        active = load_voice(self.directory)
        self.assertEqual(active.model.mode, "clone")
        self.assertTrue(active.profile.x_vector_only)
        self.assertEqual(active.reference_path, (assets / "demo.wav").resolve())

    def test_invalid_mode_and_speed(self):
        self.set_active("preset")
        path = self.directory / "tts.toml"
        path.write_text(path.read_text().replace('voice = "Serena"', 'voice = "Serena"\ninstruct = "soft"'))
        with self.assertRaises(ValueError):
            load_voice(self.directory)
        self.set_active("studio")
        path.write_text(path.read_text().replace("speed = 1.0", "speed = 3.0", 1))
        with self.assertRaises(ValueError):
            load_voice(self.directory)

    def test_reload_without_worker_restart(self):
        class FakeEngine:
            def __init__(self, active):
                self.active = active
            def generate(self, active, request):
                marker = 1 if active.name == "studio" else 2
                yield struct.pack("<h", marker) * 100
                yield struct.pack("<h", marker) * 100

        worker = TTSWorker(self.directory)
        with patch("app.tts_worker.QwenEngine", FakeEngine):
            # Avoid importing PyTorch on the development machine.
            with patch.dict("sys.modules", {"torch": None}):
                first = worker.synthesize(SpeechRequest(text="Привет"))
                self.set_active("preset")
                second = worker.synthesize(SpeechRequest(text="Привет"))
                self.assertNotEqual(first.data, second.data)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_tempo_keeps_pcm_contract(self):
        raw = b"".join(struct.pack("<h", int(12000 * math.sin(i * 2 * math.pi * 440 / 24000)))
                       for i in range(48000))
        result = b"".join(tempo(iter([raw[:24000], raw[24000:]]), 1.5))
        audio = pcm_wave(result)
        with wave.open(io.BytesIO(audio.data)) as stream:
            self.assertEqual(stream.getframerate(), 24000)
            self.assertTrue(1.2 < stream.getnframes() / 24000 < 1.5)


if __name__ == "__main__":
    unittest.main()
