import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


class ProviderDeploymentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        deployment = self.root / "deployment"
        deployment.mkdir()
        source = Path(__file__).resolve().parents[1] / "deployment/apply-tts-config.sh"
        self.script = deployment / source.name
        shutil.copyfile(source, self.script)
        self.log = self.root / "docker.log"
        docker = self.root / "docker"
        docker.write_text('''#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
with open(os.environ["COMMAND_LOG"], "a") as log:
    log.write(json.dumps(args) + "\\n")
if args == ["compose", "config", "--format", "json"]:
    print(json.dumps({"services": {"web": {"environment": {
        "TTS_PROVIDER": os.environ["TEST_PROVIDER"],
        "YC_SPEECHKIT_API_KEY": os.environ["TEST_KEY"],
    }}}}))
''')
        docker.chmod(0o755)

    def run_switch(self, provider, key="", mode=""):
        secret = self.root / ".env.speechkit"
        if key:
            secret.write_text("YC_SPEECHKIT_API_KEY=" + key)
        env = dict(os.environ, PATH=f"{self.root}{os.pathsep}{os.environ['PATH']}", COMMAND_LOG=str(self.log),
                   TEST_PROVIDER=provider, TEST_KEY=key)
        result = subprocess.run(["bash", str(self.script), *([mode] if mode else [])], env=env, capture_output=True, text=True)
        commands = [json.loads(line) for line in self.log.read_text().splitlines()]
        return result, commands

    def test_speechkit_starts_web_before_stopping_qwen(self):
        result, commands = self.run_switch("speechkit", "test-credential")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(commands[-2:], [["compose", "up", "-d", "--no-deps", "--wait", "--wait-timeout", "120", "web"],
                                           ["compose", "--profile", "qwen-tts", "stop", "tts"]])
        self.assertNotIn("test-credential", result.stdout + result.stderr)
        self.assertEqual((self.root / ".env.speechkit").stat().st_mode & 0o777, 0o600)

    def test_qwen_start_and_wait_before_web(self):
        result, commands = self.run_switch("qwen", mode="--build")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(["compose", "--profile", "qwen-tts", "build", "tts"], commands)
        self.assertEqual(commands[-2:], [["compose", "--profile", "qwen-tts", "up", "-d", "--wait", "--wait-timeout", "1800", "tts"],
                                           ["compose", "up", "-d", "--no-deps", "--wait", "--wait-timeout", "120", "web"]])

    def test_missing_secret_does_not_change_running_containers(self):
        result, commands = self.run_switch("speechkit")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(commands, [["compose", "config", "--quiet"], ["compose", "config", "--format", "json"]])
