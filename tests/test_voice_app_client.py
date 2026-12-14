import hashlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from voice_control import voice_app
from voice_control.gnome_actions import ClickPlan, DesktopActionError, GnomeActionExecutor, WindowIdentity


def pcm_wav() -> bytes:
    import wave

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 1600)
    return buffer.getvalue()


class FakeDesktop:
    display = ":test"

    def __init__(self):
        self.clicks = 0
        self.plans = 0
        self.window = WindowIdentity("42", "Firefox")
        self.changed_during_capture = False
        self._captures = 0

    def capture_window_identity(self):
        self._captures += 1
        if self.changed_during_capture and self._captures >= 2:
            return WindowIdentity("43", "Terminal")
        return self.window

    def screen_size(self):
        return (1280, 720)

    def plan_click(self, action, **kwargs):
        self.plans += 1
        return ClickPlan(320, 180, (1280, 720), self.window)

    def click(self, action, **kwargs):
        self.clicks += 1
        return SimpleNamespace(x=320, y=180, screen_size=(1280, 720), window=self.window,
                               acknowledged=True, duration_ms=0.1)


class FakeRecognizer:
    instances = 0

    def __init__(self, *args, **kwargs):
        type(self).instances += 1
        self.calls = 0

    def transcribe_wav(self, wav):
        self.calls += 1
        return {"text": "open the quick start guide", "inference_ms": 14.5,
                "audio_duration_seconds": 0.1, "real_time_factor": 0.145,
                "model": "Systran/faster-whisper-tiny.en", "provider": "cpu",
                "quantization": "int8", "num_threads": 2}


class VoiceAppClientTest(unittest.TestCase):
    def setUp(self):
        self.desktop = FakeDesktop()
        self.image_bytes = self._png()
        self.response = {"request_id": "request-1", "image_sha256": hashlib.sha256(self.image_bytes).hexdigest(),
                         "image_size": {"width": 1280, "height": 720},
                         "window_identity": {"window_id": "42", "title": "Firefox", "width": 1280, "height": 720},
                         "action": {"type": "click", "x": 0.25, "y": 0.25},
                         "timings_ms": {"decode_preprocess": 2.0, "selector": 1.0, "model_forward": 3.0,
                                        "point_decode": 0.1, "total_server": 6.1},
                         "model": {"variant": "fake"}}
        self.http_calls = []

    @staticmethod
    def _png():
        image = Image.new("RGB", (1280, 720), "white")
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", compress_level=1)
        return buffer.getvalue()

    def args(self, audio: Path, backend="local-whisper", **kwargs):
        values = {"text": None, "audio": audio, "record_seconds": None, "device": None,
                  "ground_url": "http://jetson:8123", "timing_only": False,
                  "apply": False, "allowed_box": None, "speech_backend": backend,
                  "speech_model_dir": None, "speech_threads": 2}
        values.update(kwargs)
        return SimpleNamespace(**values)

    def run_patched(self, args, context=None, desktop=None):
        desktop = desktop or self.desktop
        def http(base, route, body, content_type, headers=None):
            self.http_calls.append((route, body, headers))
            result = dict(self.response)
            result["request_id"] = headers["X-Request-ID"]
            return result

        with patch.object(voice_app, "GnomeActionExecutor", return_value=desktop), \
             patch.object(voice_app.ImageGrab, "grab") as grab, \
             patch.object(voice_app, "post_json", side_effect=http):
            grab.return_value.__enter__.return_value = Image.open(io.BytesIO(self.image_bytes))
            return voice_app.run_command(args, context=context)

    def test_local_whisper_sends_one_text_only_ground_post_and_stays_dry(self):
        FakeRecognizer.instances = 0
        with tempfile.TemporaryDirectory() as directory:
            wav = Path(directory) / "command.wav"
            wav.write_bytes(pcm_wav())
            with patch("voice_control.speech_to_text.SpeechRecognizer", FakeRecognizer):
                context = voice_app.VoiceClientContext("local-whisper", speech_threads=2)
                result = self.run_patched(self.args(wav), context)
                second = self.run_patched(self.args(wav), context)

        self.assertEqual(FakeRecognizer.instances, 1)
        self.assertEqual(len(self.http_calls), 2)
        self.assertEqual([call[0] for call in self.http_calls], ["/ground", "/ground"])
        for _, body, _ in self.http_calls:
            self.assertIn(b'name="command"', body)
            self.assertNotIn(b'name="audio"', body)
        self.assertEqual(result["status"], "dry_run")
        self.assertEqual(result["action"], self.response["action"])
        self.assertEqual(result["speech"]["backend"], "faster-whisper")
        self.assertEqual(result["timings_ms"]["local_speech_decoder"], 14.5)
        self.assertGreaterEqual(result["timings_ms"]["local_speech_wall"], 0)
        self.assertEqual(second["status"], "dry_run")
        self.assertEqual(self.desktop.clicks, 0)
        self.assertEqual(self.desktop.plans, 2)

    def test_unified_audio_and_typed_text_routes_are_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            wav = Path(directory) / "command.wav"
            wav.write_bytes(pcm_wav())
            self.run_patched(self.args(wav, backend="unified"))
            text_args = SimpleNamespace(text="open guide", audio=None, record_seconds=None, device=None,
                                        ground_url="http://jetson:8123", timing_only=False,
                                        apply=False, allowed_box=None, speech_backend="unified",
                                        speech_model_dir=None, speech_threads=2)
            self.run_patched(text_args)
        self.assertEqual([call[0] for call in self.http_calls], ["/voice-ground", "/ground"])

    def test_timing_only_returns_validated_coordinate_and_local_stages(self):
        with tempfile.TemporaryDirectory() as directory:
            wav = Path(directory) / "command.wav"
            wav.write_bytes(pcm_wav())
            with patch("voice_control.speech_to_text.SpeechRecognizer", FakeRecognizer):
                args = self.args(wav, timing_only=True)
                result = self.run_patched(args)
        self.assertEqual(result["status"], "timing_only")
        self.assertEqual(result["action"], self.response["action"])
        self.assertIn("local_speech_wall", result["timings_ms"])

    def test_nonfinite_coordinate_is_rejected_before_dry_run_or_apply(self):
        with tempfile.TemporaryDirectory() as directory:
            wav = Path(directory) / "command.wav"
            wav.write_bytes(pcm_wav())
            self.response["action"]["x"] = float("nan")
            with patch("voice_control.speech_to_text.SpeechRecognizer", FakeRecognizer):
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    self.run_patched(self.args(wav))
        self.assertEqual(self.desktop.clicks, 0)
        self.assertEqual(self.desktop.plans, 0)

    def test_stale_window_during_screenshot_still_blocks_the_request(self):
        self.desktop.changed_during_capture = True
        with tempfile.TemporaryDirectory() as directory:
            wav = Path(directory) / "command.wav"
            wav.write_bytes(pcm_wav())
            with patch("voice_control.speech_to_text.SpeechRecognizer", FakeRecognizer):
                with self.assertRaisesRegex(Exception, "focus changed"):
                    self.run_patched(self.args(wav))
        self.assertEqual(self.http_calls, [])
        self.assertEqual(self.desktop.clicks, 0)

    def test_apply_rechecks_window_after_the_grounding_response(self):
        active_reads = 0
        clicked = []

        def xdotool(argv, **kwargs):
            nonlocal active_reads
            if argv[1] == "getdisplaygeometry":
                stdout = "1280 720"
            elif argv[1] == "getactivewindow":
                active_reads += 1
                stdout = "42" if active_reads <= 2 else "43"
            elif argv[1] == "getwindowname":
                stdout = "Firefox" if argv[2] == "42" else "Terminal"
            else:
                clicked.append(argv)
                stdout = ""
            return subprocess.CompletedProcess(argv, 0, stdout, "")

        executor = GnomeActionExecutor(runner=xdotool, environ={"XDG_SESSION_TYPE": "x11", "DISPLAY": ":test"})
        with tempfile.TemporaryDirectory() as directory:
            wav = Path(directory) / "command.wav"
            wav.write_bytes(pcm_wav())
            with patch("voice_control.speech_to_text.SpeechRecognizer", FakeRecognizer):
                with self.assertRaisesRegex(DesktopActionError, "active window changed"):
                    self.run_patched(self.args(wav, apply=True), desktop=executor)
        self.assertEqual(len(self.http_calls), 1)
        self.assertEqual(clicked, [])


if __name__ == "__main__":
    unittest.main()
