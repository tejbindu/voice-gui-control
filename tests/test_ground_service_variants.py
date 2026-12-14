from __future__ import annotations

import io
import json
import threading
import unittest
import urllib.request
from http.server import HTTPServer, ThreadingHTTPServer
from pathlib import Path

from PIL import Image

from voice_control.service import make_handler, make_http_server, validate_deployment_variant
from voice_control.token_pruned_actor import validate_fixed25_config


ROOT = Path(__file__).resolve().parents[1]


class FakeModel:
    model_id = "microsoft/GUI-Actor-2B-Qwen2-VL"
    revision = "8f87b366d004425a9823502553e2097c71116ece"
    device = "cuda:0"
    dtype = "float16"
    quantization = "none"
    response_metadata = {"budget": "fixed25", "retained_merge_groups": 299}

    def predict(self, image, command):
        self.seen = (image.size, command)
        return {
            "x": 0.25,
            "y": 0.75,
            "device": self.device,
            "dtype": self.dtype,
            "selected_ids_sha256": "a" * 64,
            "execution": {"vision_merge_groups_executed": 299},
            "timings_ms": {"decode_preprocess": 1.0, "model_forward": 2.0, "point_decode": 0.1},
        }


class GroundServiceVariantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.configuration = json.loads((ROOT / "configs/grounding-service.json").read_text())

    def test_fixed25_variants_are_explicit_and_pinned(self):
        models = self.configuration["models"]
        self.assertEqual(set(models), {"actor-fp16", "actor-fixed25-original", "actor-fixed25-adapted"})
        self.assertEqual(models["actor-fp16"]["deployment_mode"], "dense-original")
        validate_deployment_variant(models["actor-fp16"], "actor-fp16", self.configuration)
        for key, mode in (("actor-fixed25-original", "original-fixed25"), ("actor-fixed25-adapted", "adapted-fixed25")):
            config = dict(models[key])
            config["local_files_only"] = self.configuration["local_files_only"]
            validate_fixed25_config(config)
            validate_deployment_variant(config, key, self.configuration)
            self.assertEqual(config["deployment_mode"], mode)

    def test_fixed25_rejects_budget_identity_and_checkpoint_drift(self):
        good = dict(self.configuration["models"]["actor-fixed25-adapted"])
        good["local_files_only"] = True
        for field, value in (
            ("keep_groups", 300),
            ("revision", "mutable-main"),
            ("expected_adaptation_sha256", "0" * 64),
            ("width", 1920),
            ("local_files_only", False),
        ):
            bad = dict(good)
            bad[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_fixed25_config(bad)

    def test_dense_arm_rejects_source_and_resolution_drift(self):
        config = dict(self.configuration["models"]["actor-fp16"])
        bad_root = dict(self.configuration)
        bad_root["resolution"] = {"width": 1280, "height": 800}
        with self.assertRaises(ValueError):
            validate_deployment_variant(config, "actor-fp16", bad_root)
        bad_root = dict(self.configuration)
        bad_root["gui_actor_source"] = dict(self.configuration["gui_actor_source"], revision="mutable-main")
        with self.assertRaises(ValueError):
            validate_deployment_variant(config, "actor-fp16", bad_root)

    def test_ground_contract_echoes_request_identity_and_native_dimensions(self):
        model = FakeModel()
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(
            model, "actor-fixed25-adapted", {"required_image_size": {"width": 1280, "height": 720}}, {}
        ))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            image_buffer = io.BytesIO()
            Image.new("RGB", (1280, 720), (12, 34, 56)).save(image_buffer, format="PNG")
            image_bytes = image_buffer.getvalue()
            boundary = "phase1-test-boundary"
            fields = (
                ("image", "screen.png", "image/png", image_bytes),
                ("command", None, "text/plain; charset=utf-8", b"Open Settings"),
                ("request_id", None, "text/plain", b"ground-contract-test-01"),
            )
            body = bytearray()
            for name, filename, content_type, payload in fields:
                body.extend(f"--{boundary}\r\n".encode())
                disposition = f'Content-Disposition: form-data; name="{name}"'
                if filename:
                    disposition += f'; filename="{filename}"'
                body.extend((disposition + "\r\n").encode())
                body.extend(f"Content-Type: {content_type}\r\n\r\n".encode())
                body.extend(payload)
                body.extend(b"\r\n")
            body.extend(f"--{boundary}--\r\n".encode())
            request = urllib.request.Request(
                f"http://127.0.0.1:{server.server_port}/ground",
                data=bytes(body),
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}", "X-Request-ID": "ground-contract-test-01"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=5) as response:
                payload = json.loads(response.read())
            self.assertEqual(payload["request_id"], "ground-contract-test-01")
            self.assertEqual(payload["image_size"], {"width": 1280, "height": 720})
            self.assertEqual(payload["action"], {"type": "click", "x": 0.25, "y": 0.75})
            self.assertEqual(payload["model"]["variant"], "actor-fixed25-adapted")
            self.assertEqual(payload["model"]["selected_ids_sha256"], "a" * 64)
            self.assertEqual(payload["execution"]["vision_merge_groups_executed"], 299)
            self.assertEqual(model.seen, ((1280, 720), "Open Settings"))
        finally:
            server.shutdown()
            thread.join(timeout=5)
            server.server_close()

    def test_single_worker_is_an_opt_in_serial_server(self):
        handler = make_handler(FakeModel(), "actor-fixed25-adapted", {}, {})
        serial = make_http_server(("127.0.0.1", 0), handler, single_worker=True)
        threaded = make_http_server(("127.0.0.1", 0), handler, single_worker=False)
        try:
            self.assertIs(type(serial), HTTPServer)
            self.assertIs(type(threaded), ThreadingHTTPServer)
        finally:
            serial.server_close()
            threaded.server_close()


if __name__ == "__main__":
    unittest.main()
