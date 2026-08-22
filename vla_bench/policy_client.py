"""Minimal HTTP client for the VLA policy servers (stdlib + PIL only).

Both the OpenVLA-OFT server and the pi0.5 server expose the same protocol:

    POST /reset  {"instruction": str}                      -> {"ok": true}
    POST /act    {"image_jpeg_b64": str,                   -> {"actions": [[v, steer, lift] x chunk]}
                  "state": [lift_height, swivel, wheel_vel],
                  "instruction": str}

The image sent is the ego RGB squashed to 256x256 (LANCZOS) and JPEG-encoded at
quality 90 -- byte-for-byte the same preprocessing the training packages went
through, so the servers see in-distribution pixels.
"""

from __future__ import annotations

import base64
import io
import json
import time
import urllib.error
import urllib.request

import numpy as np
from PIL import Image

PACKED_RES = (256, 256)
JPEG_QUALITY = 90


class PolicyClient:
    def __init__(self, server: str, timeout_s: float = 120.0, retries: int = 3):
        self.server = server.rstrip("/")
        self.timeout_s = timeout_s
        self.retries = retries
        self.latencies = []

    def _post(self, route: str, payload: dict) -> dict:
        body = json.dumps(payload).encode("utf-8")
        last_error = None
        for attempt in range(self.retries):
            request = urllib.request.Request(
                self.server + route, data=body,
                headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_s) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last_error = exc
                time.sleep(1.0 + attempt)
        raise RuntimeError(f"policy server unreachable at {self.server}{route}: {last_error}")

    @staticmethod
    def encode_image(rgb: np.ndarray) -> str:
        image = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
        image = image.convert("RGB").resize(PACKED_RES, Image.LANCZOS)
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=JPEG_QUALITY)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def reset(self, instruction: str) -> None:
        try:
            self._post("/reset", {"instruction": instruction})
        except RuntimeError:
            raise
        except Exception:
            pass  # /reset is best-effort; servers are stateless

    def act(self, rgb: np.ndarray, state, instruction: str) -> np.ndarray:
        payload = {
            "image_jpeg_b64": self.encode_image(rgb),
            "state": [float(v) for v in state],
            "instruction": instruction,
        }
        t0 = time.time()
        response = self._post("/act", payload)
        self.latencies.append(time.time() - t0)
        actions = np.asarray(response["actions"], dtype=np.float64)
        if actions.ndim == 1:
            actions = actions[None, :]
        if actions.shape[-1] != 3:
            raise RuntimeError(f"policy returned action dim {actions.shape[-1]}, expected 3")
        return actions

    def latency_stats(self) -> dict:
        if not self.latencies:
            return {}
        arr = np.asarray(self.latencies)
        return {"n": int(arr.size), "mean_s": round(float(arr.mean()), 3),
                "p95_s": round(float(np.percentile(arr, 95)), 3)}
