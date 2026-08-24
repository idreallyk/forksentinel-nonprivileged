"""HTTP action server for the fine-tuned pi0.5 policy (openpi environment).

Speaks the same protocol as serve_openvla_oft.py (see policy_client.py):

    POST /reset {"instruction": str}
    POST /act   {"image_jpeg_b64", "state" (3,), "instruction"} -> {"actions": [[v,steer,lift] x 8]}

Usage::

    XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run python vla_bench/remote/serve_pi05.py \
        --config pi05_forklift_lora \
        --checkpoint ./checkpoints/pi05_forklift_lora/run1/19999 \
        --port 8001
"""

import argparse
import base64
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image

POLICY = None
LOCK = threading.Lock()


def load_policy(config_name: str, checkpoint: str):
    from openpi.policies import policy_config as _policy_config
    from openpi.training import config as _config
    train_config = _config.get_config(config_name)
    return _policy_config.create_trained_policy(train_config, checkpoint)


def infer(image: np.ndarray, state, instruction: str) -> np.ndarray:
    example = {
        "observation/image": image,
        "observation/state": np.asarray(state, dtype=np.float32),
        "prompt": instruction,
    }
    with LOCK:
        result = POLICY.infer(example)
    actions = np.asarray(result["actions"], dtype=np.float64)
    if actions.ndim == 1:
        actions = actions[None, :]
    return actions[:, :3]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # quiet
        pass

    def _reply(self, payload: dict, code: int = 200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/reset":
                self._reply({"ok": True})
                return
            if self.path != "/act":
                self._reply({"error": f"unknown route {self.path}"}, 404)
                return
            image_bytes = base64.b64decode(payload["image_jpeg_b64"])
            with Image.open(io.BytesIO(image_bytes)) as im:
                image = np.asarray(im.convert("RGB"), dtype=np.uint8)
            t0 = time.time()
            actions = infer(image, payload["state"], payload["instruction"])
            self._reply({"actions": actions.tolist(),
                         "inference_s": round(time.time() - t0, 4)})
        except Exception as exc:  # noqa: BLE001
            self._reply({"error": f"{type(exc).__name__}: {exc}"}, 500)


def main() -> None:
    global POLICY
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="pi05_forklift_lora")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()

    print(f"loading policy {args.config} from {args.checkpoint} ...")
    POLICY = load_policy(args.config, args.checkpoint)

    print("warmup inference (JIT compile, can take a few minutes) ...")
    dummy = np.zeros((256, 256, 3), dtype=np.uint8)
    t0 = time.time()
    actions = infer(dummy, [0.0, 0.0, 0.0], "warmup")
    print(f"warmup done in {time.time() - t0:.1f}s, chunk shape {actions.shape}")

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"pi0.5 action server listening on http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
