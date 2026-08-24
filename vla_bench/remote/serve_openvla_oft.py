"""HTTP action server for the fine-tuned OpenVLA-OFT policy (oft environment).

Same protocol as serve_pi05.py.  IMPORTANT: the command line must contain the
substring "forklift" (the default --unnorm-key does) so that
prismatic/vla/constants.py selects the patched FORKLIFT constants
(ACTION_DIM=3, PROPRIO_DIM=3, NUM_ACTIONS_CHUNK=8).

Usage (from the openvla-oft repo root, so `experiments` and `prismatic` import)::

    python /root/vla_bench/remote/serve_openvla_oft.py \
        --checkpoint runs/<run_id>--40000_chkpt \
        --port 8000
"""

import argparse
import base64
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np
from PIL import Image

STATE = {}
LOCK = threading.Lock()


def load(checkpoint: str, unnorm_key: str, load_in_8bit: bool = False):
    from experiments.robot.openvla_utils import (
        get_action_head,
        get_processor,
        get_proprio_projector,
        get_vla,
    )
    from prismatic.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK, PROPRIO_DIM

    print(f"constants: ACTION_DIM={ACTION_DIM} PROPRIO_DIM={PROPRIO_DIM} "
          f"CHUNK={NUM_ACTIONS_CHUNK}")
    if ACTION_DIM != 3:
        raise RuntimeError(
            "prismatic constants did not select FORKLIFT (keep 'forklift' in argv "
            "and make sure apply_oft_patches.py was applied)")

    cfg = SimpleNamespace(
        pretrained_checkpoint=checkpoint,
        use_l1_regression=True,
        use_diffusion=False,
        use_film=False,
        num_images_in_input=1,
        use_proprio=True,
        load_in_8bit=load_in_8bit,
        load_in_4bit=False,
        center_crop=True,
        num_open_loop_steps=NUM_ACTIONS_CHUNK,
        unnorm_key=unnorm_key,
        model_family="openvla",
        lora_rank=32,
    )
    vla = get_vla(cfg)
    processor = get_processor(cfg)
    action_head = get_action_head(cfg, llm_dim=vla.llm_dim)
    proprio_projector = get_proprio_projector(cfg, llm_dim=vla.llm_dim,
                                              proprio_dim=PROPRIO_DIM)
    STATE.update(cfg=cfg, vla=vla, processor=processor, action_head=action_head,
                 proprio_projector=proprio_projector)


def infer(image: np.ndarray, state, instruction: str) -> np.ndarray:
    from experiments.robot.openvla_utils import get_vla_action
    observation = {
        "full_image": image,
        "state": np.asarray(state, dtype=np.float64),
    }
    with LOCK:
        actions = get_vla_action(
            STATE["cfg"], STATE["vla"], STATE["processor"], observation,
            instruction, action_head=STATE["action_head"],
            proprio_projector=STATE["proprio_projector"])
    return np.asarray([np.asarray(a, dtype=np.float64)[:3] for a in actions])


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

    def do_GET(self):
        if self.path.split("?")[0] == "/health":
            self._reply({"ok": True, "policy": "openvla-oft"})
            return
        self._reply({"error": f"unknown route {self.path}"}, 404)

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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--unnorm-key", default="forklift_dock")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--load-in-8bit", action="store_true",
                        help="bitsandbytes int8 so the 24GB laptop GPU can share with Isaac")
    args = parser.parse_args()

    print(f"loading OpenVLA-OFT from {args.checkpoint} ...")
    load(args.checkpoint, args.unnorm_key, load_in_8bit=args.load_in_8bit)

    print("warmup inference ...")
    dummy = np.zeros((256, 256, 3), dtype=np.uint8)
    t0 = time.time()
    actions = infer(dummy, [0.0, 0.0, 0.0], "warmup")
    print(f"warmup done in {time.time() - t0:.1f}s, chunk shape {actions.shape}")

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"OpenVLA-OFT action server listening on http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
