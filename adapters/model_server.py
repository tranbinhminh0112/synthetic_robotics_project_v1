#!/usr/bin/env python
"""Serve one VLN model over HTTP so the simulator can drive it from another env.

Run this inside the model's own environment; the simulator runs
``adapters/client.py`` inside envs/mjlab and talks to it over localhost.

    stage1/envs/internnav-vln/bin/python adapters/model_server.py \
        --model internvla --port 8801 --config configs/adapters.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "src"))

from adapters import protocol  # noqa: E402

BACKENDS = {
    "internvla": "adapters.backends.internvla:Backend",
    "streamvln": "adapters.backends.streamvln:Backend",
    "ticvla": "adapters.backends.ticvla:Backend",
}


def load_backend(name: str, cfg: dict):
    import importlib
    module_name, class_name = BACKENDS[name].split(":")
    module = importlib.import_module(module_name)
    return getattr(module, class_name)(cfg)


def make_handler(backend, model_name: str, token: str):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # keep the server quiet
            pass

        def _send(self, obj, code: int = 200) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read(self):
            n = int(self.headers.get("Content-Length", 0))
            return json.loads(self.rfile.read(n).decode("utf-8")) if n else {}

        def do_GET(self):
            if self.path == "/health":
                self._send({"ok": True, "model": model_name, "token": token,
                            "protocol": protocol.PROTOCOL_VERSION,
                            "info": backend.describe()})
            else:
                self._send({"error": "unknown path"}, 404)

        def do_POST(self):
            try:
                if self.path == "/reset":
                    d = self._read()
                    backend.reset(d.get("instruction", ""), int(d.get("seed", 0)))
                    self._send({"ok": True})
                elif self.path == "/step":
                    n = int(self.headers.get("Content-Length", 0))
                    req = protocol.decode_request(self.rfile.read(n))
                    out = backend.step(
                        rgb=req["rgb"], depth=req["depth"],
                        position_xy=req["pose"]["xy"], yaw_rad=req["pose"]["yaw"],
                        step_index=req["step_index"], extra=req.get("extra", {}))
                    self._send(out)
                elif self.path == "/shutdown":
                    self._send({"ok": True})
                    # Closing from inside a handler needs another thread.
                    import threading
                    threading.Thread(target=self.server.shutdown, daemon=True).start()
                else:
                    self._send({"error": "unknown path"}, 404)
            except Exception as exc:  # the simulator must see why, not just a 500
                self._send(protocol.make_response(
                    protocol.KIND_ERROR,
                    info={"exception": repr(exc), "traceback": traceback.format_exc()}),
                    500)
    return Handler


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=sorted(BACKENDS))
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--config", type=Path, default=_REPO / "configs" / "adapters.yaml")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--token", default="",
                   help="echoed back by /health so the client can prove it is "
                        "talking to the server it launched, not one left over "
                        "on the same port from a killed run")
    args = p.parse_args(argv)

    import yaml
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_cfg = dict(cfg.get("common", {}))
    model_cfg.update(cfg["models"][args.model])
    model_cfg["seed"] = args.seed
    model_cfg["repo_root"] = str(_REPO)

    print(f"[{args.model}] loading...", flush=True)
    backend = load_backend(args.model, model_cfg)
    print(f"[{args.model}] ready: {backend.describe()}", flush=True)

    server = ThreadingHTTPServer(("127.0.0.1", args.port),
                                 make_handler(backend, args.model, args.token))
    print(f"[{args.model}] listening on 127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
