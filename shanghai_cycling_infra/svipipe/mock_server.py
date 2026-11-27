"""In-process stand-in for an OpenAI-compatible MLLM server (tests, smoke test).

Answers in the EPB JSON format. The "true" score of an image is its mean
brightness, so a working pipeline must rank brighter images higher. Answers
whose request seed is a multiple of `noise_every` flip the winner, so the
same request always gets the same answer.
"""
from __future__ import annotations

import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np


def _brightness(url: str) -> float:
    data = base64.b64decode(url.split(",", 1)[1])
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    return float(img.mean()) if img is not None else 0.0


def make_handler(noise_every: int = 7, model: str = "qwen-vl"):
    state = {"n": 0}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code: int, obj: dict) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip("/").endswith("/models"):
                self._send(200, {"data": [{"id": model}]})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            parts = req["messages"][-1]["content"]
            urls = [p["image_url"]["url"] for p in parts if isinstance(p, dict) and p.get("type") == "image_url"]
            with lock:
                state["n"] += 1
                n = state["n"]
            if req.get("seed") is not None:   # deterministic per pair: same request, same answer
                n = int(req["seed"])
            if len(urls) == 1:      # separation classification
                content = json.dumps({"separation_type": "mixed_traffic", "confidence": 60})
            else:
                ba, bb = _brightness(urls[0]), _brightness(urls[1])
                winner = "A" if ba >= bb else "B"
                if noise_every and n % noise_every == 0:
                    winner = "B" if winner == "A" else "A"
                sa = round(1 + 4 * ba / 255, 1)
                sb = round(1 + 4 * bb / 255, 1)
                content = json.dumps({
                    "winner": winner, "confidence": 80,
                    "reasoning": "场景亮度与环境质量的比较结果（模拟服务器生成的回答）。",
                    "sceneA_analysis": "场景A的特征分析", "sceneB_analysis": "场景B的特征分析",
                    "key_differences": ["亮度"], "sceneA_score": sa, "sceneB_score": sb,
                    "dimension_analysis": "模拟分析"}, ensure_ascii=False)
            self._send(200, {"choices": [{"message": {"role": "assistant", "content": content}}],
                             "usage": {"prompt_tokens": 1800, "completion_tokens": 300}})

    return Handler


def serve(port: int = 0, **kw) -> tuple[ThreadingHTTPServer, str]:
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(**kw))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/v1"
