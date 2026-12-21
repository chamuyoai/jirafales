"""Zero-dependency HTTP/JSON server for deploying Jirafales on Google AI Studio / Cloud Run.

Runs strictly stateless (`backup_history=False`, `vault_sync=False`, zero AWS/boto3).
Usage:
    JIRAFALES_RUNTIME=ai_studio PORT=8080 python3 ai_studio/app.py
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "runner"))

from jirafales.ai_studio_runtime import handle_ai_studio_request


class JirafalesAIStudioHandler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: dict) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.rstrip("/") in ("", "/health"):
            self._send(200, handle_ai_studio_request("health"))
            return
        self._send(404, {"ok": False, "error": "Not found. Use GET /health or POST /eval|/evolve|/fuzz|/ablate|/audit-judge|/discover-skills|/bus-status"})

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError as e:
            self._send(400, {"ok": False, "error": f"Invalid JSON: {e}"})
            return
        action = self.path.strip("/")
        res = handle_ai_studio_request(action, payload)
        self._send(200 if res.get("ok") else 400, res)


def main() -> None:
    os.environ.setdefault("JIRAFALES_RUNTIME", "ai_studio")
    port = int(os.environ.get("PORT", "8080"))
    server = ThreadingHTTPServer(("0.0.0.0", port), JirafalesAIStudioHandler)
    print(f"Jirafales AI Studio server listening on :{port} (stateless, backup_history=False)")
    server.serve_forever()


if __name__ == "__main__":
    main()
