#!/usr/bin/env python3
"""Local server for the Python API, used with `next dev` and BINGO_PYTHON_ORIGIN=http://127.0.0.1:8787."""

from __future__ import annotations

import sys
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _handler
import explain
import feedback
import search

ROUTES = {
    "/api/search": search.handler,
    "/api/explain": _handler.make_handler(explain.run_explain),
    "/api/feedback": feedback.handler,
}


class Router(search.handler):
    def _dispatch(self, method: str) -> None:
        target = ROUTES.get(self.path.split("?")[0])
        if target is None:
            self.send_response(404)
            self.end_headers()
            return
        self.__class__ = target
        getattr(self, method)()

    def do_POST(self) -> None:
        self._dispatch("do_POST")

    def do_GET(self) -> None:
        self._dispatch("do_GET")


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 8787), Router)
    print("Python API on http://127.0.0.1:8787")
    server.serve_forever()


if __name__ == "__main__":
    main()
