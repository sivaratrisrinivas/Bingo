"""POST /api/search"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _handler import make_handler
from service import run_search


def route(store, body, headers, tracer):
    return run_search(store, body, headers, tracer=tracer)


handler = make_handler(route, explain_search=True)
