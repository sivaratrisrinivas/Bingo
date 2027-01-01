"""POST /api/feedback"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _handler import make_handler
from service import run_feedback


def route(store, body, headers, tracer):
    return run_feedback(store, body, headers)


handler = make_handler(route)
