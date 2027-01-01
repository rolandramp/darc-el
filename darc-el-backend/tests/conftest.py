from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
DARC_ROOT = SRC_ROOT / "darc-el"

for path in (SRC_ROOT, DARC_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

# Tests never send traces. The developer's .env may hold real LANGFUSE_* keys, or the SDK's own
# switches, which would change what the tests see; setting them empty here keeps them out, because
# neither the server's load_dotenv (override=False) nor the CLIs' load_tracing_env replaces a
# variable that is already set. Tracing therefore stays off unless a test turns it on.
for name in (
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_BASE_URL",
    "LANGFUSE_TRACING_ENABLED",
    "LANGFUSE_TRACING_ENVIRONMENT",
):
    os.environ[name] = ""
