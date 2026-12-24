from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_ROOT.parent
# The History Zip that seeds a fresh database.
SEED_ZIP = REPO_ROOT / "config" / "prompts" / "prompt-sets.zip"
