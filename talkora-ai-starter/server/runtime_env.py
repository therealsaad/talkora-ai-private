"""Load operator-owned settings before importing the API. Never print values."""
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]


def load_runtime_env(path: Path | None = None) -> None:
    # Existing process/cloud variables always win. No shell evaluation or
    # interpolation of credential strings. Never search parent directories.
    load_dotenv(dotenv_path=path or ROOT / ".env", override=False,
                interpolate=False, encoding="utf-8-sig")
