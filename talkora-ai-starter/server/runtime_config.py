"""Canonical teaching runtime settings. No credentials or model downloads."""
import os

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
GROUNDED_MODEL = "talkora-qwen:16k"
OLLAMA_NUM_CTX = 16384
OLLAMA_KEEP_ALIVE = -1


def ollama_url() -> str:
    return os.getenv("OLLAMA_URL", DEFAULT_OLLAMA_URL).rstrip("/")


def ollama_model(*, grounded: bool = False) -> str:
    # All canonical routes must use the same installed runner and context.
    return os.getenv("OLLAMA_MODEL", GROUNDED_MODEL).strip()


def local_ollama_url() -> str:
    address = ollama_url()
    if address not in (DEFAULT_OLLAMA_URL, "http://localhost:11434"):
        raise ValueError("Local Ollama required")
    return address
