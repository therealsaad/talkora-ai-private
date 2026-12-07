"""Canonical teaching runtime settings. No credentials or model downloads."""
import os

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
LEGACY_MODEL = "qwen3:4b-instruct"
GROUNDED_MODEL = "talkora-qwen:16k"


def ollama_url() -> str:
    return os.getenv("OLLAMA_URL", DEFAULT_OLLAMA_URL).rstrip("/")


def ollama_model(*, grounded: bool = False) -> str:
    # Preserve the existing defaults until an operator selects the installed
    # model. Explicit OLLAMA_MODEL pins every canonical teaching route alike.
    return os.getenv("OLLAMA_MODEL", GROUNDED_MODEL if grounded else LEGACY_MODEL).strip()


def local_ollama_url() -> str:
    address = ollama_url()
    if address not in (DEFAULT_OLLAMA_URL, "http://localhost:11434"):
        raise ValueError("Local Ollama required")
    return address
