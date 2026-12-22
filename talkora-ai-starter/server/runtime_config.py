"""Canonical teaching runtime settings. No credentials or model downloads."""
import os

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
CANONICAL_QWEN_MODEL = "qwen3:4b-instruct"
OLLAMA_NUM_CTX = 16384
OLLAMA_KEEP_ALIVE = -1


def ollama_url() -> str:
    return os.getenv("OLLAMA_URL", DEFAULT_OLLAMA_URL).rstrip("/")


def ollama_model(*, grounded: bool = False) -> str:
    # All canonical routes must use the same installed runner and context.
    return os.getenv("OLLAMA_MODEL", CANONICAL_QWEN_MODEL).strip()


def local_ollama_url() -> str:
    address = ollama_url()
    if address not in (DEFAULT_OLLAMA_URL, "http://localhost:11434"):
        raise ValueError("Local Ollama required")
    return address


def loaded_qwen_matches(data: object) -> bool:
    """Attest the reported local runner identity and actual active context."""
    models = data.get("models") if isinstance(data, dict) else None
    return isinstance(models, list) and any(
        isinstance(item, dict)
        and (item.get("name") == CANONICAL_QWEN_MODEL or item.get("model") == CANONICAL_QWEN_MODEL)
        and item.get("context_length") == OLLAMA_NUM_CTX
        for item in models
    )
