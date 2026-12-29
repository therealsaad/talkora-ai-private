"""Opt-in synthetic Qwen GPU trial. Importing this file launches no GPU.

Never deploy or call this app until the operator approves the trial budget.
No classroom traffic, student identifiers, or production credentials.
"""
import subprocess

import modal

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
PORT = 8000

app = modal.App("talkora-qwen-trial")
image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.21.0", "transformers==5.8.1")
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "VLLM_LOGGING_LEVEL": "INFO"})
)
weights = modal.Volume.from_name("talkora-qwen-trial-weights", create_if_missing=True)


@app.server(
    image=image,
    gpu="L4:1",
    cpu=2,
    memory=16384,
    volumes={"/root/.cache/huggingface": weights},
    port=PORT,
    min_containers=0,
    max_containers=1,
    buffer_containers=0,
    target_concurrency=2,
    max_concurrency=4,
    scaledown_window=60,
    startup_timeout=600,
    unauthenticated=False,
    routing_region="us-east",
)
class QwenTrial:
    @modal.enter()
    def start(self):
        self.process = subprocess.Popen([
            "vllm", "serve", MODEL,
            "--revision", MODEL_REVISION,
            "--served-model-name", MODEL,
            "--host", "0.0.0.0",
            "--port", str(PORT),
            "--dtype", "bfloat16",
            "--max-model-len", "16384",
            "--max-num-seqs", "4",
            "--gpu-memory-utilization", "0.85",
            "--enforce-eager",  # Faster startup for the small, credit-limited trial.
            "--disable-log-requests",
        ])

    @modal.exit()
    def stop(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
