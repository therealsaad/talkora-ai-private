# Modal Qwen synthetic staging trial

This is an optional, isolated inference server, not the canonical Railway teaching brain. No code in the existing launcher imports this module. Nothing is provisioned by a Git checkout or syntax check. Do not schedule any deployment or attach production clients.

## Prepare without compute

1. Confirm the authorized school workspace and the available credit. A $1 balance is a limit for a short synthetic trial, not a guarantee that a cold build and model load fit. Check the current GPU/CPU/RAM rates and set the workspace spend cap with the administrator. Do not unlock or purchase credit automatically.
2. Install the Modal client and authenticate using the official setup flow. Use the existing authorized workspace.
3. Validate this Python file with `python -m py_compile deploy/modal_qwen_candidate.py`. This does not import Modal or start a job.

## Only after separate operator approval of the test window

From the `talkora-ai-starter` directory: `python -m modal deploy deploy/modal_qwen_candidate.py`.

The image build, model download, and container startup can consume credits. One L4 GPU at most, zero minimum and buffer replicas, 60 seconds idle scale-down. Idle storage is separate. No periodic requests or public load tests. If the balance or startup is not sufficient, stop the trial; do not auto-purchase or retry indefinitely. Do not add the URL to production.

The endpoint is authenticated. Create a scoped Modal proxy token for the trial environment in the dashboard. Store its ID and secret in an approved secret store (never paste into chats or commits). The existing canonical brain staging adapter accepts an OpenAI-compatible endpoint path ending in `/v1/chat/completions` and bearer credentials; Modal proxy tokens support the `ID.SECRET` bearer format. Only the isolated Railway staging service may be configured after the endpoint is verified.

For testing, invoke the authenticated endpoint with only synthetic classroom examples; check model identity, unauthenticated denial, strict JSON reply and usage envelope, semantic and wrong-answer fixtures, and English/Hindi/Marathi teacher feedback. Cold-start 503s are expected before the server listens; allow bounded warm-up within the approved window. Stop on any unexpected billing, missing authorization, or failed contract. Full 16k context, latency, and capacity are separate acceptance gates.

## Stop

Use the Modal dashboard's Stop app action for `talkora-qwen-trial` (or `python -m modal app stop talkora-qwen-trial`) and confirm no associated containers remain. This permanently stops that app deployment; it can later be recreated from this file. The source remains. Review storage charges before retaining or removing the trial weights volume. Never stop another app or delete another volume.

## References

- https://modal.com/docs/examples/vllm_inference
- https://modal.com/docs/guide/servers
- https://modal.com/docs/guide/webhook-proxy-auth
- https://modal.com/docs/guide/budgets
- https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/commit/cdbee75f17c01a7cc42f958dc650907174af0554
