# Integrated release roadmap

Do not create additional databases, services, workspaces or model downloads. Keep the real school login and existing MongoDB/S3. Never turn draft lessons into published lessons by configuration alone.

| Workstream | Acceptance evidence |
| --- | --- |
| Startup and configuration | canonical 8002 docs; one explicit installed Qwen model; matching service key |
| Runtime | local Ollama reachability/model availability and actual generation; Priya v7 identity and real WAV generation |
| Classroom | normal authorized account, exact lesson/activity, persisted MongoDB recall, reload, no synthetic replacement DB |
| Knowledge | verified textbook edition, original reviewed facts, rights, page/hash provenance; no raw textbook text in speech |
| Streaming | bounded validated Qwen output, Azure-only transport, measure first bytes and playback; no unvalidated token speech |
| Interruption | cancel pending synthesis/playback; prevent stale audio and progress receipt; restore listening safely |
| Coverage | KG–10, ten levels each; existing approval/authorization unchanged; per-level acceptance |
| Quality | educator review of multilingual explanations, factuality, age fit and support; p50/p95 end-to-end latency on actual hardware |

Code tests and health responses do not equal live classroom acceptance. Record actual evidence before enabling new features.

For actual classroom evidence, see [classroom acceptance reporting](talkora-ai-starter/README_CLASSROOM_ACCEPTANCE.md). No measured results or approvals are bundled.
