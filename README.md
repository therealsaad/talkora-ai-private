# Talkora AI Services

One AI brain. Eleven grade profiles. Multiple languages. Individualized learning for every student.

| Directory | Role | Port |
| --- | --- | --- |
| talkora-ai-starter | Canonical authenticated teaching brain (Qwen, reviewed knowledge, learning recall) | 8002 |
| priya-service | Priya Indic Parler-TTS, approved prerecorded audio generation | 8001 |
| qwen-service | Historical snapshot; do not launch for the current app | — |

Node owns authorization, MongoDB learning data and progress. Azure Speech voices live teacher responses; Priya creates reviewed prerecorded curriculum audio for the existing S3 bucket. Sarvam handles live STT. The AI repo does not need MongoDB credentials or S3/Azure credentials for the teaching brain.

See [canonical startup](talkora-ai-starter/README.md), [Priya startup](priya-service/README.md), and [rollout roadmap](ROADMAP.md). Model weights, generated audio, PDFs, runtime data, secrets and virtual environments stay local. Never expose the private Python services to the browser or public network.
