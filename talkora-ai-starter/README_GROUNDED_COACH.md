# Grounded multilingual teaching: shared brain, Class 2 consumer

This is the first reusable generative coach slice of the existing authenticated 8002 service. It takes the server-authorized objective, current lesson facts, requested-language hints and bounded saved activity evidence counts. It reuses the old harness's bounded local inference pattern and the new grade profiles, not the harness's synthetic positional facts.

The existing /v1/brain/respond route consumes an optional strict class2Context. Only g02-l01, with a service key of at least 32 characters and TALKORA_CLASS2_QWEN_PILOT=true, is eligible. Node must authorize the lesson/activity and own progress. Draft/synthetic contexts are development/test only. No direct student exposure; no additional database. Independent checks remain outside generative coaching.

Output contains advisory wording only. Rejects malformed output, extra model fields and obvious unsafe/overlong speech; caller keeps authored fallback. These checks are not a semantic, language-quality or child-safety certification. No personal-memory strings, student IDs or history are sent in this new context. Current student speech is necessary input; do not log it. Model setting OLLAMA_MODEL defaults to talkora-qwen:16k for this coach.

Run tests from talkora-ai-starter in its existing Python environment:
```
python -m pytest -q tests/test_grounded_coach.py
python -m pytest -q tests
```

Companion Node producer required before classroom use. Deploy reviewed Python consumer first; existing clients remain compatible. No PDF ingestion, full persistent-memory retrieval, streaming TTS, educator approval or live voice acceptance is claimed here.
