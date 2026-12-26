# Phase 2 — Universal classroom intelligence candidate

This is a change to server.main and its existing semantic routes, not a second
application. Depends on the Phase 1 provider PR. Existing local Ollama,
auth, curriculum, release gates, progress, and KG remain unchanged. No student
data or cloud calls are needed for the offline tests.

| Work | State |
|---|---|
| 2.1 — Inventory active classroom/rubric contracts | Ready: existing Qwen-first routes, teacher feedback, and registry mismatch identified |
| 2.2 — Mirror Class 4 Likes and Dislikes | 12 exact existing backend rubrics, flags and fingerprint |
| 2.3 — Extend bounded natural expressions | 14 scoped finite patterns (Class 1 and 4), model-only novel decisions |
| 2.4 — Vocabulary, grammar, sentences and opinions | Existing reviewed routes preserved; opinion prompt distinguishes guided practice and independent opinions |
| 2.5 — Incomplete responses | Opt-in model evaluation for reviewed partials, never sufficient for mastery |
| 2.6 — Natural help and correction | Companion backend PR uses existing authored contextual help and locale feedback; no grade on a help turn |
| 2.7 — Progress safety | Existing signed playback ACK/receipts remain sole authority |
| 2.8 — Release verification | Offline contracts only; live model, multilingual educational accuracy, CI and hosted classroom certification outstanding |

With TALKORA_SEMANTIC_INTELLIGENCE_V2_ENABLED=true on both services, new
expressions use the actual utterance instead of a substituted model sentence.
The closed policy does not authorize free-form learner speech or arbitrary
names. It is not a comprehensive semantic understanding benchmark. Existing
reviewed partials cannot be upgraded to match. Both services fingerprint the
new finite policy and Python reports actual configured flags. Grade 4 remains
under its existing separate semantic and independent recall flags.

Run Python test_semantic_intelligence.py and test_model_provider.py in CI.
The new expressions require real-Qwen positive/negative evaluation—including
Hindi/Marathi phonetic STT cases—and educator approval before enabling in live
classrooms. No arbitrary personal speech, unrestricted provider calls, or
kindergarten changes. The Phase 1 cloud stage is still not student-certified.
