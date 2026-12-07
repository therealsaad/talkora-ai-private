# One AI brain. Eleven grade profiles. Multiple languages. Individualized learning for every student.

First implementation slice of the shared teaching foundation.

- `server/grade_profiles.py` defines immutable KG–Class 10 policy profiles, common multilingual guardrails and strict grade validation.
- Existing KG and Class 1 local Qwen prompts inherit the relevant profile. The authorized route, lesson-specific policies, response schema, fallback and progress ownership remain unchanged.
- No new endpoint, database, model, or workspace. Class 2–10 profiles are design scaffolding only, not student access or reviewed curriculum. No change to the Node Class 2 path yet.
- These instructions are context engineering, not fine-tuning. A model can still make mistakes: educator review, real model evaluation and per-learner context integration are required before release.

## Learn by reading the code

Read `GradeProfile`, `grade_profile`, and `teaching_policy`. A frozen dataclass describes the policy; an immutable mapping indexes grades; the function composes a trusted system instruction before lesson-specific instructions. This is conditional generation with a shared policy, not eleven models.

From the existing `talkora-ai-starter` directory, using its configured Python environment:

```powershell
python -m pytest -q tests/test_grade_profiles.py tests/test_lesson_teaching.py
python -m pytest -q tests
```

Next: reuse the validated generative coaching logic from `dev_harness/coach.py` with the authorized lesson and evidence context. Integrate Class 2 through a separately reviewed Node/Python contract; do not publish any grade based on profile availability. Real multilingual generation, streaming voice, and PDF grounding are not implemented by this change.
