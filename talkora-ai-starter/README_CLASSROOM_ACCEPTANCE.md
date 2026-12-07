# Actual classroom acceptance evidence

Use the existing application and authorized school account. Do not create a new MongoDB instance, replay real student recordings, or upload private classroom evidence to GitHub. Existing opt-in browser latency reports (`?latency=1`) export anonymous timing metrics. Coverage depends on the actual lesson instrumentation; missing or ambiguous labels are not measured levels. A complete report still requires observing sound, correct playback, interruptions, and resume behavior on the actual device.

In the existing AI environment, from talkora-ai-starter:

```powershell
python -m server.classroom_acceptance --latency-report "path/to/browser-export.json" --quality-review "path/to/educator-review.json" --min-turns 20 --p95-budget-ms 3500 --min-reviewed-per-language 20
```

The numbers in this command are example evaluation thresholds, not achieved latency or an educator-approved release target. The CLI accepts repeated --latency-report flags and deduplicates anonymous turn IDs, emits per-level p50/p95 of browser-estimated speech-end to playback-start (not provider-only time), and rejects conflicting duplicates. Missing timing is not zero. Browser telemetry does not prove audible output. Existing signed playback requirements remain unchanged.

For the educator review file, use version 1 and a reviews array. Each entry contains levelId (g00-l01 through g10-l10), language (en/hi/mr), reviewedByRole (teacher/curriculum-board), reviewed (count of actual reviewed turns), factual, curriculumAligned, ageAppropriate, languageAppropriate, safeAndRespectful, passedAll (count of turns meeting every criterion). Do not include names, learner IDs, transcripts, recordings, or examples of student speech. Enter only real observed aggregate results; do not create passing placeholders. The tool requires all three language cohorts and flags any observed safety failure. The default 95% all-criteria target is a provisional evaluation target. A submitted report meeting its thresholds is not an independently verified curriculum approval or deployment gate.

No new service, storage, model, or audio provider. Live Qwen speech is Azure-only; Priya prerecorded generation stays separate. All 110 levels are reported, including insufficient evidence.
