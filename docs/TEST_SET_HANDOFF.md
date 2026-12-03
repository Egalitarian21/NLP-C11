# Task A v2.2 Test-set Handoff

The existing Task A handoff already contains the development examples and the B/C interface contract. This addition provides the saved v2.2 test-set scripts only.

## Included

- Ten test-set passage IDs: P002, P004, P006, P007, P008, P010, P011, P013, P014, and P015.
- Two saved scripts per passage: `direct` and `plan_then_generate`.
- The original JSON structure needed by B and C: characters, scenes, dialogue order, `speaker_id`, `emotion`, `action`, and `source_sentence_ids`.
- A non-sensitive inventory at `examples/task_a_v2_2_test/manifest.json`.

## Not included

The repository still does not contain `data/v0.3/test.json`, textbook PDFs, complete textbook passages, API request/response logs, planning files, token or latency records, human-review materials, method mappings, or credentials. This keeps the public handoff separate from the private evaluation corpus and raw experiment records.

## Downstream use

B can iterate through `scenes` and `dialogue` in array order and use the existing audio naming rule:

`audio/{passage_id}/{generation_method}/{run_id}/{line_id}.wav`

C can use scene locations, character IDs, speaker IDs, emotions, and actions without changing the source JSON. Keep these saved scripts read-only; put measured audio, video timelines, and any human-approved edits in a separate run-specific directory.

These test-set files are saved experiment artifacts. They should not be treated as proof that either generation method is superior, and they are not a replacement for the private source dataset when semantic evidence needs to be checked.
