# Phase 7S4A · L3 memory and continuity reliability

December 7, 2026

**Verdict · BLOCKED on native qualification.** The L3 changes, deterministic verification, and authorized live storage move are complete. The native tests did not produce a delegated finding. Resume at the native gate below before declaring 7S4A passed.

## Confirmed failure paths

- A stale finding archive could block publication and recovery when its session ID or creation time differed. The worktree already contained a mismatch fix. Malformed archive envelopes still blocked publication, and one malformed receipt could suppress all valid siblings during recovery.
- The Qwen worker prepared all optional evidence before enforcing exact token limits. Optional context could exceed the input allowance or consume private reasoning slots that were available to the required task. A corrected memory in a queued task also caused the entire task to fail.
- Automatic L1 assembly treated damaged summaries, segment manifests and approved-memory data as mandatory. Startup also opened and validated the optional memory store before loading the models. A required input could fit by itself and still be rejected when even the last protected exchanges stayed in the prompt.
- Production preferences and the companion still resolved `akane_next/data/` at baseline. Historical logs did not establish which failure path made deleting storage appear to help.

## Changes and ownership

- Finding reads skip invalid receipts individually. Publication preserves a malformed or foreign archive under a private orphaned filename, then commits a current-session archive under the existing profile lock. Origin revision, acknowledgement, current and explicitly attached sources, result provenance, and delivery markers retain their checks. The stored evidence identities match the context supplied to Qwen. Valid sibling findings and original invalid bytes remain available in storage.
- L2 fits whole optional exchanges and approved quotes using the real model preparation path, after protecting the exact task and attached messages. It keeps the output reserve and the private reserve available to the required-only prompt. A known superseded quote is omitted. A revoked approval, foreign evidence, or changed required source still fails authorization. Approved quotes carry the source date and any explicit event date.
- Automatic L1 context can fall back to original dialogue when a summary, manifest, or memory projection is invalid. Startup can proceed when approved memory data is unavailable, and automatic fallback preserves its bytes. Under token pressure, earlier exchanges can yield to the current request and reserve. Explicit selection and memory operations keep their validation.
- The companion's single-profile store now lives directly in `app/memory/`. The default session, finding, and summaries use `popup` filenames. Stored UUIDs, permissions, and lock files retain their original identities. Other sessions keep UUID filenames, and explicitly selected multi-profile stores keep their profile directories. The same store implementation opens both layouts and validates the profile binding before serving records.
- The authorized live store first moved as a directory, then flattened offline under the profile and server lock checks. Migration preserved the profile contents, modes and inodes, verified file digests, and removed the empty former directories. Production reopened `sessions/popup.json` at revision 7 and verified all seven exchanges without editing the store. Its finding file also moved to `findings/popup.json`. No saved runtime preferences were present in the live store. An isolated move verified existing preferences, approved memory, a durable finding, lock contention, multiple profile and filename conflicts, and rollback on rename failure.

## Storage upgrade

On macOS, stop Akane and close tools using the former store. Run the offline migration from the repository root with the default storage configuration.

```sh
.venv/bin/python -m app.companion.migrate_storage
```

The command accepts one former store at `akane_next/data/` or `app/memory/data/` and requires the expected single profile. It verifies the moved files before removing the empty previous directories. If an abrupt interruption leaves `app/.memory-migration/`, keep the marker and inspect the staged former store and current destination before resuming. The application refuses to initialize the default store while that marker or a former store exists. Update any `AKANE_NEXT_DATA_DIR` value pointing to either former default path.

The default preferences file is `app/runtime/runtime-settings.json`. Custom L3 overrides use their own `.settings` sibling directory. For a custom store with an existing `runtime-settings.json`, move that file to the private `.settings` directory while the app is stopped. The companion flags a remaining old preferences file so a conflict cannot silently reset settings.

## Verification

| Check | Result |
| --- | --- |
| Focused Python continuity, token fit, corruption, isolation, delivery, settings and restart suite | 297 passed, with 122 subtests. The run included localhost tests and used the host's macOS memory counters. |
| New regression tests against the exported staged checkpoint | 8 passed. |
| Whole worktree baseline | Collection stops on a pre-existing `_VOICE_EXAMPLES` import. With that file excluded, the baseline had 64 failures, 838 passes and 5 skips. The in-sandbox comparison run still had 64 failures, with 842 passes and 5 skips. Existing character and task-status expectations and sandbox restrictions were observed. |
| Frontend task checks | Two passed. The existing polling assertion failed in `test_background_task_polling.cjs`. Phase 7S4A did not edit the frontend. |
| Production storage and ignore rules | The companion uses `app/memory/` and settings load and save use `app/runtime/`. Private storage, migration staging and GGUF files are ignored. The checkpoint contains no runtime data or model files. |
| Native application journey | Gemma loaded on Metal in both isolated attempts. Both foreground turns cancelled before a delegated job completed. The first emitted part of a direct reply, and the second emitted no text. The precise foreground cancellation causes were not captured. |
| Controlled Qwen with approved L3 memory | The production scheduler and detached executor accepted the synthetic source exchange. The native resource guard cancelled during cold load before prompt preparation or sampling. The task produced no finding. This check cannot assess model reasoning quality. |

Native logs for this run are in `/private/tmp/akane-7s4a-native-1207/`, including `native.log`, `native-2.log` and `controlled-2.log`. The controlled attempt began at normal pressure with a 10,473,209,856-byte VM pool. No resource thresholds, sampling settings or model configurations were changed.

## Checkpoint scope

The checkpoint changes 15 runtime, migration and configuration files at **+518/−138**, and two test files at **+278/−4**, excluding this handoff. The files are `.gitignore`, `app/core/config.py`, `app/companion/{migrate_storage,next_adapter}.py`, `app/ai/{contracts,detached,host}.py`, `app/ai/background/native.py`, `app/ai/conversation/context.py`, `app/ai/continuity/{compaction,context,json_store,memory,segments,task_findings}.py`, and `app/tests/{test_l3_reliability,test_next_production}.py`.

The worktree's edited README and untracked `.env.example` also reference the new path. Existing untracked configuration, automatic-context, incremental-compaction and lazy-duplex tests were updated for the changed contracts. These worktree updates were kept outside the scoped checkpoint along with unrelated user edits.

## Continuation point

Resume 7S4A with one isolated, guarded automatic delegation when the Mac can sustain the configured native models. Use the established workshop fixture with a related approved memory. Confirm the L2 prompt contains authorized evidence, the structured result is archived, and a fresh companion opens the same session, approval and finding and completes a subsequent turn. Compare the finding against the fixture separately from admission and persistence. The native completion and restart gate remains open.

A damaged summary or segment manifest is bypassed and retained. Automatic maintenance still reports its validation failure until that artifact is repaired offline. An unsafe filesystem entry at a finding path is withheld from recovery and needs local inspection. Analytical semantic recall is outside 7S4A.
