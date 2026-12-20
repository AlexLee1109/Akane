# 7S8H-A · Concurrent GPU Inference

**Implemented, experimental, OFF by default.** In the single admitted native run on an 18 GiB Apple M3 Pro, Qwen advanced by **90 private draws during Gemma's 88-sample response**, including 84 during visible output. The first visible text arrived 1.706 seconds after the message. The background result reached its original conversation exactly once. Physical GPU kernel overlap remains unknown. The production pair registry is still empty.

## Enable or disable

1. Open Settings → Runtime → Model and delegation settings. The local UI edits in this workspace label the tab **General**.
2. Select **Independent** and leave automatic and asynchronous delegation enabled. Under **Advanced model settings → Background intelligence · L2**, leave the remote URL empty and **Load L2 on demand** checked. Use the standard local models and contexts.
3. Check **Concurrent GPU Inference** for experimental ON, or clear it for protected sequential OFF. The control reads “Allow Gemma and Qwen to generate simultaneously on the GPU when memory resources permit.”
4. **Save**. Allow active work to finish, then quit and restart the companion backend. Reloading the view alone leaves the running policy unchanged. Reopen Settings and use **Refresh status**. A saved change can differ from the active configuration until restart.

The existing `NEXT_L2_CONCURRENT` boolean persists in the companion's atomic `runtime-settings.json` in the runtime preferences directory. A custom data root uses its existing sibling settings directory. Highest priority first is `AKANE_NEXT_L2_CONCURRENT`, bare `NEXT_L2_CONCURRENT` in the environment, local configuration, saved preference, then OFF. Set `AKANE_NEXT_L2_CONCURRENT=true` or `AKANE_NEXT_L2_CONCURRENT=false` in the backend launch environment before starting. Remove overrides and restart to return control to Settings. Overrides lock the field. A previously explicit true value now grants experimental permission. This workspace had no such value. H1 used a process-only override and a private synthetic store. User settings were left unchanged.

## What the switch controls

Previously the setting defaulted true while generic native overlap was disabled. The verified local route required membership in an empty release registry. Even a listed pair would have installed `DeviceTurns`, granting one device lease at a time and suspending Qwen at checkpoints for foreground demand.

[Startup and status](../app/session.py) now evaluate the explicit request separately. The independent local route requires lazy Qwen, the standard paths, 4096/2048 contexts, automatic asynchronous deliberation, the 120-second worker budget, verified M3 Pro host, and the existing per-role profile checks. They check file identity, size and GGUF directory, the pinned 0.3.38 binding and native library hashes, last-output support, Gemma lazy embedding ON and Qwen AUTO. Metal availability is mandatory at construction. An unsupported deployment stays on its existing safe path or fails startup if the model itself cannot run. Shared and remote owners never enter this experiment.

- **OFF** keeps the protected flow. Park Gemma when idle, close it, verify release, execute authorized Qwen work, unload and verify, restore Gemma and deliver. Parked foreground requests retain the existing draft and retry behavior.
- **ON** allows an attempt. [Residency](../app/ai/inference/resources.py) verifies exclusive GGUF ownership and resource admission per lease. Each model keeps its own [native slot](../app/ai/inference/model.py), model, context, batch, KV and recurrent state, sampler, seed, metrics, cancellation and scheduler. The binding uses separate Llama instances and ctypes native calls. Its backend and physical Metal device remain shared. No global overlap capability was enabled.
- The experimental route installs no device turn arbiter. Foreground dispatch can defer new work and interrupt preemptible maintenance. An active reasoning task keeps running through ordinary foreground demand. Only resource, cancellation, lifecycle and timeout controls may stop it. Existing task authorization, attribution, delivery deduplication and reset contracts remain in force.

### Reading Settings and health

Use `GET /health` → `inference.l2`. The Settings endpoint distinguishes configured and effective configuration plus `restart_required`. The configured concurrency flag alone says nothing about actual generation. Inspect `concurrent_requested`, `experimental_allowed`, `pair_qualified`, `execution_policy`, `last_lease_mode`, `last_lease_reason`, `concurrency_state` and `concurrency_reason`. A simultaneous lease authorizes sharing. Only the sampling state establishes active progress.

| State | Meaning |
|---|---|
| `disabled` | No active request. Standard local execution is protected. |
| `experimental_requested` | Compatible opt-in awaiting work. |
| `waiting_for_admission` | Work pending, checking admission or loading. |
| `both_resident` | Both owners present. Sampling overlap has yet to be established or has ended. |
| `simultaneous_generation` | Both generators remain open and their first-to-latest sample intervals intersect, with at least two samples each. |
| `protected_fallback` | Current or last lease used protected execution after an incremental shortfall. The reason includes required and observed bytes. |
| `refused` | Ownership, resource admission or load failed. Check the reason and last load failure. |
| `resource_interruption` | Running guard or pressure reclamation stopped work or evicted the worker. |
| `unsupported_backend` | Mode, host, profile or reasoning configuration precludes the experiment. |

Status is a snapshot. A refresh can miss a short interval. A past lease outcome can remain visible until the next lease. The live indicator does not measure GPU occupancy.

### Admission and recovery

The calibrated cold floors remain 7,168 MiB for Gemma and 9,216 MiB for incremental Qwen, including 1,536 MiB running reserve. Post-weight admission retains 512 MiB above reserve. Entry and background work require normal pressure, valid counters, at least 10% available, no swap growth and at most 8 MiB pageout growth. The existing resident-foreground warning and reclamation policy, 32 MiB paging limits, cold-load deadline, cooldown and shutdown drain remain in place.

Only a cold incremental capacity shortfall with a passing running check may switch to a single protected handoff before construction. Unsafe pressure, invalid counters and uncertain holders cannot trigger that fallback. A failed constructor or running attempt gets no automatic second attempt for the task. The guard signals cancellation, the owner unwinds before release, and experimental Qwen unload also checks for remaining holders. Failed release blocks reuse. Foreground recovery still depends on its own guard.

## H1 native evidence

[Raw ledger](step7s8ha/H1.jsonl) · [single-use observer](step7s8ha/native.py) · [offline verifier](step7s8ha/verify.py). **Do not repeat H1.** Times are seconds from the observer's monotonic origin. The observer records draw positions, timing and sampler identities without private token contents. Public text is synthetic. Both models reported MTL0 Apple M3 Pro and full GPU layer selection (the binding expands −1 to 2147483647). The native console reported unified memory, shared buffers and residency sets. Existing 512/256 batches, Q8 caches, sampling settings and reasoning allowances were unchanged.

| Seconds | Observation |
|---|---|
| 5.091–9.253 | Gemma opened, delegated and acknowledged the seats task. Task, turn, source, profile, conversation, session creation time and content digest matched. |
| 14.870–17.246 | Qwen opened alongside Gemma, began generation at 15.111 and drew its first private token at 16.031. A separate rainy-morning chat arrived after 24 private tokens. |
| 17.475–18.626 | Gemma began the 794-token prompt and sampled after 1.151 seconds. Qwen had completed 33 draws before this sample. |
| 18.626–26.346 | Gemma samples 1–88. Qwen private draws 34–123 occurred at 18.669–26.346. Both positions advanced on separate scheduler threads and contexts. |
| 18.952–26.223 | First through last visible chat output. Qwen draws 39–122 fell strictly inside. Chat completed at 26.354 without delegation. |
| 26.391–71.849 | Qwen continued for another 900 private draws through 1,023. The existing 1,024-slot allowance reserves the boundary. The private time allowance was 72 seconds and final allowance 256 tokens. |
| 80.290–84.969 | Qwen stopped normally with 72 finding tokens. Worker completed at 80.713. Gemma delivered Pine at $93 with $7 remaining to the order conversation. The receipt was consumed with three messages. |
| 85.031–85.410 | Qwen and Gemma each closed once, both schedulers drained, reopen found three messages and zero pending findings. Both GGUF holder checks passed again after process exit. |

Native binding IDs, context wrappers, batches, model wrappers, per-owner locks, scheduler identities, cancellation tokens and sampling state differed. Context preparation reset Gemma before its first draw. No reset or close occurred during the overlapping draw intervals. Qwen kept one private sampler and uninterrupted increasing positions across the chat. Each device-turn flag was false. This demonstrates simultaneous generation progress on two Metal-backed owners in one run. Metal can serialize individual kernels. No kernel trace, sustained-load qualification, latency distribution or general deployment guarantee follows.

### Resource observations

All 180 recorded policy checks passed. The initial VM pool was 13,781.88 MiB and incremental admission saw 10,760.45 MiB. The lowest sampled pool was 4,701.83 MiB, with minimum available 26%, pressure level 1 throughout, zero swap and 2.83 MiB pageout growth across the run. Sampled process maxima at guard checks were 7,449.70 MiB resident, 672.93 MiB Darwin physical footprint and 179.59 MiB compressed. RSS includes resident mappings. The footprint ledger is a separate process charge. Neither figure isolates Metal allocations. Post-exit host pressure was 1 with no swap. No native refusal, cancellation, fallback or pressure stop occurred in H1. Prior 7S8F pressure evidence remains valid.

## Verification and rollback

- [Scripted ownership tests](../tests/test_lazy_duplex.py) force Qwen → Gemma → Qwen → Gemma → Qwen progress through the real schedulers. They check holder refusal, protected fallback, pressure unwind, cancellation, shutdown, single consumption, replay rejection, reset and release. [Configuration and timing tests](../tests/test_step7s8ha.py) cover restart, ON/OFF persistence, override locks, incompatible profiles and sampling boundaries. [Settings checks](../tests/test_step7s8ha.cjs) cover the control and status wording. No interactive desktop click-through was performed.
- A sandbox listener denial was resolved with ephemeral loopback access. The first full run caught two shared-owner status regressions, fixed in aa5a8a9. Final clean exports followed the [7S8G export procedure](step7s8g/VERIFICATION.md) at aa5a8a9. Tracked Python passed 375 tests and 215 subtests with eight vocabulary skips. Maintained Python passed 1,112 tests and 464 subtests with eight skips and one missing Qwen digest fixture in the model-free export. [Guarded CPU supplemental checks](step7s8ha/V1.jsonl) passed all nine omitted cases. Node passed 18 tests in the tracked export and six focused checks in the working UI.
- Replay from the repository root with `.venv/bin/python -B docs/step7s8ha/verify.py`. This checks the recorded product and observer hashes, timing spans, ownership, delivery, drain and release without loading models. See [progress](step7s8ha/PROGRESS.md) and [terminal checkpoint](step7s8ha/RESTART.md).
- Local history from bd8a713 includes 13d24fe for the feature and tests, aa5a8a9 for shared health parity, b8f88c1 for the guarded experiment plan and 35d79f2 for the evidence. The final documentation commit contains this file. No push. Original staged and unstaged UI changes were preserved separately. The pre-existing untracked maintained test_config.py received only the new default expectation and remains untracked.
- **Operational rollback** is OFF, Save and restart, or launch with `AKANE_NEXT_L2_CONCURRENT=false`. Confirm `disabled` and sequential local policy. For source rollback use a separate clean worktree at this handoff. Run `git restore --source=bd8a713 -- app/config.py app/session.py app/ai/inference/resources.py app/ui/static/index.html app/ui/static/runtime-settings.js tests/test_lazy_duplex.py tests/test_step7s8ha.py tests/test_step7s8ha.cjs`, review the scoped diff and commit those paths there. Retain the evidence for replay at the original revision. Leave the override false because the previous default requested sharing. Never reset the dirty workspace or delete conversation data.

7S8H-A ends here. No later phase started.
