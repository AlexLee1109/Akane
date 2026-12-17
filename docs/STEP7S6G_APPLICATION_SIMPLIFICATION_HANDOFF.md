# Akane 7S6G · Application consolidation

**PASS WITH LIMITATIONS** for engineering. The protected sequential application path completed once, including reopening. Answer quality remains **ISSUES**. G ends here. H has not started.

## Checkpoints and workspace

Started on main at `6f4572d647b01e25f7dc7b306285c3ae8bd3967e`, five ahead of origin/main, F app tree `9cc9c0ba7a90e0bd375cee948938a247ccfa31b5`. G1 `d792619` configuration, G2 `c95820f` storage and `95326de` application, G3 `17b0643` UI, final production `69bf6ee7df3d10d8d2ec6c5b838a79e97e74d028`. Qualified app tree `145009abcaa62f8e9fed6bfffe994e3a71d97f1a`. Evidence commits `e19e176` and `791299c` plus this documentation checkpoint bring main to 13 ahead. No push. [Progress and commands](STEP7S6G_PROGRESS.md).

The index retains popup.py and index.html (+80). Unstaged changes remain +560/−220 in .gitignore, pyproject.toml, assets.py, popup.py, app.js, index.html, runtime-settings.js and styles.css. Reversing only G's overlapping edits in temporary copies restored the original index and working files independently, byte for byte. The [local patch](step7s6g/workspace.patch) covers 42 scripts, seven tests and the service launcher. Reverse application with `--unidiff-zero` restored all 143 inventoried readers and the previous F patch still reverse-checks there. Identical 6,329 untracked paths and unchanged checksums for the local avatar, 189 animation directory files, icons and untouched scripts. Entry fingerprints are in progress. Final Git binary SHA-1 with eight-digit abbreviations follows. Context changed on shared paths.

| Index | Working vs index | Combined |
| --- | --- | --- |
| 8d99346eb9c000f5c1a113abc9653787ca94f30b | b1c190f96fd7af12faa11f477ab97cbd275730b9 | 15b49fc58a8a9e400ac3e2c72ee1207a94eac1ec |

## Physical layout

Complete tracked app trees grouped by directory. Each row lists direct files. The root listing expands app and the relocated example.

    F close / G entry
    ./  .github .gitignore README.md app docs pyproject.toml scripts tests website
      app/  __init__.py __main__.py server.py
        ai/  __init__.py __main__.py contracts.py host.py terminal.py
          background/  __init__.py remote_worker.py
          conversation/  __init__.py character.md character.py context.py conversation.md decisions.py interaction.py
          inference/  __init__.py cancellation.py model.py resources.py templates.py
          memory/  __init__.py compaction.py context.py files.py findings.py maintenance.py memory.py retrieval.py storage.py
          reasoning/  __init__.py findings.py reasoning.py remote.py scheduler.py tasks.py
        companion/  __init__.py memory_reset.py migrate_storage.py next_adapter.py relocate.py server.py
        core/  config.py
        secrets/  local_secrets.py.example
        ui/  assets.py popup.py
          static/  akane.icns app.js background-tasks.js index.html runtime-settings.js styles.css subtitles.js

    G production
    ./  .github .gitignore README.md app docs pyproject.toml scripts secrets tests website
      app/  __init__.py __main__.py config.py server.py session.py
        ai/  __init__.py __main__.py contracts.py host.py terminal.py
          background/  __init__.py remote_worker.py
          conversation/  __init__.py character.md character.py context.py conversation.md decisions.py interaction.py
          inference/  __init__.py cancellation.py model.py resources.py templates.py
          memory/  __init__.py compaction.py context.py files.py findings.py maintenance.py memory.py migration.py retrieval.py storage.py
          reasoning/  __init__.py findings.py reasoning.py remote.py scheduler.py tasks.py
        ui/  assets.py popup.py
          static/  akane.icns app.js background-tasks.js index.html runtime-settings.js styles.css subtitles.js
      secrets/  local_secrets.py.example

In both workspaces `models/`, `images/`, `.agents/`, `.venv/`, `.akane-storage/`, private `app/memory/` and `app/secrets/local_secrets.py` remain local. No root data/, runtime/ or app/runtime/ was created. G moved only the example to root secrets/. The local static overlay in both trees adds appearance.js, mouth-animation.js, vtuber_model.png, icons/{close,memory,minimize,send,settings,trash}.svg and .akane-mouth-v18/{000…185.png,config.js,installed.json,mouth.png}. Private contents and generated caches excluded. The two retired package directories are absent on disk too.

## Ownership and retirement

| Former implementation | Current owner, supported entry and proof |
| --- | --- |
| core/config.py | app/config.py owns SETTINGS, precedence, preference transactions, paths and restart comparison. Migrated CLI, app, UI, AI diagnostics, launchers, tests and package discovery. No ignored headers keyword. Inference validates GGUF role and file eligibility. |
| companion/server.py and app/server.py forwarder | app/server.py owns create_app, APP, lifespan, loopback server and popup thread, all 26 route registrations, error/status translation, NDJSON and disconnect cancellation. Both chat routes share commands and execution. Checked actual authenticated listener, host/origin rejection, sessions and failed startup unwind. |
| companion/next_adapter.py | session.Application owns one running lifetime, profile lease, owner wiring, warmup, session switch, active-turn lock, replay cache, pending edits, health and public projections, worker handoff, delivery thread, reset and teardown. A single restore entry covers retries. Removed the two private scheduler/model proxies and migrated readers. |
| Adapter authority and translation | ai/host.py checks source, scope, replay, task readiness, admission, turn authority, pins and delivery. reasoning/scheduler.py derives task status, tasks.py projects manual jobs. memory/memory.py projects approved and proposed records. Session snapshots capture readiness and capabilities under lock. HTTP selects public fields. Inference retains construction, leases, guarded residency and cancellation. No persistence lock spans model generation. |
| companion/memory_reset.py | Session closes admission, drains owners and clears native context while retaining weights. memory/storage.py holds the lease and resets the profile, files.py validates descriptors and purges the closed store. Synthetic busy, successful and failed resets covered. |
| companion/{migrate_storage,relocate}.py | One offline interface, `python -m app.ai.memory.migration` with flatten, migrate or rollback. Updated README, imports and CLI checks. Original journals, no-replace guarantees, idle checks and startup fences retained. |
| companion/__init__.py | Removed after consumer migration. No compatibility package. Historical snapshots stay tied to their own revisions. All production paths, 14 tracked diagnostics, HTTP fixtures, tests and the local launcher use current owners. |

`python -m app popup` starts PopupApp, connects to a ready backend or starts the same threaded server. `python -m app server` and `app.server:APP` use the same factory. Default construction waits for ASGI lifespan. Headless startup does not import pywebview. `python -m app.ai` and `akane-next` retain the explicit single-model diagnostic chat and session commands. terminal.py needs its own console interrupt and custom context handling. background/{__init__,remote_worker}.py remains for the supported separate-host `python -m app.ai.background.remote_worker` CLI and launchers until H.3 migrates and verifies them.

The [22-case freeze](step7s6g/settings.py) matched F. For ordinary settings first defined wins across AKANE-prefixed environment, supported bare aliases, local configuration, saved runtime keys and defaults. Explicit false and empty overrides retain their individual parsing rules. Settings validate before writes and expose active versus pending restart state. Independent 4096/2048 Gemma/Qwen, auto, async, lazy, concurrency capability, qualified implicit thinking and 120 seconds remain effective by default on the audited setup. Shared, remote, invalid, collision and override cases covered. No model, dependency or instruction edits.

Configuration selects the prepared root settings file or legacy file and the root runtime directory or legacy directory. Duplicates fail closed. Custom stores retain sibling .settings. Memory file code checks activation and journal authority. No credential move, live purge, conversation read or personal cutover. Keep legacy locations until separately authorized. [Offline procedure](../README.md#persistence) covers a protected backup, stopped clients, single destination, validation and rollback. Move credentials and preferences independently as described immediately above that section.

assets.py isolates static allowlisting, local artwork paths and optional website fallback from AppKit. popup.py binds native commands directly and shares authentication and nonredirecting settings transport. app.js consolidates composer events and shares live task states with background-tasks.js. Kept the user's settings, appearance, subtitles, styles, HTML, staged cursor additions and working removal separate. No visual redesign or artwork deletion.

## Counts

A method on tracked exports, physical split lines, nonblank by stripping, top-level Python classes/functions and direct methods, public callable names by visibility, distinct internal source edges. Runtime-generated files excluded.

| Metric | F | G |
| --- | ---: | ---: |
| Tracked app paths | 54 | 49 |
| Source files | 52 | 48 |
| Python files | 44 | 40 |
| Python lines | 15,584 | 15,521 |
| Total lines | 19,817 | 19,704 |
| Nonblank | 17,815 | 17,707 |
| Classes | 143 | 143 |
| Functions | 238 | 243 |
| Methods | 466 | 459 |
| Combined | 704 | 702 |
| Public callables | 375 | 375 |
| Internal edges | 161 | 157 |
| Tracked JS files / lines | 4 / 3,026 | 4 / 2,976 |
| Local top-level JS files / lines | 6 / 3,374 | 6 / 3,324 |
| Tracked CSS files / lines | 1 / 1,010 | 1 / 1,010 |
| Working CSS files / lines | 1 / 1,396 | 1 / 1,396 |

One desktop/HTTP construction implementation, one settings implementation, one actual server implementation, one route registrar and one configuration path owner before and after. Server entry modules went 2 → 1, standalone adapter 1 → 0, and session lifetime owner 1 → 1. Memory still decides safe activation. Static assets have one resolver instead of split route and manifest logic.

The adapter went from 1,273 lines and 74 definitions including nested functions to 1,117 and 62 in session.py. Host grew 48 lines. The server pair went from 520 to 490 lines. Migration went from 472 to 461. Configuration grew 45 lines for private location selection, collision handling and consolidated transactions. Net deletion is modest, 63 Python lines and two callables. Moving authority, adding safety checks and keeping the stateful session owner account for much of the retained code. The 35–38 target was missed. Merging session locks into HTTP, offline migration into online storage, or UI asset resolution into popup would compromise headless or lifecycle separation. Remote retirement and further AI consolidation belong to H. No native memory savings inferred. New coverage adds 232 Python and 21 JS lines outside production.

## Qualification

| Evidence | Outcome |
| --- | --- |
| Deterministic and conditional Python | Clean export 318 passed, eight vocabulary skips. Linked export 326 passed. Both 215 subtests. Established overlay 1,064 passed, 464 subtests, exact historical 738 ID set preserved. Two stale local fixture constructors corrected after the first overlay run. No assertion removed. |
| Integration | Shared, independent, lazy and remote startup, malformed files, rollback, authenticated loopback, invalid requests, session isolation, disconnect, retry, cancellation, manual and automatic work, shutdown, publication, durable acknowledgment, pinning, revalidation, withdrawal and exactly-once delivery covered. All profiles synthetic. |
| Frontend | 17 Node tests on tracked and local UI. Local syntax checks, 12 HTTP resource comparisons and hidden native WebKit file load passed. Mock model, decoded avatar, labelled controls, bridge methods, synthetic chat state and shutdown checked. WebKit transparency API warning. Visible interaction, keyboard, assistive technology and visual parity remain unqualified. |
| Actual GGUF vocabularies | Both families. F native and C prompt freezes byte-identical to F. Character 294, conversation 205, combined 499 and routing 136 tokens. B/D/F ordered 46/38/50 matched excluding only top-level millisecond timing fields. [C's 19 count changes](step7s6c/paired.txt) retained. G.3 9/9 including fixed-ID 1,530/1,535 and bounds 6/5. |
| Persistence | 20/20 frozen byte rows, 43 forward and 42 reverse hard interruptions recovered. Prior fixtures adapted only for current imports and removed keyword. |
| Distribution | Clean source and offline wheel installed to an isolated target. Every tracked app file matched archive, wheel and installation byte-for-byte. No core, companion or development code required. Unrelated working directory checked real CLI dispatch, mock-model loopback health and closure, popup construction, AI diagnostic, remote help, session listing/deletion and flatten/migrate/rollback on disposable storage. Tracked distribution lacks local avatar, animation, appearance and icons. Optional jacket image unavailable. |

### Weighted integration

[Public observations](step7s6g/qualification.jsonl) cover one sequential, unforced B run with the G.6 harness, ASGI lifespan and F return observers. Gemma seed 320, Qwen 84121, existing preflight, leases and admission. Five HTTP streams from start to done matched returned and persisted text. A sixth request checked the restored owner directly. Ordinary art, contextual follow-up and identity prompts and replies matched F. After shutdown all three sibling transcripts reopened with 4/2/2 entries and the approved record intact.

The user quote, job, turn, profile, incarnation and source matched. Reservation preceded the acknowledgment write, which preceded queue publication. Gemma closed before Qwen loaded. Qwen used 1,023 reasoning and 97 final tokens with limits of 1,024 reasoning tokens, 256 final tokens and 72 seconds for reasoning. Release and Gemma restoration preceded archive and ready. One pin, two revalidations and one consumption. The foreground follow-up returned “Moss”. Reopening preserved revision 2, version 3, one receipt, one continuation and zero pending. All nine generations stopped normally. No remaining holder or lease. Peak pressure code 1, swap delta 0 MiB, pageout delta 7.65625 MiB.

The B decision, acknowledgment, worker and follow-up prompts matched F exactly. Synthesis differed only by generated UUIDs. Qwen again selected Pine at $93 with $7 remaining and omitted Cedar's $72 total. Gemma again called the $7 **over** budget. J04 remains open.

For “Which tea do I prefer?” G denied knowing despite the approved jasmine quote in the actual input. F's earlier, differently timed fixture gave the preference in the wrong speaker's voice. To isolate integration, cloned only the synthetic store, removed the completed recall session in the copies and reconstructed the request up to decoding with each revision's host and real Gemma vocabulary. Both produced the exact 995-token G input (hash in row for input 8). No matched F weighted decode of that input, so answer equivalence there remains unproven. No extra weighted retry or benchmark. F's full seven matched E/F results and press finding stand as prior evidence.

## Independent verdicts

| Area | Verdict | Basis |
| --- | --- | --- |
| Configuration consolidation | PASS | One typed owner and migrated callers |
| Configuration precedence | PASS | 22 matched rows, explicit false, invalid and restart cases |
| Application construction | PASS | Lifespan, partial rollback and owner cleanup |
| Server consolidation | PASS | Single ASGI implementation, both launch modes |
| Adapter retirement | PASS WITH LIMITATIONS | Old module gone, 1,117-line session owner remains |
| Host authority | PASS | Scoped admission, replay and delivery validation |
| Native integration | PASS WITH LIMITATIONS | Sequential verified, concurrency and live denied restoration with later recovery unqualified |
| Task lifecycle | PASS | Durable order, cancellation and one consumption |
| Persistence | PASS | Byte matches and reopen |
| Memory reset | PASS | Drained synthetic success and fail-closed paths |
| Migration and recovery | PASS | Synthetic CLI and 85 interruption points |
| Runtime and secrets resolution | PASS | Collision and offline return cases, private locations preserved |
| UI preservation | PASS WITH LIMITATIONS | Layer round trips and hidden WebKit, visible interaction outstanding |
| Core package retirement | PASS | Absent on disk, archive and wheel |
| Companion package retirement | PASS | Same, no forwarding package |
| Actual weighted compatibility | PASS WITH LIMITATIONS | Matched B and three conversational cases, recall answer uncertain |
| Regression verification | PASS | Final suites and ordered comparisons green |
| Distribution verification | PASS WITH LIMITATIONS | Installed runtime passed, artwork gaps remain |
| Workspace preservation | PASS | Independent reversals and inventories |
| Readiness for H | PASS WITH LIMITATIONS | Stable checkpoint, residual size and qualification gaps explicit |

[7S5 remains ISSUES](STEP7S5_ISSUES.md). Preserve all 35 dispositions, including T05 execution, J04, missed delegation, ambiguous retries, arithmetic, incomplete analysis, historical attribution, false saves, unsupported offers, public process language, dry replies, legacy persistence and unrestricted daily reliability.

## Next authorized phase

1. H.1 combines character.py and interaction.py in dialogue.py and migrates decisions.py to routing.py with its readers.
2. H.2 targets remaining reasoning and memory duplication while preserving scheduling and persistence boundaries.
3. H.3 migrates the supported remote-worker CLI, retires background/ and obsolete entry points, reviews redundant top-level AI modules.
4. H.4 evaluates historical readers and development artifacts, completes distribution assets and enforces the physical layout.
5. H.5 runs comprehensive actual-model quality regression, including matched recall and synthesis controls.

Then 7S7 conversation and personality, 7S8 memory and heterogeneous inference, Phase 8 real-time interaction, 7C authorized tools, Phase 9 perception and autonomy. No H implementation in this checkpoint.
