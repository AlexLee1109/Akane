# Akane 7S6G · Progress · 16 December 2026

## Entry and G1

From main 6f4572d647b01e25f7dc7b306285c3ae8bd3967e, five ahead. F tree 9cc9c0ba7a90e0bd375cee948938a247ccfa31b5, no G checkpoint. Read the 14 requested project sources and used the existing G1 → G2 → G3 plan. A method reconfirmed 54 paths, 52 sources, 44 Python, 15,584 Python lines, 19,817 total, 17,815 nonblank, 143 classes, 238 functions, 466 methods, 375 public callables, 161 edges.

Index popup.py and index.html +80. Eight unstaged files +560/−220 including .gitignore, pyproject, UI assets, popup, index, app.js, runtime-settings.js and styles.css. Git binary --abbrev=8 SHA-1 index 95d300a6fbc20f77a7fb4bb382e153d1a1763f83, unstaged 26633fb93a34798e55b9676ee02952a0cf6dc41f, combined de8ad8b5f3246be3518ac7be0bde3658da018be1. 6,329 untracked including 142 local Python readers, service launcher, appearance.js, mouth-animation.js and six icons. Ignored local avatar and 189 mouth frames fingerprinted. Entry snapshots, isolated exports and logs in /private/tmp/akane6g.QY9f1DSj. Actual app/memory and .akane-storage private, no root data or preferences directory. Existing local settings stay private. No data cutover. Popup, independent, automatic, async, lazy, concurrency enabled, qualified thinking, 120 seconds, 4096/2048, no remote.

G1 moved core/config.py to app/config.py. One precedence lookup and preference transaction including override locking, pending versus active views and restart detection. Moved example, added mutually exclusive private locations, kept existing paths and untouched secrets. Migrated startup, popup, diagnostics, launcher, tests and package discovery. Removed headers keyword. See git show --stat and cumulative step7s6g/workspace.patch for exact consumers.

python - < docs/step7s6g/settings.py on isolated F and candidate exports matched all 22 normalized rows. python -m pytest -q -rs tests/test_{config,startup,independent_runtime,lazy_duplex,remote_l2,step7s5c,step7s6e}.py passed 132 and 44 subtests. Added test_step7s6g.py and test_model_configuration_evaluation.py, 158 and 44 passed. G2 next, consolidate server, session, maintenance and startup, then G3 UI and integrated qualification. No model behavior change.

## G2 storage boundaries from d792619

Replaced companion/{migrate_storage,relocate} with ai/memory/migration.py, one offline CLI with flatten, migrate and rollback. Migrated README and tests. Retired companion/memory_reset.py into files.py and storage.py. Reuse strict descriptor validation and sync, keep the server lease throughout, and perform session lookup or creation under one profile lock. The running application drains the native and delivery owners. No real profile opened. A first failure test used a disallowed sentinel that triggered the prior mixed-store fence. It now verifies preservation of the existing synthetic profile bytes after a simulated native reset failure.

python -m pytest -q -rs tests/test_{step7s6g,step7s6e,step7s6f,json_storage,memory,automatic_finding_delivery,async_delegation,startup}.py passed 180 plus 83 subtests. Includes busy refusal, authorized full purge with retained weights and fail-closed cleanup. python -m app.ai.memory.migration --help passed. Next finish G2, route/session integration and consumer retirement, then repeat the E interruption sweep on the final archive.

## G2 integration from c95820f

Replaced the ASGI forwarder and companion/server with app/server.py. Both chat routes share commands, validation and execution. Application construction is lazy at lifespan entry and partial startup unwinds the host too. Split next_adapter among session.py (one lifetime, turn lock, session replay, handoff and shutdown), host.py (manual source, session and replay authority), scheduler.py and tasks.py (status views), memory.py (editor views) and the server. Migrated __main__, popup, discovery, README, tests, diagnostic imports and launcher. Moved residual bytecode caches into the disposable audit directory. No core or companion directory remains.

python -m pytest -q -rs tests/test_{step7s6g,startup,independent_runtime,automatic_finding_delivery,late_delivery,lazy_duplex,async_delegation,remote_l2,step7s6e,step7s6d,model_configuration_evaluation}.py passed 218 plus 36 subtests, then 220 plus 36 with lifespan authentication and post-host rollback cases. Next G3, consolidate popup transport, static lookup and task presentation. Weighted, archive and full checks pending.

## G3 from 95326de

app/ui/popup.py now exposes explicit native commands and shares authorization and nonredirecting loopback JSON including the reset timeout. __main__ calls PopupApp directly. assets.py owns the popup manifest and website fallback for server.py. app.js and background-tasks.js share live-state classification and consolidate composer listeners. Kept both versions of user edits separate including the staged cursor work and its unstaged removal. No artwork staged.

An isolated stream test using a partially constructed popup caught an early bridge dependency. Made request headers independent of window creation. python -m pytest -q -rs tests/test_{step7s6g,async_delegation,automatic_finding_delivery,late_delivery}.py passed 89 plus 3 subtests. Repeated step7s6g and async with actual local UI and temporary HTTP asset byte comparisons for 12 resources, 51 plus 3 passed. node --test tests/*.cjs passed 17 in both trees. node --check passed for local scripts. No live AppKit claim. Next inspect remaining redundant integration methods against A counts and qualify the integrated archive.

## Integration cleanup from 17b0643

A recount found redundant scheduler and model accessors and separate restoration and health projections. Removed private proxies after migrating actual tests and diagnostics. Combined retry and post-worker restore entry with unchanged phase checks. Bound foreground protection to the current scheduler on each host construction. State reads now capture capabilities and readiness with the session under lock, server.py selects only public fields. No native policy edits.

Repeated the G2 integration command, 222 passed plus 36 subtests. After explicit HTTP field selection, tests/test_{step7s6g,async_delegation}.py passed 50 plus 3 subtests. Next perform final archive, vocabulary, overlay, references, persistence, wheel and bounded application qualification. No H work.

## Integrated qualification of 69bf6ee

Clean git archive HEAD, python -m pytest -q -rs tests passed 318 with eight vocabulary skips, then 326 with linked GGUFs, each plus 215 subtests. The established F workspace overlay first passed 1,062 and failed two old synthetic model fixtures. Migrated both SimpleNamespace constructors to _l1.model, retaining all assertions. Seven targeted tests passed, fresh overlay passed all 1,064 plus 464 subtests. Sorted ID subtraction equals F's 738 historical IDs exactly. Cumulative reversible local patch covers 50 readers. Reverse applied in isolation restored all 143 compared paths and F's reverse check passed. Reverse integration delta on separate index and worktree copies matched all eight original paths.

node --test tests/*.cjs passed 17. settings.py 22 and E freeze.py 20 identical. E crash.py with only current import names recovered all 43 forward and 42 reverse interruptions. evaluate_step7s5{b,d,f} all 134 ordered rows matched F excluding top-level millisecond timings. test_step7s5g3 passed nine, fixed UUID output identical. C and F freeze.py with migrated imports and no headers keyword matched F byte-for-byte using real vocabularies.

pip wheel --no-index --no-build-isolation --no-deps then pip install --no-index --no-deps --target in isolation succeeded. Exercised installed AI, remote help, sessions/delete-session and all three migration commands. Synthetic fixture setup first hit the reserved former-root fence. Prepared a custom disposable profile then placed it in the former layout offline. Server and popup dispatch passed from unrelated cwd after extending mock model coverage to the popup constructor, which starts its own local server when needed. No live window or real user state. Next finish the single protected weighted journey and record the verdict.

## Qualification closure from e19e176

Ran one uncontrolled B via the current native_step7s5g6 harness with listener lifespan startup, F return observers, five HTTP streams and disposable sibling sessions. Protected preflight, seeds, deadlines, sequential guard and release checks retained. See step7s6g/qualification.jsonl for the synthetic public evidence. One successful consumption, matching reopened stores, no holders. The known J04 error repeated. The tea answer denied recall despite the correct approved quote. Reconstructed the 995-token prompt in F and G on separate synthetic copies using only vocabulary and captured input before decoding. Both matched the actual G input byte-for-byte. No additional weighted attempt.

Compared all 49 tracked app files with the wheel, installed target and archive, byte-identical. A separate hidden native macOS WebKit smoke with the current local UI, temporary server and fixture model loaded file://, decoded the avatar, found labelled settings/close controls, checked command exposure, read synthetic state through the real bridge and shut down successfully. WebKit warned about deprecated transparent background handling. Visible window interaction, native keyboard and assistive technologies remain unqualified. Next record the independent verdicts and final preservation check, then stop.

## G checkpoint

[Final handoff](STEP7S6G_APPLICATION_SIMPLIFICATION_HANDOFF.md) records the qualified app tree, all 20 verdicts, actual trees, complexity, UI and model limitations and H.1–H.5. Engineering PASS WITH LIMITATIONS. Model quality ISSUES. The handoff commit changes only these two documents. Stop at G. No H work or push.
