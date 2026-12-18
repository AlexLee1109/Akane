# Akane 7S6H · Final architecture and integrated qualification

**H and 7S6 engineering verdicts — PASS WITH LIMITATIONS. Model quality — ISSUES.** One protected journey stopped safely under resource pressure. The requested retry completed, consumed one finding and reopened. Exact matched controls reproduce the prior recall and budget errors. File and dependency counts fell substantially. Code volume remains above A.

H.5 evidence is in `7b90e67`. This documentation checkpoint brings main to 19 ahead of origin/main. [Phase summary](STEP7S6_SUMMARY.md).

## Checkpoint and workspace

Main began at `9417c21aa02bf03e7edd1134fc883ddb9d1cb163`, 13 ahead of origin/main, app `145009abcaa62f8e9fed6bfffe994e3a71d97f1a`. H.1 `38bd432`, H.2 `406c819`, H.3 and final runtime `773f1b3`, H.4 `66f1362`. The qualified app tree is `59416aaae3698016f091f27eed3331a9f0b9e12b`. Later changes cover the staging utility, instructions and evidence. [Progress and entry fingerprints](STEP7S6H_PROGRESS.md). No push.

The staged popup and HTML edits still add 65 and 15 lines. Working changes remain +560/−220 in .gitignore, pyproject.toml, assets.py, popup.py, app.js, index.html, runtime-settings.js and styles.css. Reversing H's popup hunks in temporary copies reproduced both entry layers byte for byte. SHA-1 of Git binary diffs with eight-digit abbreviations follows. Shared popup context changed.

| Index | Working vs index | Combined |
| --- | --- | --- |
| eca34399d5a20a8500d268af1f9a97631b3fe231 | decd3d8f09c71eb08726b9ad2ce255747a4e8c03 | aae133dfbac73730c7098ac9a64b6f868b5d9f39 |

The [reader patch](step7s6h/workspace.patch) records 75 local consumer migrations without adding the underlying files. Reversing with --unidiff-zero on copies restored all 143 inventoried readers and allowed G's reverse check. The 6,329 untracked paths matched exactly. Avatar, icons, local JS and all 189 mouth-directory files passed checksum comparison.

## Final runtime inventory

Tracked paths grouped by directory. The [G handoff](STEP7S6G_APPLICATION_SIMPLIFICATION_HANDOFF.md) records the complete entry tree.

    ./  .gitignore README.md pyproject.toml
      app/  __init__.py __main__.py config.py server.py session.py
        ai/  __init__.py __main__.py contracts.py host.py terminal.py
          conversation/  __init__.py character.md context.py conversation.md dialogue.py routing.py
          reasoning/  __init__.py findings.py reasoning.py remote.py scheduler.py tasks.py
          memory/  __init__.py compaction.py context.py files.py findings.py maintenance.py memory.py migration.py retrieval.py storage.py
          inference/  __init__.py cancellation.py model.py resources.py templates.py
        ui/  assets.py popup.py
          static/  akane.icns app.js background-tasks.js index.html runtime-settings.js styles.css subtitles.js
      secrets/  local_secrets.py.example

Local overlay adds static/{appearance.js,mouth-animation.js,vtuber_model.png}, icons/{close,memory,minimize,send,settings,trash}.svg and .akane-mouth-v18/{000…185.png,mouth.png,config.js,installed.json}. Models and images remain local. Developer roots include .github, .agents, docs, scripts, tests and website.

Private storage still uses app/memory/ and the local .akane-storage marker. Credentials remain at app/secrets/local_secrets.py. No root data/ or runtime/ activation or preference relocation. No inspection of personal conversations, live purge or data move. Use the [offline procedure](../README.md#persistence) with backup, stopped clients and a single destination for any separately authorized future cutover. Keep `python -m app.ai.memory.migration` for flatten, migrate and rollback.

## Ownership and deletion

| Old responsibility | Final owner and reason |
| --- | --- |
| conversation/character.py and interaction.py | dialogue.py loads the unchanged resources, assembles instructions and manages the speech interaction. Removed duplicate decoding and capture setup, runtime alias and intermediate records. |
| conversation/decisions.py | routing.py owns decision parsing and schema selection. One shared final schema. context.py retains prompt fitting, evidence and ordering. |
| background/remote_worker.py and __init__.py | Both deleted. `python -m app.ai.reasoning.remote` launches the authenticated service with the same flags. Updated cold startup, diagnostics, tests and documentation. The local service launcher had no old worker command. No retired package in source, archive or installed targets. |
| Five copies of request matching and two job ID properties | contracts.matches_request binds request, conversation and turn. Scheduler still owns queue, admission, completion and cancellation. tasks owns lifecycle projections and limits without importing the executor. reasoning executes and archives. findings validates both native and recovered results without importing persistence. Combining validation with execution would create a cycle through memory.findings. remote owns transport trust and service lifetime. |
| Record-to-proposal conversion and revision wrapper | memory validates original sources directly. files checks revision presence and type alongside safe file operations. storage owns profile leases and transactions. memory.findings retains durable receipts, evidence and withdrawal. context selects and attributes the visible projection, retrieval ranks candidates. compaction builds and checks summaries, maintenance admits, cancels and commits work. migration handles offline destructive operations. |
| Server loopback check and popup failure and timing blocks | Shared loopback parser, HTTP error mapping and stream cleanup. config owns settings, server owns HTTP and ASGI, session owns active turns, replay, reset and shutdown. host retains authority and commit. assets remains headless. No new mutable owner. |
| Supported entry points | app dispatches server and popup. app.ai and akane-next retain diagnostics, sessions and explicit chat. terminal needs interrupt restoration and custom context handling. contracts remains the shared dependency for model-neutral data. Inference retains separate templates, model, resources and cancellation. No new entry aliases. |

## Physical results

[A methodology](step7s6a/baseline.md) on tracked exports. Count source split lines including blanks, nonblank after stripping, module-level classes and functions, direct methods including properties, visible callables and distinct internal Python import pairs. Exclude local UI edits and generated files.

| Measure | A · 863dfbcb | G · 9417c21 | H · 773f1b3 |
| --- | ---: | ---: | ---: |
| App paths | 69 | 49 | 46 |
| Source files | 67 | 48 | 45 |
| Python files | 59 | 40 | 37 |
| Python lines | 14,963 | 15,521 | 15,461 |
| Total lines | 18,977 | 19,704 | 19,644 |
| Nonblank lines | 17,059 | 17,707 | 17,655 |
| Classes | 143 | 143 | 143 |
| Functions | 204 | 243 | 242 |
| Methods | 448 | 459 | 455 |
| Combined | 652 | 702 | 697 |
| Public callables | 352 | 375 | 371 |
| Internal edges | 238 | 157 | 153 |
| JS files / lines | 4 / 2,960 | 4 / 2,976 | 4 / 2,976 |
| CSS files / lines | 1 / 900 | 1 / 1,010 | 1 / 1,010 |
| Configuration / application construction / actual server | 1 / 1 / 1 | 1 / 1 / 1 | 1 / 1 / 1 |
| Scheduler implementation / lifecycle view owners | 1 / 2 | 1 / 1 | 1 / 1 |
| Profile transaction owner | 1 | 1 | 1 |
| Guarded role construction paths / Metal constructor | 4 / 1 | 1 / 1 | 1 / 1 |
| Independent native owner roles | 2 | 2 | 2 |

As in F, guarded roles cover eager and lazy worker, foreground and remote construction. The diagnostic terminal separately opens one custom model. Two owner roles do not imply concurrent residency. The G and H working popup has six top-level JS files with 3,324 lines and one CSS file with 1,396 lines.

H removed a net 60 Python lines and five callables, with +153/−213 across app counting renames. A to H eliminated 22 Python paths and 85 edges while adding 498 Python lines and 45 callables. E alone added 397 net Python lines after introducing offline migration, activation fencing and recovery. Further costs include explicit reset and lease handling, guarded restoration, configuration collisions and private path selection. Desktop static files grew by 169 net lines. The target of roughly 30–35 Python files remains unmet. Combining offline and online operations or replacing dedicated CLI and scheduler boundaries with larger modules would primarily change counts. No inference memory savings established.

## Verification

| Run | Result |
| --- | --- |
| Tracked, no weights linked | 324 passed, eight vocabulary skips and 215 subtests |
| Linked clean archive | 332 passed and 215 subtests |
| Established overlay | 1,070 passed and 464 subtests. All 738 historical IDs preserved. [Ledger and mapping](step7s6h/retirement.md) |
| Frontend | 17 Node tests passed on each of tracked and local UI. All six local scripts passed syntax checks. |
| Configuration and persistence | 22/22 settings rows and 20/20 durable byte rows exact. Synthetic hard exits recovered at 43 forward and 42 reverse activation points. |
| GGUF vocabularies | C prompt and F native freezes byte-identical with current imports. Both families, role boundaries, templates, schema, IDs, historical formatting, fitting, output reserves and adjacent rendering. Character 294, conversation 205, joined 499 and routing 136. [C's 19 intentional count changes](step7s6c/paired.txt) remain. |
| Reference records | B 46, D 38 and F 50 ordered records matched after excluding only top-level millisecond timing fields. G.3 passed 9/9 with fixed-ID fits 1,530/1,535 and bounds 6/5. |

Regression coverage includes precedence, explicit false, startup rollback, authentication, session and current-turn authority, manual and automatic jobs, cancellation, timeout, invalid results, deferred restore, scheduling, publication order, exactly-once consumption and shutdown. Persistence checks include source attribution, approval, withdrawal, forgetting, reset and compaction with bounded selection, recent-turn protection, stale-result rejection, cancellation, commit and reopen. No H change to maintenance execution. No weighted compaction run.

### Distribution and popup

Installed offline wheels into isolated targets. Every app file matched the archive or private source. Checked CLI dispatch, model-free diagnostics, server health and shutdown with a controlled model, popup construction, replacement worker help, disposable sessions and all three migration commands from an unrelated directory. No runtime test, script, documentation or skill dependency. Retired continuity, core, companion and background packages and old conversation modules absent.

The public build has 46 app files and lacks required local artwork. [Private staging](../README.md#private-desktop-installation) produced 243 app files with 203 resolved popup resources matching local bytes. Installation metadata stayed outside the wheel. A missing resource can resolve to a nonexistent website fallback path. No artwork committed or regenerated.

The installed private macOS popup used normal window creation and a disposable model and profile. Cocoa reported an ordered window but its visible occlusion flag was false. WebKit reported hidden, plus a transparency deprecation warning. A 745-pixel-wide decoded avatar had 317.25 CSS pixels of layout width. The native bridge opened settings, toggled the composer and sent synthetic input. The subtitle advanced from “Synthetic stream” to “Synthetic stream confirmed.” Task state injection rendered “L2 working”. Minimize fired, restore was requested but visible restoration was unconfirmed. Close completed and restart read both messages. The missing optional jacket disabled the preference control. Physical keyboard and pointer use, visible animation, visual parity and appearance persistence remain unqualified.

## Weighted results

Used the same linked model files and llama-cpp-python 0.3.38 with Metal. The application retained independent owners and lazy, asynchronous delegation. Qualification explicitly selected protected sequential execution. Gemma 4 E4B QAT UD-Q4_K_XL used context 4,096, seed 320, thinking off, temperature 0.8, top-k 40, top-p 0.95, min-p 0.05 and repetition penalty 1.05. Ordinary, acknowledgment and synthesis reservations were 256, 64 and 384. Qwen3.5-9B Q4_K_M used 2,048, seed 84121, thinking on, temperature 1, top-k 20, top-p 0.95, min-p 0, repetition 1 and presence penalty 1.5. Private allowance 1,024 tokens and 72 seconds, final 256 tokens, total execution 120 seconds. No prompt, sampling, budget or weight edits.

### Matched controls

[Recorded inputs by digest and public outputs](step7s6h/controls.jsonl) cover 11 Gemma application replies and three synthesis controls per G and H, plus the single F recall. All recorded G/H fields matched including prompt hashes, token IDs where recorded, answers, stops and reservations. Eleven ordinary turns completed on the reply path, deltas matched the returned and stored answers, and all 14 generations stopped normally. No raw technical carrier, false save or claimed completed action in these cases. The email invitation still implies an unsupported capability.

**Recall investigation closed, recall quality unresolved.** Cloned only G's synthetic store in each isolated export. Reconstructed the request before its answer using the original turn ID and session, historical dialogue, approved user quote “My preferred tea is jasmine tea.” and source timestamp 2026-12-17T04:53:06.153372+00:00. All three hosts produced the same 995-token input and reserved 256. SHA-256 of the UTF-8 prompt was `bbdd9bd588ba2b661788e7bb60ecac5f531764268c85812e3ec945f2ba9f611b`. SHA-256 of the stringified token tuple was `64433904779055c5325fe85dab50ebd54fe5aea8da22319864e25d6399b1f68e`.

F, G and H all answered “My apologies, but I don't have the information about your tea preferences right now.” Approved evidence, user attribution in the prompt, historical context and reopened persistence passed. Correct recall failed. The denial gave no usable speaker attribution. The earlier differently timed F response and the first fresh H journey gave jasmine in the assistant's voice. The second fresh H journey denied knowledge. Neither fresh H prompt was byte-identical to G. The matched comparison rules out a reproducible F-to-H integration change for this input. The model fails with evidence present. Timing, context history and decoding state were not individually isolated across unmatched runs. Keep speaker attribution and contextual recall open for 7S7F.

**Worker control.** The [separate press trial](step7s6h/press.json) used an authorized user task, verified committed origin and supporting evidence, then guarded Qwen alone. Its 243-token prompt hash, application boundary, 1,023 private and 41 final tokens, normal stop and finding matched F. The validated finding gave Pine $69 and Lake $75, correctly identified the $72 limit, $3 spare and $6 saved. Correct, complete and numerically accurate. No private reasoning in the finding. Released cleanly.

**Synthesis.** A controlled validated press receipt preserved all four figures in Gemma's reply. In the conflict control Gemma accepted the updated $65 limit and $7 fee, rejected $67 Ash and eight-seat Elm, and omitted the detailed Elm cost and margins. The 1,316-token fixed Pine synthesis reproduced the exact sign error. The worker's $93 and $7 survived, but “$7 over the budget” reverses the conclusion. J04 remains open. These controls used frozen inputs independent of the live delivery below.

### Protected application journeys

Used the G observer with the G.6 B case, unforced routing and ASGI lifespan in fresh synthetic roots. Both runs matched F and G on decision, acknowledgment and worker input. The job, request, turn, user source, quoted task, profile, session and incarnation matched. Reservation preceded durable acknowledgment and queue publication. Gemma closed before Qwen loaded. Each run had five HTTP streams from start through done, plus a direct post-worker turn. Stored, returned and streamed replies agreed. Both reopened three sibling transcripts with 4/2/2 entries and the approved tea record intact.

1. [First run](step7s6h/journey.jsonl) reached 799 private tokens before the native resource guard cancelled inference. Pressure reached code 2. No final finding, archive, pin, consumption, receipt or continuation. Qwen released, Gemma restored, the follow-up completed and reopening showed revision 2, version 2 and no pending work.
2. [User-requested retry](step7s6h/retry.jsonl) used the same guards, seeds and task in a new store. All nine generations stopped normally. Qwen used 1,023 private and 97 final tokens on the 272-token input. The strict finding selected Pine correctly, gave $93 total, $7 surplus and $103 Oak, but omitted Cedar's $72 total. Qwen unloaded and Gemma restored before archive and ready publication. One pin, two validations and one consumption. Synthesis input matched F and G after UUID normalization. The finding and public answer matched both exactly, including J04. Ordinary follow-up answered “Moss”. Reopening preserved revision 2, version 3, one receipt, one continuation and no pending work.

| Observation | First | Retry | Press only |
| --- | ---: | ---: | ---: |
| Highest sampled process RSS, KiB | 5,548,736 | 4,787,840 | Unmeasured |
| Minimum sampled VM pool, bytes | 4,418,699,264 | 5,995,151,360 | 6,075,482,112 |
| Peak pressure code | 2 | 1 | 1 |
| Maximum swap growth, MiB | 0 | 0 | 0 |
| Pageout growth, MiB | 10.90625 | 1.75 | 2.546875 |

The whole-journey pageout figure includes restoration. No attribution to a single threshold from that aggregate. Both application runs ended without holders or leases. No direct Metal allocation measurement. No concurrent qualification, forced pressure experiment or live denied restoration followed by later recovery.

## Independent verdicts

| Area | Verdict | Evidence or limit |
| --- | --- | --- |
| Conversation consolidation | PASS | Dialogue, routing and context, frozen instructions |
| Reasoning consolidation | PASS | Shared binding and one lifecycle projection |
| Memory consolidation | PASS | Direct source validation, byte and recovery controls |
| Background retirement | PASS | Package and stale bytecode absent |
| Remote worker compatibility | PASS WITH LIMITATIONS | CLI and authenticated loopback verified with a controlled model. No separate physical host deployment |
| Application ownership | PASS | Session and HTTP responsibilities preserved |
| Development cleanup | PASS WITH LIMITATIONS | Removed duplicated listener and obsolete entry, retained distinct and untracked evidence |
| Historical coverage preservation | PASS | Exact set equality and unchanged assertions |
| Distribution | PASS WITH LIMITATIONS | Private staging verified, public wheel needs user assets |
| UI preservation | PASS WITH LIMITATIONS | Independent reversals and installed bridge checks |
| Visible macOS qualification | BLOCKED | Cocoa occluded and WebKit hidden. No visible parity or jacket persistence verdict |
| Native compatibility | PASS WITH LIMITATIONS | Protected sequential path only |
| Actual weighted Gemma | PASS WITH LIMITATIONS | Exact G comparison, behavioral faults remain |
| Actual weighted Qwen | PASS WITH LIMITATIONS | Matched press and B, one resource stop |
| Matched recall | ISSUES | Comparison complete, same incorrect answer across F/G/H |
| Analytical correctness | ISSUES | Press correct, B incomplete |
| Synthesis fidelity | ISSUES | Press correct, J04 sign error and conflict omissions |
| Integrated execution | PASS WITH LIMITATIONS | Safe cancellation, successful requested retry |
| Persistence | PASS | Frozen bytes and synthetic reopen and recovery |
| Resource safety | PASS | Guard enforced, releases confirmed, no override |
| Regression verification | PASS | Python, JS, vocabulary and reference suites |
| Workspace preservation | PASS | Original index, worktree and local inventories verified |
| Final architecture | PASS WITH LIMITATIONS | Smaller physical layout, retained size and callable count |
| Readiness for 7S7 | PASS WITH LIMITATIONS | Baseline available, quality and daily reliability unresolved |

## Exact 7S7A starting point

Start from this documentation checkpoint with app tree `59416aaae3698016f091f27eed3331a9f0b9e12b`. Preserve the local layers and use disposable synthetic sessions. Compare identity and consistency first with the same model, seed, settings and public-turn sequence in [controls](step7s6h/controls.jsonl). Evaluate directness, distinct voice, speaker ownership and consistency across follow-ups. Keep held-out 7S5 evaluation material separate. These are development observations, never prompt examples or expected strings.

| Source | Development baseline |
| --- | --- |
| User's pre-H observations | “Hello” → “Hello.” “What are you doing?” → “I'm just hanging out, enjoying the conversation.” “Do you like who you are?” → “Yeah, I'm pretty happy with who I am. It's... well, it's me.” “Who are you?” → “I'm Akane. I'm a virtual AI companion.” |
| H identity and initiative | Asked about activity, Akane described “processing bits of information”. Identity opened with “I'm Akane. I'm a virtual AI companion.” The navy correction prompted an unrelated question about drawing subjects. The original terse greeting offered little initiative. |
| H context and attribution | The controlled watercolor follow-up said “I just finished my first tiny watercolor today.” The user had painted it. The integrated sibling case attributed it correctly. Tea controls denied available memory or changed speakers. |
| H capability and synthesis | Asked for the friend's email address and message without a sending capability. Pine surplus turned into an overrun. |
| Prior evidence | The [7S5G6 scarf restart](step7s5g6/restart.jsonl) publicly narrated “Deep reasoning (D)”. [B01](STEP7S5_ISSUES.md) records an unsupported ink save. Preserve these risks even when absent in H's short controls. |

[7S5 remains ISSUES](STEP7S5_ISSUES.md). Preserve all 35 dispositions, including T05 execution, J04, missed delegation, ambiguous retries, arithmetic, incomplete analysis, historical attribution, false saves, unsupported offers, public process language, dry conversation and legacy persistence. Unrestricted daily use remains unqualified.

After 7S7A come rhythm and questioning, spontaneity and humor, opinions and disagreement, emotional awareness, memory callbacks, analytical communication, sampling, then extended evaluation. 7S8 covers memory and heterogeneous inference including concurrency. Phase 8 real-time interaction precedes 7C authorized tools, followed by Phase 9 perception and autonomy. **7S6 ends here. No 7S7 work started.**
