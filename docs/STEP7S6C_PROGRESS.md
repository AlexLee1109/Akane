# 7S6C progress · 15 December 2026

## Entry

Main +18, empty index at 5de59b0e9111ba8e291c8722bce46e5b9f250e1f, direct child of 0cfe3ce606020271095f880c4ab1a534fac2bc32. App tree 7620ca3ffc19bd7688a81e38ac9abe74e8233e0f. Read the A and B handoffs, B progress, A plan, owners, candidates, boundaries, execution, native, verification, application and STEP7S5_ISSUES from disk and verified against HEAD. B decisions unchanged.

Git status, rev-parse, diff --cached, diff --numstat, diff --binary and ls-files --others --exclude-standard matched B. Saved the diff (SHA-1 955e5fe418643d1a86d0cc6651da90c2a1f74416) and 6,330 untracked paths outside the repo. Nine user edits (+501/−139) in conversation/native.py, companion/{next_adapter,server}.py, ui/{assets,popup}.py and ui/static/{app.js,index.html,runtime-settings.js,styles.css}. Recorded checksums of memory_reset.py and five ignored appearance assets. No private stores or secrets in tests. Separate reset, forgetting, UI and distribution issues remain unqualified.

Use a tracked export, workspace interpreter and B overlay procedure. First freeze resources and L1 inputs before C1.

## C1 freeze at 5de59b0e

Before production edits ran `python - < docs/step7s6c/freeze.py` twice in the linked archive. [Frozen results](step7s6c/baseline.txt) identical. First four rows give byte count, LF count, trailing whitespace, SHA-256, Gemma token count and token digest. Remaining cases give reserve, input count and SHA-256 of assembled messages, rendered bytes, token IDs and stops. The last two rows preserve the defective frame, token sequence, stops and template flags. Synthetic temporary stores use resolved roots.

Original app/ai/{character,conversation}.md at B are the exact byte archive. UTF-8, LF, no trailing spaces, one terminal LF each. importlib.resources on app.ai, setuptools package-data on app.ai. Character first, rstrip, two LF, conversation lstrip. Joined SHA-256 equals InteractionModel.prompt_revision. Consumers include full L1, isolated character acknowledgment, diagnostics, CLI, application and evaluation fixtures. No independent public path guarantee found. Frozen instructions 499 tokens, routing 136. Three decision aliases verified identical by object identity. Next migrate packaged resources and file readers, then verify wheel, archive and focus.

## C1 resource move

Moved both files intact under app/ai/conversation, anchored character.py to its own package, updated pyproject package data, interaction diagnostics and evaluate_step7s5a1. Migrated local historical path readers and resource assertions in place, kept recorded digests strict. Workspace-only files remain untracked. Before retiring old paths compared the migrated export and installed wheel with B from an unrelated directory. Checked actual module paths, raw bytes and prompt_revision. Built offline using a disposable builder with setuptools 84.2.1, wheel 0.48.0, packaging 26.4 and `pip wheel --no-index --no-build-isolation --no-deps .`, installed via `pip install --no-index --no-deps --target`. CLI diagnostic, --help and companion construction (26 routes) passed. Frozen output matched. Linked overlay `python -m pytest -q -rs tests/test_character.py tests/test_prompt_diagnostics.py tests/test_gemma_native.py tests/test_decision_calibration.py tests/test_startup.py` passed 51 +22 subtests. Next check committed archive and consolidate C2.

## C2 assembly from 1515493

Verified committed C1 Git archive and its installed wheel again. In interaction.py one source read per resource now supplies identity and character-only acknowledgment. Diagnostics still independently check live package hashes. ChatMessage is a frozen value with no hooks, validation, state, logging or authority. Construct the cached mode pair only where it is consumed. Combined equivalent final finding guidance branches. The constructor probe fell from four to two direct ChatMessage calls for spoken (plus quote), two for intent-only with cache reuse. Both kept 64 tokens. Full freeze matched. Overlay pytest -q -rs tests/test_character.py tests/test_prompt_diagnostics.py tests/test_gemma_native.py tests/test_async_delegation.py tests/test_automatic_finding_delivery.py tests/test_conversation_style_evaluation.py passed 92 +25. Next consolidate schema and guidance selection.
