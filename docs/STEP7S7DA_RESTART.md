# 7S7D-A · PASS WITH LIMITATIONS

[Full request](step7s7da/REQUEST.md) · [progress](step7s7da/PROGRESS.md) · [handoff](STEP7S7DA_ADAPTIVE_CONTEXT_HANDOFF.md) · [commands and evidence](step7s7da/VERIFICATION.md)

Improve L1 attribution, corrections, continuity and fit through verified production changes. No training, extra model pass, semantic rules, changes to sampling, settings, memory authority, routing or speech. No subagents, push or next phase. Follow-up emphasized independent qualification of efficiency, genuine role-preserving context selection, explicit supersession, and multiple scenarios beyond pottery. Efficiency does not count as adaptive intelligence.

Start 40d38cfc4b3c5f97e1f12a97be347883443d67d5 at app 6acdaae683ef6655d979ac4e81c9b47f15029629. Current production c008798e7ccabac1622cfe5324c570bb7a4631b9 at app b375ca8323fef2640e1fea4c21d12eaa8de163da. Verified revision 36608bd. The closing evidence commit is the latest commit touching this document. Resolve it with git log -1 --format=%H -- docs/STEP7S7DA_RESTART.md. Prior change set remains unrelated, including website removals, .gitignore, pyproject.toml, scripts/build_local_popup.py, CA evidence removals, local tests, tools and .akane-tts.json. Preserve all.

* 299e18c app/ai/conversation/context_selection.py and app/ai/conversation/context.py reuse committed unquoted costs. 28 → 16 preparations on seven native turns with identical frames.
* c008798 app/ai/conversation/context.py ranks an actual earlier assistant contribution when the existing user search misses during overflow. Whole native role pairs preserved. Held 3 → 7 correct of eight. 36608bd adds end-to-end regression coverage.
* No active experiment. Owner and time lost ownership and recency. Linked lost the subject of short corrections. Bound exposed matching terms and confused unrelated details. Rejected patches in step7s7da only. No production memory change.
* All planned release gates complete. Tracked 407, patched maintained 1,153, both CLI, both Node 20, deferred vocabulary and digest 9, focused 52 and speech 4. Raw stale local expectation preserved. Matched ordinary threads 33 turns identical. Outstanding limitations are approved-quote ownership, mixed-turn supersession, ungrounded role assignments, joke resolution and unsupported public claims. No additional phase authorized.

Next action for a verification resume only, from the project root

```sh
git rev-parse HEAD HEAD:app
git diff --exit-code c008798 -- app
.venv/bin/python -B docs/step7s7da/score.py | cmp - docs/step7s7da/results.json
.venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_adaptive_context.py
```

Full isolated native, regression and continuation commands are in VERIFICATION.md. No remaining required run. To roll back both changes and their new tests while retaining the research packet, in a separate clean checkout at the closing revision run

```sh
git diff 40d38cf 36608bd -- app tests/test_adaptive_context.py | git apply --reverse --index
git diff --cached --stat
git commit -m 'Roll back 7S7D-A context changes and their tests'
git rev-parse HEAD:app
```

Expect the starting app tree. For selector-only rollback use the same sequence with 299e18c as the lower bound. These instructions supersede intermediate ledger rollback notes.
