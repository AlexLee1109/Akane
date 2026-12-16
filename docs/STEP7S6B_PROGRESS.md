# 7S6B progress · 15 December 2026

## Starting point

The completed A checkpoint is main at `e22d5b437476e44cf39dea21feff389ea78a5378` (+15 against origin/main). Its app tree matches `472b355ac65a5cf36b145627e66376d1c0dbbe70`. Index empty. The three target files match HEAD. Read and compared the A handoff and progress, candidates, owners, plan, verification, application, boundaries and STEP7S5_ISSUES against this checkpoint. The [register](step7s6a/candidates.md) limits B to two incidental imports and one public property subject to compatibility review.

- Nine existing modifications (+501/−139). Under app these are ai/conversation/native.py, companion/{next_adapter,server}.py, ui/{assets,popup}.py and ui/static/{app.js,index.html,runtime-settings.js,styles.css}. The forgetting and context-reset work remains separate and unqualified.
- Saved the initial binary diff and NUL-separated untracked list outside the repository. Diff SHA-1 `955e5fe418643d1a86d0cc6651da90c2a1f74416`. 6,330 untracked paths including app/companion/memory_reset.py, eight images, historical scripts and tests. Recorded checksums of that helper and five ignored static assets (appearance.js and aether-frost base, config, layout and readability CSS). Ignored memory and secrets excluded. Distribution gaps including vtuber_jacket.png stay with H.
- Used `git status -sb -uno`, `git rev-parse HEAD HEAD:app`, `git diff --cached --stat`, `git diff --numstat`, `git diff --binary | shasum`, `git ls-files --others --exclude-standard -z`, `git status --short --ignored app`. No user state used as fixtures.
- R denotes the workspace, T a new temporary directory, py the absolute path to R/.venv/bin/python. Parent export via `git archive HEAD | tar -xf - -C "$T/parent"`. Built the [A overlay](step7s6a/commands.md) from the tracked app, tests, scripts and pyproject, local test and script sources and fixtures, the same three documentation inputs and linked models. Clean runs use separate archives. HTTP tests need ephemeral loopback access. Each production checkpoint is independently reversible.

## B1

At e22d5b43 the binding appeared only at line 17. Parsed 256 Python sources across tracked files and local application, tests, scripts and documentation helpers. Checked import and star consumers, names, attributes, annotation references, string keys, module aliases and reflective lookups. Reviewed remote worker, terminal and adapter imports, indirect entry points, historical worker aliases and the startup and executor patch strings. No user of the binding or supported re-export found. Contracts already imports and exports the same frozen class before this line. Provenance only defines that class and imports its types.

Deleted only `from ..provenance import SourceAttribution`. Compared file bytes against the parent with just that line removed. Imported native without models and checked the contracts/provenance identity and absence of the incidental native attribute. Prepared B1 from a parent archive and copied just this file into B1 and the overlay.

Parent ran `"$py" -m pytest -q -rs tests` first without models (247 pass, 7 vocabulary skips, 215 subtests), then with the models link (254 pass, 215 subtests). The parent overlay focus initially had five sandbox bind denials and 64 passes. Rerunning with loopback permission passed 69 with 26 subtests. No assertion or test changes.

```sh
"$py" -m pytest -q -rs tests/test_step7s5c.py tests/test_native_background.py tests/test_async_delegation.py
```

B1 matched all three parent runs, including subtest and skip counts. Checkpoint `b63c83e3f2ed8be3447ed261b6cf7737de93ec43` contains one deletion in app/ai/background/native.py. Index empty and existing diff unchanged. B1 complete.

## B2

At b63c83e rechecked the three candidates, clean index, original diff and helper and appearance checksums. Repeated the Python scan with the same results. Only line 15 of app/ai/continuity/task_findings.py binds UUID. No read, deferred annotation, reflective key, import consumer, export promise or compatibility requirement found. Context, JSON storage, detached execution, host and adapter import specific finding operations. The module documents private storage. Standard library uuid stays loaded for uuid4 at line 146. The identifier and stored UUID validators belong to json_store. A synthetic two-archive test called _preserve_archive twice at the same filename and checked distinct version-4 suffixes, exact payloads and removal of the original name on the parent. No real archive accessed.

Focused comparison on the linked overlay uses

```sh
"$py" -m pytest -q -rs tests/test_step7s5d.py tests/test_step7s5f.py tests/test_step7s5g3.py tests/test_late_delivery.py tests/test_automatic_finding_delivery.py tests/test_json_storage.py tests/test_continuity.py tests/test_memory.py tests/test_contracts.py tests/test_result_handoff.py
```

Changed only `from uuid import UUID, uuid4` to `from uuid import uuid4`. Checked exact bytes against the B1 export. Both runs passed 217 tests and 94 subtests, including malformed receipts, changed incarnation, source deletion, withdrawal, restart and delivery. Repeated the orphan check successfully with the binding absent and uuid4 identical to the standard library function. Checkpoint `0cfe3ce606020271095f880c4ab1a534fac2bc32` changes just this line. Original diff preserved. B2 complete.

## B3 retained at 0cfe3ce6

No current reader in production, workspace tests, historical scripts, development helper code, UI, compatibility imports, CLI, ASGI or service launchers. Checked dotted and string access, reflection, public exports, packaging, serialized fields and documentation. `git log -G'evidence_sources' -p -- '*.py'` showed two real former readers introduced at d1495513. 5434b269 removed the native and detached reads while preserving the property. Older core memory matches concerned a local variable.

Both parent and final exports passed a synthetic check using the contracts star import, getattr, dataclasses.fields and asdict. The class is explicitly exported from a packaged module. The property exposed the primary source and detached supplemental source while the required prefix returned generated origin and primary source. No field or asdict key named evidence_sources. No documented external migration or support exclusion established. Keep lines 300–303 unchanged. Native continues to append fitted sources, detached validation checks their order, and L3 binds the used subset to the receipt. No B3 production checkpoint needed.

## Final verification

Exported 0cfe3ce6 into T/final. Verified overlay/app against final/app excluding interpreter caches. Used the A verification commands below.

Both exports also passed a direct validated_finding probe. An active request accepted an ordered fitted subset. Reversed, duplicate and foreign sources failed. A restored request accepted the exact receipt subset and rejected omissions and additions.

From the corresponding clean and overlay directories with Python 3.13.3, pytest 9.1.1 and Node 20.12.1

```sh
cd "$T/final"
"$py" -m pytest -q -rs tests
ln -s "$R/models" "$T/final/models"
node --test tests/*.cjs
"$py" -m pytest -q -rs tests
cd "$T/overlay"
"$py" -m pytest -q -rs tests
for d in final overlay; do (cd "$T/$d" && "$py" -m pytest --collect-only -q tests > "../$d.ids"); done
cd "$T/final"
for phase in b d f; do AKANE_NEXT_L2_CONCURRENT=false "$py" -m scripts.evaluate_step7s5"$phase" > "../post$phase.jsonl" || break; done
"$py" -m pytest -qs tests/test_step7s5g3.py
```

- Clean 247 passed, 215 subtests, 7 vocabulary skips. Linked 254 passed, 215 subtests. Frontend 16/16. Linked overlay 992 passed, 464 subtests. Both collected node sets matched their A lists with all 254 tracked IDs present and 738 extra in the overlay.
- Matched the ordered G.6 SHA-256 values for B 46, D 38, F 50. Used the [A normalization](step7s6a/commands.md) dropping only top-level keys ending in _ms and hashing sorted-key JSON arrays. G.3 passed 9/9. Reopened 6 and 5 sources, occurrences [1,1,1,1] twice. Tokens 1386/493/1542 and 1361/500/1540 with regenerated IDs. No weighted inference.
- Repeated the A source and AST count on parent, B1 and final. 59 Python files, 14,963 → 14,962 lines. 67 production source files, 18,977 → 18,976 total and 17,059 → 17,058 nonblank. 143 classes, 204 functions and 448 methods unchanged. 238 → 237 internal edges. Only native → provenance disappeared.
- Original binary diff and all 6,330 original untracked paths compared byte-for-byte after excluding only the two B notes. Helper and five appearance checksums matched. No other inputs staged.

**B complete.** [Handoff and verdicts](STEP7S6B_DEAD_CODE_HANDOFF.md). Stop. When authorized, record fresh repository state, compare app tree 7620ca3ffc19bd7688a81e38ac9abe74e8233e0f and freeze the C1 instruction and prompt inputs and hashes before any move.
