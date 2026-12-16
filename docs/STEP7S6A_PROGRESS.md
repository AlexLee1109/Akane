# Phase 7S6A · 15 December 2026

1. **Start verified.** main +14 at 863dfbcb21e30cfc2df2a6842914178e39522ae2, direct parent 5aa091bce841f1b647c6980c10e4942ee0747983. No app delta between them. Empty index, nine local modifications +501/−139. Current git diff SHA1 955e5fe418643d1a86d0cc6651da90c2a1f74416 differs from the G.6 log. Counted 6,330 untracked vs reported 6,331, cause unknown. Freeze this snapshot independently. Read AGENTS, skills, engineering investigation playbook and worker contract. Direct session per operator. Read 7S5 summary, issues including closing 35, G.6 progress, qualification and inventory. Cross-checked 7R1/R4, Q14, S4, G.1–3 decisions. Temporary archive T, root R, py=$R/.venv/bin/python, D=docs/step7s6a absolute. Commands below and in commands.md.
```sh
git status --short --branch
git log -3 --oneline
git rev-parse HEAD
git diff --cached --stat
git diff --stat
git status --ignored --porcelain
T=$(mktemp -d /private/tmp/akane6a.XXXXXX)
git ls-files --others --exclude-standard -z > $T/original
git diff --binary | shasum
git archive HEAD | tar -xf - -C $T
```

2. **Production census.** Archive pathlib rglob with splitlines and strip reproduced 59/14963 and 67/18977. 13,475 Python and 17,059 total nonblank. Two other tracked app files classified separately. Per-file scan follows.

3. **Dependencies.** Ran scan.py on T. 238 Python edges, two multi-module components including deferred imports. Inspected resource loaders, dynamic registrations, command roots and package exports. Saved inventory, imports, calls, state, contracts and execution graph.

4. **Entry points.** Checked installed scripts, CLI diagnostic and help, server decorators, lifespan, popup binding, terminal, worker and offline relocation. Distinguished tracked reset from workspace purge.

5. **L1.** Compared vocabulary-only raw Jinja and native.prepare with separate and grouped assistant rows. Both reproduce template joining. Documented C correction, preserved prompt and protocol paths.

6. **L2.** Traced all 20 stages against host, worker, scheduler, adapter and store. Verified handoff exits before archive, and separated manual, synchronous and remote paths.

7. **L3.** Metadata-only walk plus store, memory, summary, retrieval and receipt inspection. Found legacy DATA_DIR collision. Saved migration design and L01/L02 gates. No user store opened.

8. **Native.** Mapped loader, sampler, lock and cancellation transitions through rollback and retry. Preserved pressure evidence and deferred regression. Recorded default concurrent policy versus G.6 process override.

9. **Application.** Verified setting precedence, effective defaults, dependency metadata, 26-route construction and resource reads without dev trees. Classified nine dirty files, untracked reset and ignored UI dependencies.

10. **Development.** Counted tracked and original untracked categories, imports, script dependencies, legacy fixtures and generated output. Saved development boundary and archive gates.

11. **Test ownership.** Compared 992 and 254 node sets. 738 local only. Clean retry 247+215 with seven skips, linked 254+215. Overlay 992+464. Node 16. All 134 ordered vocabulary rows matched G.6 hashes.

12. **Baselines.** Saved complexity definitions and historical RSS. Corrected missing cancellation argument in temporary probe then ran three successful synthetic retention samples. No weight sampling or pressure attempts.

13. **Candidates.** Checked references including script patches, runtime properties, three alias identities and four digest equivalences. Recorded exact B1–B3 and deferred groups. No whole-file deletion proven.

14. **Target.** Saved source-to-owner decisions, package tree and proposed dependency graph. Mapped non-source resources separately. Follow contracts, sequence and gates.

15. **Sequence.** Ordered B–D by consumer migrations and fixtures. E cutover requires the storage plan and explicit later authorization. Code-only rollback per unit.

16. **Implementation plan.** Completed B–H units, verification gates, rollback and roadmap, cross-checked 35 dispositions, saved handoff. Validation and scoped local checkpoint follow.

## Validation and checkpoint

Temporary check.py reconciled every path and line count to the starting archive, all 67 owner rows, 238 Python edges, TSV shape, test totals, local links and all 35 status assignments (9 resolved, 13 mitigated, 6 open, 4 deferred, 2 model limited, 1 hardware limited). Original diff and 6,330 unrelated untracked paths matched. The only intended checkpoint is the 20 audit documents/tables listed by the scoped diff. No weighted rerun, production edit or cutover. [Measurement commands](step7s6a/commands.md) and [handoff](STEP7S6A_ARCHITECTURE_AUDIT_HANDOFF.md).

```sh
"$py" "$T/check.py"
git add -- docs/STEP7S6A_ARCHITECTURE_AUDIT_HANDOFF.md docs/STEP7S6A_PROGRESS.md docs/step7s6a/*.md docs/step7s6a/*.tsv
git diff --cached --check
git diff --cached --stat
"$py" "$T/check.py" staged
git commit -m "docs: audit Akane architecture and sequence 7S6 simplification" -- docs/STEP7S6A_ARCHITECTURE_AUDIT_HANDOFF.md docs/STEP7S6A_PROGRESS.md docs/step7s6a/*.md docs/step7s6a/*.tsv
"$py" "$T/check.py" committed
git status -sb -uno
git diff --cached --stat
```
