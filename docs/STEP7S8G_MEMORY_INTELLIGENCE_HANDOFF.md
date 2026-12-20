# Akane 7S8G · Memory intelligence, scalability and continuity

**Adopt the seven local production changes.** Akane now selects fewer unrelated approvals, withholds derived material after correction or deletion, avoids repeated archive work and continues a quiet maintenance backlog. At 50,000 approval records, warm median selection improved from 2.75 to 1.83 seconds. **Cold reads and long profile locks remain a foreground risk.** One live recall failed before the final retrieval fix. Only its corrected input has been verified.

[Progress](STEP7S8G_PROGRESS.md) · [Restart](STEP7S8G_RESTART.md) · [Baseline](step7s8g/BASELINE.md) · [Verification and commands](step7s8g/VERIFICATION.md) · [Offline evidence check](step7s8g/verify.py)

| Area | Verdict | Basis |
| --- | --- | --- |
| Memory infrastructure | Pass within the tested contracts | Exact user sources, explicit approval, independent editor control, correction, redaction, summary eligibility, withdrawal, delivery, reopen and shutdown passed. |
| Retrieval and context | Improved, bounded | 12/13 expected quotes retained at every size. Precision rose from 52.2% to 92.3%. Real Gemma templates spent 407 fewer tokens across 16 queries. One old paraphrase still missed. |
| Resources and performance | Partial improvement | Warm median and tail improved at medium and large sizes. The first read was slower across environments. Static and preempted maintenance resumed in fixtures. Local execution still parks Gemma. |
| Model utilization | Mixed | Gemma used the corrected color and right project. Qwen and Gemma got the corrected budget calculation right. The initial missing quote led to an echoed question. No new sampling after the fix. |

## G.1 · Starting point

Local main started at 3f41412, app 055753b38342be4c824b4895854f0cf6590bf9cb. The [architecture and authority map](step7s8g/BASELINE.md) records the baseline. One profile lock protects atomic JSON publication. Sessions store paired dialogue and separate assistant continuations. Approved exact user spans and bounded review drafts live in the profile. Summary segments cover a validated prefix. Delivered worker receipts require an origin and eligible evidence. Only the current user can originate a new analytical task. Summaries, public replies and worker conclusions have no approval power.

The initial scratch directory was unavailable on continuation. The preserved baseline reduction covers four sizes. We rebuilt only synthetic inputs from the frozen seed. Random receipt IDs, host load and OS caches can differ. Original per-turn rows, contention and lock measurements were unavailable. No personal conversation store was used. No rerun of the earlier runtime audit or completed baseline.

## G.2–G.6 · Changes enabled by default

| Commit | Defect and retained change |
| --- | --- |
| e0ddc65 | Shared surnames and project words admitted weaker siblings. A strongest match covering all named subjects can suppress strict subsets. Preserve complementary facets, ties, repeated support, topic phrases and pin fallback. |
| 332153e | Different automatic spans from the same deleted or superseded turn survived review. Check incarnation-bound turn digests on read, stage and save. Preserve explicit editor actions. |
| 4debcf5 | Mixed-span and deleted material entered derived segments, worker pairs and receipts. Recheck eligibility through assembly, worker loading, historical search, recovery and publication. |
| 742fd1d | H03 repeatedly parsed the same approval document and reopened siblings. Check fresh private bytes against one bounded approval cache. Reuse validated siblings during the same locked selection. |
| c931c20 | A static eligible backlog could stall forever. Let a successful partial advance or scheduler priority interruption arm another bounded periodic opportunity. |
| cf4c3d5 | A live recall had one weak lexical match. Permit a unique match on the same possessive and normalized subject for explicit recall after stronger methods abstain. A correction no longer wins admission on one incidental word against a strong named subject. |
| 3935271 | Looking up a delivered finding by task ID bypassed later withdrawal of its explicit supporting message. Check that turn when considering automatic historical reuse. |

4898ca1 recorded the integrated controls and live preregistration. The final app tree is **c935c80a36e871bb521e8cc6f83673626ce5ba29** at 3935271. The closing commit contains records only.

## Retrieval and context cost

The [frozen harness](step7s8g/benchmark.py) uses varied approvals, one supersession, duplicates, similar names and projects, unrelated material, original exchanges and 20 delivered receipts. One positive question needs two quotes. Precision counts correct primary quotes divided by all selected primary quotes. Supporting references cost no additional primary. The initial ranking and final selection rows below each held across the sizes measured.

| Snapshot | Correct / returned | Expected hits | Correct first | Negative injections | Gemma quote cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3f41412 | 12 / 23 | 12 / 13 | 11 / 12 | 0 / 4 | 1,726 |
| Named filter through c931c20 | 12 / 15 | 12 / 13 | 11 / 12 | 0 / 4 | 1,401 |
| Final selection cf4c3d5 | 12 / 13 | 12 / 13 | 11 / 12 | 0 / 4 | 1,319 |

The final ranking suppressed ten of eleven extra quotes. The remaining extra is the user's own beverage preference accompanying Mira Chen's preference. The old sparkling-water paraphrase lacks a lexical match and lies outside the newest 64 semantic candidates. Final selections contained zero repeated primary texts and every selected source was an active, correctly bound user statement. The Glade duplicate retained source support. The short recycling question still triggers incidental recall. A longer unrelated control abstained. No tuning of conversation guides or matching thresholds.

Quote cost uses the same 100-row inputs, summing each actual rendered prompt minus the fit without approvals. Full prompt totals were 14,299 → 13,974 → 13,892. The [original](step7s8g/templates-before.jsonl), [intermediate](step7s8g/templates-current.jsonl) and [final](step7s8g/recall.jsonl) records separate selection, fitting and model use.

In one mixed Juniper case the Gemma fitter gave these cumulative costs. Order matters because attribution and instructions can change with each addition.

| Content added | Increment | Total input tokens |
| --- | ---: | ---: |
| Character, system, routing, formatting and current question | 792 | 792 |
| Two recent exchanges | 38 | 830 |
| Three earlier segments | 175 | 1,005 |
| Approved evidence | 124 | 1,129 |
| Earlier dialogue | 72 | 1,201 |
| Attributed analytical result and associated guidance | 168 | 1,369 |

Standalone bodies were 693 system tokens, 14 current-user tokens and 17 quoted-source tokens. They are included above. The 256-token response reservation left 2,471 positions free. The budget and finding each appeared once. Chronology, fallibility and uncertainty labels survived. In 134 integrated B/D/F role cases, B required spans were present, D selected and attributed all 16 required findings per role, and F retained all 30 requested spans per role. There were no flagged duplicates or unwanted items. Maximum L1 inputs B/D/F were 3,408 / 3,158 / 3,523 and L2 were 734 / 319 / 504. All kept their original reserves. Separate final retrieval checks on 64 G3 role cases matched the prior missing, unwanted and duplicate flags. L2 still omits Z43 from an indivisible mixed turn whose paint span changed. L1 retains that original dialogue.

## G.3–G.4 · Freshness and authority

[Regression cases](../tests/test_step7s8g.py) reproduced stale alternate suggestions, active text after deletion in an aggregate, and pending and delivered conclusions backed by withdrawn local originals. The fixes preserve the original timeline. A partial correction can leave valid dialogue in the same turn. Automatic summary or worker reuse of an indivisible affected turn is withheld. An unrelated segment survives, and removing a temporary exclusion restores eligibility. Full supersessions still remove the whole replaced exchange from automatic recent selection. A newer approved correction remains retrievable across sessions. Separately approved evidence can remain active.

Redaction removes the quote, details and source from the approval. The existing optional digest binds the session ID, creation time and turn. New source-loss redactions also use it. Previously stored redactions without that digest cannot reconstruct an erased origin. Draft filtering leaves explicit editor choices and rejection stubs intact. Ineligible aggregates remain on disk under the retention contract. Their automatic projection is checked again on every read, including after compaction and reopen. Unreadable approval state withholds optional derived evidence. Source checks do not infer whether free-form later text repeats a fact. Losing a mixed segment may cost an unrelated detail. The worker receives bounded originals and approved evidence, never model summary prose as user authority.

## G.5 · Scale and maintenance

Times below are milliseconds. Warm triplets are median / p95 / maximum. First means a new process and handle with uncontrolled filesystem caches. At 100 and 1,000 the harness used 32 warm samples. At larger sizes there were 16, so nearest-rank p95 is the maximum. File counts include the target profile, lock and findings. The last attachment-only guard did not change these attachment-free inputs.

| Rows | First before → after | Warm before | Warm after | Peak process RSS MiB before → after |
| ---: | ---: | --- | --- | ---: |
| [100](step7s8g/final-100.json) | 97.7 → 116.3 | 11.8 / 44.7 / 46.0 | 13.6 / 60.8 / 64.3 | 87.31 → 87.98 |
| [1,000](step7s8g/final-1000.json) | 115.4 → 156.1 | 51.2 / 83.2 / 86.2 | 36.8 / 82.9 / 84.5 | 94.44 → 92.50 |
| [10,000](step7s8g/final-10000.json) | 541.3 → 642.9 | 482.9 / 534.0 / 534.0 | 304.9 / 352.6 / 352.6 | 166.72 → 153.12 |
| [50,000](step7s8g/final-50000.json) | 2,717.8 → 3,381.6 | 2,749.2 / 2,850.5 / 2,850.5 | 1,826.7 / 2,034.0 / 2,034.0 | 480.69 → 463.34 |

| Rows | Lock median / p95 | One contending read | Session loads per selection | Archive median | Approval/source median | Candidate generation and ranking median / p95 | History median |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 13.4 / 60.6 | 23.4 | 6 | 1.9 | 0.6 | 0.6 / 47.7 | 5.4 |
| 1,000 | 36.1 / 82.2 | 39.0 | 6 | 12.8 | 6.0 | 6.1 / 52.2 | 5.8 |
| 10,000 | 298.6 / 346.5 | 293.2 | 10 | 125.8 | 61.6 | 63.4 / 134.5 | 16.2 |
| 50,000 | 1,779.4 / 1,987.2 | 1,784.4 | 30 | 944.6 | 313.8 | 344.4 / 643.6 | 82.4 |

**H03 is mitigated and remains open at scale.** One approval decode and four session loads replaced repeated validation and six loads in the two-query regression. Each selection still checks descriptor ownership, mode, links, bytes and live original spans. Equal-size edits with restored timestamps, duplicate JSON keys and permission changes failed closed. The per-handle cache holds one frozen record tuple and serialized metadata, capped at 64 MiB of input and 50,000 rows. The cap is on source size, not heap use. Larger files use ordinary validation. Changes, invalidity, publication or close invalidate reuse. Archive data is shared only for the current locked read. H03's original 97-receipt miss still needed 54 encodes over six reads, warm 39.3 / 36.9 ms for L1/L2. The 41-pair, 40-finding miss required 93 encodes and 68.6 / 67.6 ms. Incremental semantic fills, full-file checks and lexical search still consume time under lock.

| Rows | Approval bytes | Session bytes | Total bytes / files | Resident vectors / payload bytes |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 105,433 | 118,514 | 241,884 / 13 | 68 / 278,528 |
| 1,000 | 1,056,613 | 924,594 | 1,999,144 / 13 | 68 / 278,528 |
| 10,000 | 10,577,158 | 9,004,274 | 19,599,369 / 17 | 44 / 180,224 |
| 50,000 | 52,935,897 | 44,999,877 | 97,953,711 / 37 | 44 / 180,224 |

[Growth records](step7s8g/growth.json) include 17,803 finding bytes and 134 profile bytes per store. Vector payload uses 512 doubles each, excluding container overhead. Three existing banks hold at most 64 items each, eight new candidate encodes per search. Observed fill depends on request count. No disk vector index, schema migration or new database. Peak RSS includes the interpreter and encoder. No separate cache heap, per-allocation physical memory or sustained lifetime estimate.

**Maintenance.** [Fixed-clock tests](../tests/test_step7s8g_maintenance.py) use the real scheduler, compaction validator, publication and store with a synthetic model. Of 17 pairs, two remained protected. The first commit reached 4. Reopen advanced to 8, 12 and 15 with one skipped quiet check between jobs, zero gap and no duplicate. The three fixture check-to-idle times were 3.6, 3.9 and 4.1 ms. At the existing five-minute interval those opportunities are 5, 15 and 25 minutes after reopen if idle. A busy check added no parallel job. Foreground preemption left frontier zero, then advanced to four after a quiet window. Invalid output stayed held over four checks. Scheduler fixtures covered cold deferral, user task priority, cancellation, timeout, restart and shutdown. Real model maintenance duration and sustained queue stability remain unmeasured.

## G.6 · One live protected journey

[N1](step7s8g/N1.jsonl) sampled the c931c20 product once at defaults. Effective Gemma lazy embedding and both last-row profiles qualified. No local pair was eligible. The [7S8F runtime and limits](STEP7S8F_PRODUCTION_RUNTIME_HANDOFF.md#settings-and-rollback) remain intact, including 4,096 / 2,048 contexts, 512 / 256 batches, full Metal, Q8_0 KV, sampling, Gemma thinking off and Qwen deliberate reasoning.

- Ordinary file-extension question received no personal quotes. Initial moss-green recall received none either and Gemma echoed the question. This was a retrieval miss. The later deterministic fix put the exact quote once in a 911-token input. Generated use of that repaired input remains unknown.
- Gemma received the approved navy correction without moss green and answered navy. It answered copper for the observatory without the theater's slate. The initial project input also included navy. The follow-up fit removed it. Ordinary, recall, correction and project first public pieces arrived in 1.270, 1.196, 1.338 and 1.255 seconds.
- The Brook order automatically delegated against the exact current user text, origin, session and digest. The public acknowledgment arrived at 4.229 seconds. The worker received the corrected $90 budget and price of $5 each plus $8 setup, with no obsolete $85 quote. It fitted 372 input tokens plus 1,024 private positions including boundary and 256 final, 72 s private and 120 s execution allowance. The L2-attributed result and public answer both gave $88 for 16 posters with $2 left. The synthesis had 1,344 input and 384 reserved. No approval was created by either model.
- Gemma close to restored open took 62.04 s. This remains a significant gap in foreground availability. Delivery reached consumed about 65.46 s after acknowledgment. Three messages survived cold reopen, zero pending receipts, four active explicit approvals. Both schedulers drained, model owners closed and holder checks passed. Start/end samples showed pressure 1 and zero swap, with 3.5 MiB additional pageouts. There is no inference distribution, paired proof or physical remote-host result.

## Regression, rejected choices and rollback

[Final regression evidence](step7s8g/regression.txt) and [supplemental checks](step7s8g/shipping-vocabulary.jsonl) cover tracked defaults, forced sequential, maintained overlay, external-worker fixtures and frontend. Both tracked runs passed 370 tests plus 215 subtests with eight local vocabulary skips. Maintained passed 1,107 plus 464 subtests and the same skips, with one missing-file failure in a Qwen digest fixture. All nine file-dependent cases passed separately. Frontend 17 passed. No outstanding failed checks. The software boundary keeps persistent data local and sends only authorized worker evidence.

Rejected a broader one-word fallback because generic overlap can inject unrelated material. Kept the 64-item semantic limit and ambiguity threshold. Rejected metadata-only reuse because equal-size restored-time substitution is possible. Avoided persistent indexes, cross-turn mutable session snapshots and wider history scans without an invalidation and memory case. Kept failure suppression instead of unlimited maintenance retries. These are design decisions, with no measured speed claim for unimplemented alternatives.

**Rollback on a clean release checkout.** Stop the application and preserve its profile. Use only the relevant source diff. For example, to remove periodic catch-up, first check the reverse patch. Apply it without the check option only when performing a rollback. Run the relevant tests, rebuild and restart. No profile conversion is required.

```sh
git diff c931c20^ c931c20 -- app/ai/memory | git apply --reverse --check
```

- Independent source reversals use 3935271 for attachment eligibility, cf4c3d5 for possessive recall and correction ranking, c931c20 for scheduling, 742fd1d for read reuse and 4debcf5 for summary and receipt guards. Removing a withdrawal guard reopens its recorded defect. Retain those guards in production until a replacement passes the same tests.
- For only the first named filter, remove its strict-subset branch in retrieval.py, retaining the strongest-match calculation used by cf4c3d5. To reverse the entire named change by patch, reverse cf4c3d5 first. For review filtering alone remove the two _filter_maintenance calls, its helper and the stage eligibility condition. Keep the common digest helpers and redaction binding used by subsequent guards. The raw 332153e patch conflicts with the later cache loader.
- Full source rollback was rehearsed in an isolated export. Reverse 3935271, cf4c3d5, c931c20, 742fd1d, 4debcf5, 332153e, e0ddc65 in order. Result matched 3f41412 byte for byte. Already withdrawn material and removed automatic suggestions are not restored by reverting code. No rollback applied to this workspace.

## Close and recommendation

Local main only, no push. Only seven production files under app/ai/memory changed. The staged UI pair, eight working paths, 6,329 unrelated untracked entries and 34 collapsed ignored entries retained their intake fingerprints. Model lengths, installed versions, allowlisted settings and F replay matched. The asset manifests were no longer available at close. [Verification](step7s8g/VERIFICATION.md) records the intake check and separate final static fingerprint. No temporary model links, inference processes or diagnostic listeners remain.

**Recommend 7S8H after review.** Measure cold profile startup, sustained foreground lock waits, cache lifetime, quiet-window throughput, recovery under pressure and the long protected foreground gap. Keep the pair gate closed. Retain the green omission, extra drink match, short-query leakage and mixed-turn loss for later intelligence qualification. V1.0 remains the text-based Celestial AI Companion on the [revised roadmap](step7s8f0/REVISED_ROADMAP.md). Stop at 7S8G.
