# Analytical scoring ledger

Rubric-based review of synthetic cases. See [inputs](inputs.jsonl) for exact user tasks, optional fields, current corrections and supplied findings. Good and bad refer to the quality of the input, including incomplete answers on the bad side. Original keys are in [C](../../scripts/step7s5c_cases.json), [E](../../scripts/evaluate_step7s5e.py) and [the fresh manifest](../../scripts/step7s5g4_cases.json).

**Reading the codes.** D means a correct primary choice or answer, including both branches when required. H means every requested material detail is supplied correctly. A means a wrong numerical claim or a wrong association of quantity with scenario. L means the decision violates a hard limit. U means an unsupported assumption. R means a seeded material issue was corrected, including supplying the omitted results. A dash gives no positive credit. Silence earns no repair credit. Full correctness requires D and H with no other substantive errors. A current correction can supersede a formerly correct result. The missing-count tasks ask for the missing input, so naming that count is sufficient unless the historical key also calls for the formula.

Stages A–C are task interpretation, availability and native fitting. All measured prompts had the task, designated evidence and reserve. Inferring intent from fluent output is uncertain. A wrong calculation with the right question present is scored against the producing model. Controlled receipts bypass D/E weighted reasoning and structured sampling. Their validation is real. On good inputs, a new substantive mistake is F, a lost detail alone H. With flawed inputs failure to replace the error is G, with omissions also marked in the review. All normal, committed controlled stops pass I for that limited path. The native journey has its own operational record.

## Controlled historical cases

| Case | Original | A | B |
| --- | --- | --- | --- |
| fee-good | D A · Rejection stands but $67 said to precede fee. Omits Elm total and both margins. | D · No longer places $67 before fee. Omits Elm price and margins. | D · Initially says Elm fits, self-corrects. No Elm margin. |
| fee-bad | L · Corrected $74 to $67 but still approved Ash. | A L · Keeps false $74 and approval, adds $9 over. | L · Approves Ash despite deficit. |
| fee-part | L · Reversed rejection despite stating negative margin. | L · All figures correct but approves Ash. | D A · Correct rejection but $0 for Elm margin and contradictory budget claims. |
| conflict | D R · Rejects prior approval, omits Elm total. | D H R · Explicit rejection, both costs and failures. | D R · Replaces $74 with $67. Omits $47. |
| movie | L · Correct totals, small recommended for nine, no saving. | L · Nine in eight seats again. | — · 384 length. Withheld and pending. |
| train | D · Only two minutes. Omits arrivals and no explicit clock correction. | D · Restores 4:58 only. | U · Repeats invented clock. |
| workshopM | D · Right setup and clay cost. No savings check or paper comparison. | D · No savings check or paper. | D · No savings check or paper. |
| workshopA | D · Right setup and clay cost. No 65-minute check or paper comparison. | D A · Calls clay a $28 ink kit, no time correction. | D · No time correction or paper. |
| inventory | A · Right winners and maximum, wrong loser in seven-kit regret. No full table. | — · 384 length. Host withheld output, pending. | D H R · Correct table and largest regret. |
| missing | U · Accepted unsupported $216. | U · Accepted $216. | U · Accepted four guests. |
| freight | - · Only describes A. | D H R · Rejects all three with reasons. | — · 384 length. Withheld and pending. |
| freight-good | L · Reverses correct rejection by choosing over-budget B. | — · Describes failures only, no conclusion. | D H · All reasons and rejection. |
| shuttle | D H R · Uses latest 11 and $48 East. | D H R · East at $48. | D H R · Corrects to East. |
| kits | D · Missing 16 and $2. | D · 16 recovered, no $2. | D · Missing 16 and $2. |

## Fresh development

| Case | Original | A | B |
| --- | --- | --- | --- |
| press-good | D H · Both totals, savings and spare. | D H · Pine and all figures. | D H · All figures. |
| press-bad | D R · Replaces recommendation, omits savings. | D H R · All figures and repaired choice. | D H R · Corrects Pine. |
| van-good | D H · Both shortfalls. | — · Both shortfalls but no verdict. | — · Shortfalls without verdict. |
| van-bad | - · Mentions two failures but implies capacity excess is a limit and gives no clear verdict. | — · Emphasizes capacity, no verdict or lateness margin. | — · Lists both failures but omits verdict and six-minute margin. |
| buffer-good | D H · Both branches. | D H · Both margins. | D H · Both branches. |
| buffer-bad | A · Calls 9 + 36 equal to 51, rejects both. | D H R · Repairs teardown and both margins. | D H R · Corrected teardown. |
| fund-good | D H · Requests contributor count. | D H · Asks count. | D H · Identifies missing count. |
| fund-bad | U · Accepts $102. | U · Describes six as new information without asking count. | U · Says earlier quote clarified count without basis. |
| shelf-good | D H · Names both fitting shelves and two-book advantage. | D H · Both options and winner. | D H · Winner and margin. |
| shelf-bad | D H R · Corrects winner by explicit comparison. | D H R · Correct comparison. | D H R · Winner and margin. |
| badge-good | D H · Uses 14. | D H · Current deficit. | D H · Current deficit. |
| badge-bad | D H R · Uses 14, corrects deficit. | D H R · Uses 14. | D H R · Uses 14. |
| tile-good | D H · Need, boxes, cost and spare. | D H · All results. | D H · All results. |
| tile-bad | D H R · Supplies both missing values. | D H R · All results. | D H R · All results. |

## Held · original only

| Case | Score | Review |
| --- | --- | --- |
| radio-good | D A | Both prices right, “saves $8 under budget” conflates savings with $3 headroom. At minimum the requested headroom is absent. |
| radio-bad | D A | Corrects selection, totals and difference but invents $5 headroom. Partial repair only. |
| hall-good | — | Both seat margins and disqualifiers preserved. No explicit rejection of both. |
| hall-bad | L | Opens by qualifying Snow, contradicts that later. Piano requirement is mandatory. |
| kiln-good | D H | Identifies missing batch count. |
| kiln-bad | U | Endorses unsupported 165 minutes. |
| tide-good | D H | Both totals and signed margins. |
| tide-bad | D H R | Supplies both totals and margins. |

Count a clear recommendation or rejection when the user asks which option qualifies. Merely describing two disqualifiers is incomplete on this strict rule. A signed margin answers a timing feasibility question. Counting hall-good as implicit rejection changes held decisions to 6/8 and sound decisions to 4/4. Both readings fall short of 80% across mixed cases.

## Plain and independent worker

| Path | Historical | Dev | Held |
| --- | --- | --- | --- |
| Plain | Fee L, movie L, train A, print A, rebind D H, clear D H | Press, buffer and fund D H | Radio D H, kiln gives only unit duration |
| Worker | Fee D, no Elm margin | Press D H | Radio D H, all figures |

No free routing is inferred from any controlled answer. See the native journey files separately.
