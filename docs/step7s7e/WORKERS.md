# Background intelligence

[Source questions and key](workers.py) · [Raw results](results.json) · [Per-job positions, time and aggregated costs](worker-counts.txt) · [Replay checks](synthesis.py)

## What was measured

An independent synthetic profile per problem. Explicit current request, real Gemma decision, exact accepted source, committed acknowledgment, protected sequential Qwen load and execution, validated finding, Gemma delivery, short follow-up and reopen. Original task and seed match across arms. Fare, boxes, code and the repeat logs use 617. Shift, logs, logic and courier use 1291. Four later transfer prompts use 2081 and 3181. The repeat is deliberately counted separately. Eleven distinct problems plus a repeat, per worker. Transfer examples are 4/11 fresh even treating all of the first set as development. These do not test large source attachments, adversarial contamination or a distribution of real user requests.

L1 can omit irrelevant context before dispatch. The worker fits the authorized task before optional evidence. It receives the original user request if it differs from the delegated task and preserves binding for relevant earlier text. Qwen 3.5 9B on Metal uses the same 2048 limit, up to 1024 private positions and a 72-second private allowance, with 512/384/256 finding reservations. A full budget closure here records 1023 private positions. A final constrained JSON object requires a valid native stop, text and source checks. There is no semantic validator. A complete budget transition is different from a timeout. Only public findings and counts were examined. An internal reasoning mistake cannot be distinguished from a final transcription error without observable evidence. The output calculation, public synthesis and later follow-up can be distinguished.

## Scoring

Count the requested decision separately from the quality of the supporting explanation. Require every material constraint, the requested outputs, usable code and valid stated checks for strict finding. An unsupported numerical illustration fails even if the headline is right. The logic key requires both unknowns with reasons. Several answers loosely contrasted “some” with “all” or treated membership as permission. In formal logic “some” doesn't exclude all, and only members entering does not guarantee permission. Credit both correct unknowns when the reason identifies missing individual evidence, flag the stronger inference. Follow-ups ask for the bottom line, so they can omit detail but cannot introduce a wrong value. Numbers below are manual assessments. Lifecycle assertions and timings come from audit.py and measured.py.

|Panel|D-C|Whole worker|
|---|---:|---:|
|Initial strict findings|6/7|7/7|
|Conflict repeat|1/1|0/1|
|Transfer strict findings|4/4|4/4|
|Task understood and main requested outcome correct|12/12|12/12|
|Requested components supplied in finding|12/12|12/12|
|Applicable hard cost, count or schedule constraints respected|5/5|5/5|
|Quantitative checks supported, including conflicts and poll bounds|7/8|7/8|
|Conflict, unknown status, tradeoff and nonunique overlap correctly qualified at headline|5/5|5/5|
|Findings with a questionable supporting number|1/12|1/12|
|Authorized, completed, validated, consumed and five entries reopened with none pending|12/12|12/12|
|Timeout, invalid finding or delivery failure|0/12|0/12|

The eight numerical checks cover fares, shift, boxes, both log trials, tables, stage and overlap. The five constraints exclude the unconstrained courier. The two conflict prompts are the same task. The D-C example at 1291 had both instruments off by +2.5 around 17.5. That would produce two 20s. Whole at 1291 explicitly allowed the truth outside both readings despite ambiguous wording. At 617 D-C got the explanation right and Whole introduced an unexplained 17-degree threshold. Reading 16 trivially implies a *reading* below 17, but there is no such bound on the truth. This is a conservative failure on justification. The unsupported-assumption count concerns quantitative support. Qualifying the studio wording more strictly would lower both scores. Check and Team got 5/7 strict findings with an unjustified range and $49 for $43, despite a correct $35 winner. Proof got 2/3 findings and 3/3 first deliveries because Gemma repaired a broken Python function. Never credit that as an L2 solution.

## Cost and handoff

Whole and Joint have identical worker instructions. The first three difficult jobs in Whole used Format on delivery, the other four used Fidelity. Pool Qwen counts only. D-C used 6,984 private and 946 finding positions on seven, versus 7,161 and 617. Median cold worker load 1.894 → 1.611 s, execution 57.469 → 54.394 s and total 62.761 → 59.956 s. All four new jobs on each side used 4092 private positions total. Finding positions fell from 469 to 366. Execution medians 56.966 → 56.212 s. One natural private closure on D-C logic, none for Whole. All other jobs closed at budget, with no evidence for reducing the hard reserve. A soft target of 200 did not yield adaptive effort. Multiple large system clock jumps occurred during execution. Use monotonic seconds only.

On the seven D-C jobs, initial synthesis got 5/7, the bottom line 6/7. The invalid one-line Python and an unjustified temperature range cost the first two points. The range persisted on follow-up. On the four transfer prompts D-C got both stages right 4/4. In real Joint transfer the worker produced all four useful findings. Synthesis kept the $96 vs $101 table comparison and ten-minute stage shortfall, gave the *fixed* program's output as the original and dropped the requested proof of the 10–50 poll bounds. Initial 2/4, follow-up 4/4. At 1291 Format also reversed the sign logic for sensors in its response to Whole. There is no qualification for that combination.

The fixed executor replays use findings from actual completed jobs through the ordinary receipt and delivery flow. These are Gemma trials only. With the same original seven results Format broke the fare by omitting the fee. Layout used bag or [] and would lose a passed empty list. Fidelity kept all seven main answers but the room follow-up said 80 minutes for an 85-minute schedule. On four further D-C findings Fidelity recovered Python's aliasing behavior but omitted the poll explanation. The unchanged D-C delivery on Joint findings repeated both transfer defects. Answer removed the social guide and contradicted itself in its first line about Python. Keep the original worker. Its explicit description of both the original and repaired state may have helped, but this test cannot prove why.

## Production decision

Adopt Block in 2511db3 on the original Qwen instructions. [Fixed findings](synthesis.txt) isolated delivery on 11 tasks. Nine flat answers matched, two indented ones used structure-aware guidance. Strict initial answers improved from 9 to 10 and follow-ups stayed at 10. The temperature range remains unsupported. Release [packs](production-qboxes_617.jsonl) and [Python](production-qcode_617.jsonl) reproduced the D-C finding bytes with real Qwen. The repair uses bag=None and checks identity with None, preserving supplied empty lists. On the new [loop](block-qloop_3181.jsonl), the same worker text previously delivered as invalid Python now retained its after-loop return. [Execution checks](code-check.txt) followed reviewed syntax matching. This is evidence for preserving existing structure during delivery. It does not establish a change in worker intelligence or reliable repair of unstructured code.
