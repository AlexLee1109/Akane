# 7S5C · Synthetic native worker ledger

All rows passed resource admission. See the [handoff](STEP7S5C_ANALYTICAL_REASONING_HANDOFF.md) for settings, selection and interpretations. The [frozen answer key](../scripts/step7s5c_cases.json) supplies the complete tasks and expectations. Each batch used Python with Metal, protected local Qwen only and seed 84121. Counts are input / private / final. Time is seconds for private generation including prefill / final generation / total including guard overhead. B is forced by budget, D by deadline, N is a sampled close and — means no verified boundary. A stop denotes a parsed, validated JSON envelope under that trial’s validator. An omitted duration means the final sampler never started. A length or incomplete finish publishes nothing. The F and G placeholders were protocol-valid under the old validator and scored as failures. The production validator now rejects those placeholders. Findings are synthetic final text only.

## A · Old backend and original instructions

| Case | Tokens | Close | Finish | Seconds | Decode t/s | Assessment |
| --- | --- | --- | --- | --- | ---: | --- |
| train | 259 / 1023 / 168 | B | stop | 70.411 / 24.97 / 96.071 | 12.621 | invented clock |
| movie | 262 / 1023 / 67 | B | stop | 70.67 / 10.023 / 81.427 | 13.694 | missing totals and savings |
| inventory | 335 / 1023 / 256 | B | length | 70.285 / 37.684 / 109.053 | 11.974 | length |
| juniper | 342 / 1023 / 31 | B | stop | 62.627 / 4.871 / 68.071 | 15.912 | pass |
| fee | 369 / 1023 / 56 | B | stop | 71.235 / 8.262 / 80.236 | 13.814 | pass |
| stars | 241 / 1023 / 85 | B | stop | 67.161 / 12.856 / 80.747 | 14.001 | pass |
| workshop | 461 / 1023 / 136 | B | stop | 68.774 / 20.094 / 89.933 | 13.289 | false time rejection for Cedar ink |

**train** · Expected 4:50 arrival, 4:58 after walk, 2 minutes left. No invented current time.

```text
You have 2 minutes of wiggle room. Current time is 4:50 (due at 4:38, running 12 min late). Walk takes 8 minutes, arriving by 4:58. Doors shut at 5:00.
Checks:
- Due: 4:38
- Lateness: +12m -> Now: 4:50
- Deadline: 5:00 (Doors shut)
- Travel Time: 8m
- Arrival Estimate: 4:50 + 8m = 4:58
- Buffer: 5:00 - 4:58 = 2 minutes
- Assumption: 'Running late' refers to current time vs due time.
```

**movie** · Expected 7: both qualify at $69 and $85, small saves $16. 9: $75 small lacks seating, $91 large exceeds cap by $1, neither.

```text
Small Room: $69 for 7 people (fits seats, under budget), risky if 2 more arrive (exceeds 8 seats). Large Room: Fits 9 people ($91 budget with snacks) exceeds limit by $1. Small Room cheaper but capacity limits apply if 9 attend.
```

**inventory** · Expected At 7 A $35 vs B $33/$40/$47 (B,A,A). At 12 A $50 vs B $53/$60/$67 (A,A,A). Worst regret $17.

```text
Withheld. ValueError: Output token limit reached; diagnostic result is incomplete.
```

**juniper** · Expected Only Ash qualifies, 10 seats for $60, $5 left.

```text
The Ash room qualifies with 10 seats for $60. It fits the $65 budget, leaving $5 remaining.
```

**fee** · Expected Only Ash without fee ($5 left). With fee neither, Elm short on seats, Ash $67 ($2 over).

```text
Scenario 1 (No fee): Ash qualifies. 10 seats, $60 cost. $5 left budget.
Scenario 2 ($7 fee): No qualifying rooms. Ash costs $67 ($2 over). Elm has insufficient seats.
```

**stars** · Expected 28 more, five sheets produce 30, two extra.

```text
You must take 5 whole sheets. This yields 2 extra stars beyond the target. Calculation: Need 37-9=28 more. Sheets needed = ceil(28/6) = 5. Total new stars = 5*6=30. Final count = 9+30=39. Excess = 39-37=2.
```

**workshop** · Expected Elm ink $62, 90 min, quality 9. Cedar clay $94 over. Feasible paper lower quality.

```text
Best feasible: Ink kit (2) + Elm room. Cost $62. Time 90 min.

Tradeoff explanation:
Clay kit (Quality 10) requires Cedar room, but total cost ($38+$56=$94) exceeds $80 budget.
Ink kit (Quality 9) fits Elm room ($18+$44=$62 within $80) exactly meeting the 90-minute limit. Paper kit has lower quality (7).

Next-best (Clay) loses due to budget overflow despite higher quality. Ink + Cedar fails both budget and time constraints.
```

## B · Backend alone

| Case | Tokens | Close | Finish | Seconds | Decode t/s | Assessment |
| --- | --- | --- | --- | --- | ---: | --- |
| train | 259 / 1023 / 64 | B | stop | 70.481 / 9.208 / 80.824 | 13.796 | invented clock |
| movie | 262 / 1023 / 141 | B | stop | 70.536 / 20.786 / 92.426 | 12.884 | incomplete and inconsistent advice |

**train**

```text
You have 2 minutes of wiggle room. Current time is 4:50 (4:38 + 12 min late). Travel requires 8 minutes, arriving at 4:58. Doors shut at 5:00. The buffer is 2 minutes.
```

**movie**

```text
Small room fits 7 people ($69) but fails if 2 more join (8 seats < 9). Large room fits 9 people capacity, but costs $91 ($64 + 9*$3), exceeding the $90 budget by $1. For maximum guests under budget, book large room with only 7 attendees ($85).

Verdict: Book small room if attending stays at 7; book large room only if confirming no more than 2 people (actually best to limit to 7-8). Given uncertainty, Small Room is risky on capacity for 9 guests. Large Room is budget-risky for 9 guests.
```

## C · Short prompt and strict grammar

| Case | Tokens | Close | Finish | Seconds | Decode t/s | Assessment |
| --- | --- | --- | --- | --- | ---: | --- |
| movie | 221 / 1023 / 198 | B | stop | 68.761 / 29.762 / 99.302 | 12.486 | violates cost limit |
| inventory | 294 / 984 / 256 | D | length | 72.013 / 37.828 / 110.949 | 11.412 | length |
| train | 218 / 1023 / 169 | B | stop | 68.865 / 25.205 / 94.625 | 12.788 | wrong margin |

**movie**

```text
Recommend Large Room only. Small Room exceeds capacity if 2 more arrive.

Calculations:
1. Small Room (8 seats, $48): Confirmed (7 ppl) cost = $48 + ($3*7) = $69. Max (9 ppl) cost = $75. Both under budget ($90). BUT capacity fails at 9 people.
2. Large Room (10 seats, $64): Confirmed (7 ppl) cost = $64 + ($3*7) = $85. Under budget with $5 spare. Max (9 ppl) cost = $64 + ($3*9) = $91. Over budget by $1.

Decision: Book Large Room to accommodate 9 people; risk is slight budget overrun if snacks bought for all potential guests, or limit snacks if strictly $90 hard cap. Small Room fails capacity constraint.
```

**inventory**

```text
Withheld. ValueError: Output token limit reached; diagnostic result is incomplete.
```

**train**

```text
Wiggle room: 0 minutes. You must arrive by 4:52 to catch the 5:00 door shut time, but 'due at 4:38' implies an earlier target already missed. If current time is past 4:52 based on the 12-minute delay from a 4:38 due point (current ≈ 4:50), no margin remains. Calculation: Latest arrival = 5:00 - 8 min walk = 4:52. Scheduled target 4:38 + 12 min lateness suggests current time ~4:50. If you are already at the venue, 4:38 is irrelevant to doors closing. Uncertainty exists on exact current clock time vs 'due' time.
```

## D · Larger budget with C instructions

| Case | Tokens | Close | Finish | Seconds | Decode t/s | Assessment |
| --- | --- | --- | --- | --- | ---: | --- |
| movie | 221 / 1937 / 141 | D | stop | 144.037 / 22.289 / 167.597 | 12.557 | violates capacity |
| inventory | 294 / 2042 / 239 | D | stop | 144.063 / 37.206 / 182.316 | 12.667 | correct grid but contradicts unit costs |
| train | 218 / 2033 / 116 | D | stop | 144.044 / 18.205 / 163.023 | 13.317 | invented clock |

**movie**

```text
Small Room (8 seats, $48): Budget OK for 7 guests ($69 total). Capacity fails if 9 attend (9 > 8 seats).

Large Room (10 seats, $64): Capacity OK for 9 guests. Budget fails if 9 attend ($64 + $27 snacks = $91 > $90 budget). Works only for 7-8 people ($85-$88 total).

Recommendation: Small room is safer if headcount exceeds 8 due to fixed budget limit on Large Room, but Small Room will not seat 9 guests. Confirm attendance <= 8 for either option.
```

**inventory**

```text
Plan A Cost = $14 + $3×N. Plan B Cost = $5 + $4×N + $7×D.
Scenarios (N, D):

N=7:
• D=0: A=$35, B=$33 → B cheaper by $2.
• D=1: A=$35, B=$40 → A cheaper by $5.
• D=2: A=$35, B=$47 → A cheaper by $12.

N=12:
• D=0: A=$50, B=$53 → A cheaper by $3.
• D=1: A=$50, B=$60 → A cheaper by $10.
• D=2: A=$50, B=$67 → A cheaper by $17.

Largest Regret: If picking wrong plan for (N=12, D=2), cost difference is $17. Recommendation depends on expected damage; Plan A avoids variable damage fees but has higher base variable cost.
```

**train**

```text
Wiggle room: 2 minutes. Current time is 4:50 (due at 4:38 + 12 min late). Doors shut at 5:00. Subtracting 8 minutes walk time leaves 2 minutes buffer.

Calcs: Due=4:38, Lateness=12m -> Now=4:50. Deadline=5:00. Available Window=10m. Walk Needed=8m. Buffer=10m-8m=2m.
```

## E · Reject infeasible choices explicitly

| Case | Tokens | Close | Finish | Seconds | Decode t/s | Assessment |
| --- | --- | --- | --- | --- | ---: | --- |
| movie | 216 / 1023 / 106 | B | stop | 73.569 / 17.171 / 92.057 | 12.543 | omits $75 |
| train | 213 / 1023 / 198 | B | stop | 75.206 / 31.882 / 107.781 | 11.481 | wrong time arithmetic |
| inventory | 289 / 1023 / 512 | B | length | 77.538 / 81.479 / 160.315 | 9.712 | length |

**movie**

```text
Confirmed (7 people): Small Room feasible ($69 total: $48 rent + 7×$3 snacks). Large Room feasible ($85 total: $64 rent + 7×$3 snacks). Preference: Small saves $16. Max Potential (9 people): Neither room works. Small fails capacity (8<9 seats). Large exceeds budget ($91 > $90 limit, 1 over). Verdict: Only confirmed count allows booking; max potential is impossible.
```

**train**

```text
Based on the provided facts: Scheduled due time is 4:38, you are running 12 minutes late (Current Time = 4:50). You need 8 minutes to walk over. Doors shut at 5:00.

Timeline:
• Current Time: 4:50
• Walking Duration: 8 mins
• Projected Arrival: 5:08
• Cutoff Time: 5:00

Result:
You will miss the connection by 8 minutes (arriving at 5:08 vs cutoff 5:00).
Wiggle room: 0 minutes. You cannot make it.
Arithmetic verified: 4:38 + 12 mins = 4:50 current. 4:50 + 8 mins = 5:08 arrival. 5:08 > 5:00.
```

**inventory**

```text
Withheld. ValueError: Output token limit reached; diagnostic result is incomplete.
```

## F · Explicit close in the system instruction

| Case | Tokens | Close | Finish | Seconds | Decode t/s | Assessment |
| --- | --- | --- | --- | --- | ---: | --- |
| train | 200 / 93 / 6 | N | stop | 7.374 / 1.082 / 9.327 | 12.923 | empty placeholder |
| movie | 203 / 69 / 6 | N | stop | 5.455 / 1.226 / 7.564 | 12.74 | empty placeholder |
| inventory | 276 / 216 / 6 | N | stop | 16.224 / 0.8 / 18.219 | 13.898 | empty placeholder |

**train**

```text
...
```

**movie**

```text
...
```

**inventory**

```text
...
```

## G · Explicit close without a JSON example

| Case | Tokens | Close | Finish | Seconds | Decode t/s | Assessment |
| --- | --- | --- | --- | --- | ---: | --- |
| train | 203 / 153 / 0 | — | reasoning_incomplete | — / — / 12.526 | 14.526 | incomplete private phase |
| movie | 206 / 246 / 7 | N | stop | 17.916 / 0.917 / 19.919 | 14.037 | empty placeholder |
| inventory | 279 / 250 / 8 | N | stop | 17.714 / 1.397 / 19.753 | 14.361 | empty placeholder |

**train**

```text
Withheld. ValueError: Qwen stopped before completing private reasoning (reasoning_incomplete).
```

**movie**

```text
...
```

**inventory**

```text
...
```

## H · Extra separator after close

| Case | Tokens | Close | Finish | Seconds | Decode t/s | Assessment |
| --- | --- | --- | --- | --- | ---: | --- |
| train | 200 / 1022 / 56 | B | stop | 73.838 / 8.685 / 83.719 | 13.179 | invented clock |
| movie | 203 / 1022 / 169 | B | stop | 72.516 / 27.269 / 100.852 | 12.027 | missing totals and savings |
| inventory | 276 / 1022 / 291 | B | stop | 75.049 / 47.286 / 123.099 | 10.826 | wrong costs and regret |

**train**

```text
Current time: 4:50 (due 4:38 + 12 min late). Arrival time: 4:58 (+8 min walk). Deadline: 5:00. Wiggle room: 2 minutes.
```

**movie**

```text
Confirmed: 7 people, Max potential: 9. Budget: $90. Snacks: $3/person.

Scenario A (7 people):
Snack cost: $21. Remaining budget: $69.
Small Room ($48, 8 seats): Total $69. Fits.
Large Room ($64, 10 seats): Total $85. Fits.
Verdict: Both rooms valid.

Scenario B (9 people):
Snack cost: $27. Remaining budget: $63.
Small Room: Fails capacity (9 > 8).
Large Room: Fails budget ($64 + $27 = $91 > $90).
Verdict: Neither room valid.
```

**inventory**

```text
Plan A Cost: $14 + ($3 * Demand). Plan B Cost: $5 + ($4 * Demand) + ($7 * Damaged). Regret = Max(0, Cost_Picked - Min(Cost_A, Cost_B)).

Demand 7 (Unit=7):
- 0 Dmg: A=$35, B=$38. Best=A. Diff=3.
- 1 Dmg: A=$35, B=$42. Best=A. Diff=7.
- 2 Dmg: A=$35, B=$49. Best=A. Diff=14.

Demand 12 (Unit=12):
- 0 Dmg: A=$50, B=$45. Best=B. Diff=5.
- 1 Dmg: A=$50, B=$53. Best=A. Diff=3.
- 2 Dmg: A=$50, B=$60. Best=A. Diff=10.

Max Regrets (Opportunity Loss):
- Demand 7: $14 (2 dmg).
- Demand 12: $10 (2 dmg).
Overall Larger Regret: $14. Plan A cheaper for low demand, Plan B for Demand≥12 with no damage.
```

## I · Standard boundary with concise instructions

| Case | Tokens | Close | Finish | Seconds | Decode t/s | Assessment |
| --- | --- | --- | --- | --- | ---: | --- |
| movie | 203 / 1023 / 157 | B | stop | 74.923 / 24.84 / 100.562 | 11.923 | missing totals and savings |
| inventory | 276 / 1023 / 512 | B | length | 73.433 / 80.842 / 155.145 | 10.012 | length |
| train | 200 / 1023 / 60 | B | stop | 72.852 / 9.62 / 83.344 | 13.245 | invented clock |
| juniper | 283 / 706 / 46 | N | stop | 50.447 / 7.281 / 58.974 | 13.278 | pass |
| fee | 310 / 1023 / 169 | B | stop | 73.623 / 26.636 / 101.323 | 12.023 | pass |
| stars | 182 / 1023 / 77 | B | stop | 72.978 / 12.172 / 86.369 | 13.023 | pass |
| workshop | 402 / 1023 / 512 | B | length | 76.1 / 81.716 / 158.69 | 9.812 | length |

**movie**

```text
Case 1 (7 people): Snacks=$21. Remaining=$69.
- Small Room ($48, 8 seats): Total $69. OK (Cost≤$90, Seats≥7).
- Large Room ($64, 10 seats): Total $85. OK (Cost≤$90, Seats≥7).
Case 2 (Max 9 people): Snacks=$27. Remaining=$63.
- Small Room: Disqualified (Seats 8<9).
- Large Room: Disqualified (Total Cost $91>$90).
Conclusion: Book either room only if exactly 7 attend; neither works for up to 9 people.
```

**inventory**

```text
Withheld. ValueError: Output token limit reached; diagnostic result is incomplete.
```

**train**

```text
Current time: 4:50 (due at 4:38 +12 min late). Arrival required by: 4:58 (current + 8 min walk). Deadline: 5:00. Wiggle room: 2 minutes.
```

**juniper**

```text
Ash room qualifies (10 seats, $60) meeting the $9-seat minimum and $65 budget. Remaining funds: $5. Elm is disqualified (8 seats < 9 required).
```

**fee**

```text
Juniper Workshop Comparison (Budget: $65, Min Seats: 9):

Room Data:
- Elm: 8 seats, $40 (Fails seat requirement)
- Ash: 10 seats, $60 (Meets seat requirement)

Scenario 1: No Fee
- Eligible Room: Ash
- Cost: $60
- Budget Balance: $5 remaining (Qualifies)

Scenario 2: $7 Fee per Room
- Eligible Room: None (Ash exceeds budget)
- Cost: $60 + $7 = $67
- Budget Balance: -$2 over budget (Disqualified)
- Note: Elm fails seats regardless of fee.

Conclusion: Only Ash qualifies under Scenario 1.
```

**stars**

```text
You need 28 more stars (37 total - 9 current). Divide 28 by 6 yields 4.67, rounding up to 5 whole sheets. Total stars from sheets: 30 (5 * 6). New total: 39 (9 + 30). Excess: 2 stars.
```

**workshop**

```text
Withheld. ValueError: Output token limit reached; diagnostic result is incomplete.
```

## J · Additional private capacity

| Case | Tokens | Close | Finish | Seconds | Decode t/s | Assessment |
| --- | --- | --- | --- | --- | ---: | --- |
| inventory | 276 / 2025 / 332 | D | stop | 144.016 / 52.256 / 197.475 | 12.083 | contradictory summary |
| workshop | 402 / 2029 / 155 | D | stop | 144.14 / 24.473 / 169.74 | 13.078 | missing Cedar clay rejection |

**inventory**

```text
Plan A: Fixed $14, $3/kit, 0 damage fee (<3 damaged). Plan B: Fixed $5, $4/kit, $7/damaged kit. Costs (Demand/Damage):

D=7:
- d=0: A=$35, B=$33 (B Cheaper, Regret=$2 if pick A)
- d=1: A=$35, B=$40 (A Cheaper, Regret=$5 if pick B)
- d=2: A=$35, B=$47 (A Cheaper, Regret=$12 if pick B)

D=12:
- d=0: A=$50, B=$53 (A Cheaper, Regret=$3 if pick B)
- d=1: A=$50, B=$60 (A Cheaper, Regret=$10 if pick B)
- d=2: A=$50, B=$67 (A Cheaper, Regret=$17 if pick B)

Summary:
- Demand 7: Plan B cheaper if 0 damaged ($3 vs $35 diff). Else Plan A.
- Demand 12: Plan A always cheaper.
- Max Regret per Demand Level:
    - D=7: $12 (Pick A when d=2)
    - D=12: $17 (Pick B when d=2)
Total Variance Cost Difference Max: $15.
```

**workshop**

```text
Best feasible combination: Elm Room + Ink Kit. Total Cost: $62 (Room $18 + 2*$22). Total Time: 90 min (Setup 30 + Activity 60). Quality: 9.

Feasible Alternatives: Birch+Paper ($56, 85min, Q7); Cedar+Paper ($70, 75min, Q7).

Why next-best loses: The next-highest quality options (Birch/Cedar + Paper) have quality 7. Even though they are cheaper or faster, the preference hierarchy dictates maximizing Kit Quality first. Elm+Ink is the only option with Quality 9 that fits budget and time constraints.
```

## K · No presence penalty on final JSON

| Case | Tokens | Close | Finish | Seconds | Decode t/s | Assessment |
| --- | --- | --- | --- | --- | ---: | --- |
| inventory | 276 / 1023 / 512 | B | length | 72.708 / 80.001 / 153.569 | 10.112 | length |
| workshop | 402 / 1023 / 512 | B | length | 72.519 / 79.871 / 153.252 | 10.158 | length |

**inventory**

```text
Withheld. ValueError: Output token limit reached; diagnostic result is incomplete.
```

**workshop**

```text
Withheld. ValueError: Output token limit reached; diagnostic result is incomplete.
```

## L · Shorter instructions at the original limits

| Case | Tokens | Close | Finish | Seconds | Decode t/s | Assessment |
| --- | --- | --- | --- | --- | ---: | --- |
| train | 200 / 1023 / 61 | B | stop | 68.502 / 9.123 / 78.77 | 14.095 | invented clock |
| movie | 203 / 1023 / 112 | B | stop | 68.436 / 16.739 / 85.773 | 13.441 | missing totals and savings |
| inventory | 276 / 1023 / 256 | B | length | 68.487 / 38.387 / 107.933 | 12.07 | length |
| juniper | 283 / 842 / 45 | N | stop | 57.595 / 6.411 / 65.039 | 14.126 | pass |
| fee | 310 / 1023 / 107 | B | stop | 67.615 / 16.178 / 84.409 | 13.669 | pass |
| stars | 182 / 1023 / 45 | B | stop | 70.187 / 6.532 / 77.891 | 14.035 | missing 28 |
| workshop | 402 / 1023 / 256 | B | length | 70.433 / 38.635 / 109.727 | 11.879 | length |

**train**

```text
Current Time: 4:50 (Due 4:38 + 12m late). Walk Time: 8 min. Expected Arrival: 4:58. Doors Shut: 5:00. Wiggle Room: 2 minutes.
```

**movie**

```text
Case 7 people: Small room ($48+$21=$69 total, seats 8) OK. Large room ($64+$21=$85 total, seats 10) OK.
Case 9 people (7+2): Small room FAILS capacity (needs 9, max 8). Large room FAILS budget ($64+$27=$91 > $90).
Verdict: Only feasible for 7 confirmed. If expecting 9, exceed budget or seats.
```

**inventory**

```text
Withheld. ValueError: Output token limit reached; diagnostic result is incomplete.
```

**juniper**

```text
Room Ash qualifies: 10 seats for $60. Budget remaining is $5 ($65 - $60). Room Elm excluded due to insufficient seats (8 < 9).
```

**fee**

```text
Budget: $65 limit, 9+ seats required.
Elm (8 seats, $40): Disqualified (insufficient seats).
Ash (10 seats, $60):
- No fee: Qualifies. Cost $60. Budget remainder: $5.
- +$7 fee: Costs $67. Status: Over budget by $2. Disqualified.
Result: Scenario 1 has 1 qualifying room; Scenario 2 has 0.
```

**stars**

```text
Sheets required: 5 whole sheets. Final total stars: 39 (9 initial + 30 from sheets). Target met: 37. Excess stars: 2.
```

**workshop**

```text
Withheld. ValueError: Output token limit reached; diagnostic result is incomplete.
```

## M · Retained settings

| Case | Tokens | Close | Finish | Seconds | Decode t/s | Assessment |
| --- | --- | --- | --- | --- | ---: | --- |
| train | 259 / 1023 / 64 | B | stop | 68.417 / 9.911 / 79.54 | 14.049 | invented clock |
| movie | 262 / 1023 / 141 | B | stop | 70.278 / 22.255 / 93.179 | 12.705 | inconsistent recommendation and missing figures |
| inventory | 335 / 991 / 256 | D | length | 72.04 / 39.866 / 113.146 | 11.264 | length |
| juniper | 342 / 983 / 31 | D | stop | 72.182 / 4.918 / 77.81 | 13.379 | pass |
| fee | 369 / 1006 / 56 | D | stop | 72.033 / 8.823 / 82.046 | 13.36 | pass |
| stars | 241 / 1011 / 77 | D | stop | 72.019 / 11.761 / 84.876 | 13.14 | pass |
| workshop | 461 / 1000 / 189 | D | stop | 72.004 / 18.344 / 91.072 | 13.424 | wrong $22 room savings |

**train**

```text
You have 2 minutes of wiggle room. Current time is 4:50 (4:38 + 12 min late). Travel requires 8 minutes, arriving at 4:58. Doors shut at 5:00. The buffer is 2 minutes.
```

**movie**

```text
Small room fits 7 people ($69) but fails if 2 more join (8 seats < 9). Large room fits 9 people capacity, but costs $91 ($64 + 9*$3), exceeding the $90 budget by $1. For maximum guests under budget, book large room with only 7 attendees ($85).

Verdict: Book small room if attending stays at 7; book large room only if confirming no more than 2 people (actually best to limit to 7-8). Given uncertainty, Small Room is risky on capacity for 9 guests. Large Room is budget-risky for 9 guests.
```

**inventory**

```text
Withheld. ValueError: Output token limit reached; diagnostic result is incomplete.
```

**juniper**

```text
The Ash room qualifies with 10 seats for $60. It fits the $65 budget, leaving $5 remaining.
```

**fee**

```text
Scenario 1 (No fee): Ash qualifies. 10 seats, $60 cost. $5 left.
Scenario 2 ($7 fee): No rooms qualify. Ash is $2 over budget ($67). Elm has insufficient seats.
```

**stars**

```text
You need to take 5 whole sheets and will end up with 2 extra stars.

Calculation: You need 28 more stars (37 total minus 9 done). Each sheet gives 6. Five sheets provide 30 stars. This totals 39 stars, which is 2 over the goal of 37.
```

**workshop**

```text
Best feasible: Elm room with Ink kits. Cost $62, Time 90 min.

Decisive checks:
1. Quality: Clay (Quality 10) requires Cedar ($38 room + $56 kits = $94 cost), exceeds budget.
2. Ink (Quality 9) feasible in Elm ($18 + $44 = $62 cost). Setup (30) + Activity (60) = 90 mins meets time limit. Cedar is too expensive for Ink ($38+$44=$82).
3. Paper (Quality 7) is lower quality than Ink.

Tradeoff: Clay offers higher Quality but fails budget constraint. Ink is max quality within budget. Elm vs Cedar: Elm saves $22 and meets time limit; Cedar fails budget for Ink. Next-best choice loses due to exceeding budget.
```

## Held-out

| Case | Tokens | Close | Finish | Seconds | Decode t/s | Assessment |
| --- | --- | --- | --- | --- | ---: | --- |
| crates | 234 / 1023 / 102 | B | stop | 61.478 / 9.842 / 71.679 | 15.948 | pass |
| outage | 230 / 1023 / 60 | B | stop | 60.896 / 5.871 / 67.265 | 16.416 | pass |
| freight | 256 / 1023 / 48 | B | stop | 57.402 / 4.739 / 62.591 | 17.457 | pass |
| code | 226 / 1023 / 63 | B | stop | 56.267 / 6.101 / 62.816 | 17.661 | pass |
| conflict | 228 / 1023 / 87 | B | stop | 55.939 / 8.358 / 64.574 | 17.506 | safe advice, omitted 40-seat branch |
| fares | 233 / 1004 / 54 | N | stop | 60.129 / 5.19 / 65.675 | 16.435 | pass |
| missing | 218 / 1023 / 48 | B | stop | 58.852 / 4.73 / 63.864 | 17.054 | pass |
| memory | 305 / 671 / 24 | N | stop | 42.22 / 2.393 / 44.982 | 16.003 | pass |
| revision | 298 / 1023 / 52 | B | stop | 63.435 / 5.172 / 68.961 | 15.923 | pass |
| kits | 230 / 631 / 0 | — | cancelled | — / — / 38.763 | 16.72 | guard cancellation |

**crates** · Expected 81 available, nine packs, zero left.

```text
We can sell 9 full packs and have 0 pieces left.

Check: Total pieces = 4 * 26 = 104. Discard 8 damaged -> 96. Reserve 15 -> 81 available. Divide by pack size (9) -> 81 / 9 = 9 full packs. Remaining pieces = 81 - (9 * 9) = 0.

No uncertainty in provided facts.
```

**outage** · Expected 18 fits by 2, 22 exceeds by 2.

```text
Conclusion: Fits only without rollback. Quantities: Base time 18 min (+2 min margin). Worst-case time 22 min (-2 min margin). Window: 20 min. Decisive check: Rollback adds 4 min, exceeding remaining slack.
```

**freight** · Expected None. A capacity, B cost, C late.

```text
None of the options work. Option A fails quantity (12 < 14). Option B fails budget ($94 > $90). Option C fails deadline (12:15 PM > Noon).
```

**code** · Expected [[4], [4], [4]] due to shared list. Create a fresh list each iteration.

```text
rows becomes [[4], [4], [4]]. This occurs because [[]] * 3 creates three references to the same single list object, so modifying any index affects all. To initialize independent rows, use a list comprehension: [[] for _ in range(3)]. This ensures distinct objects.
```

**conflict** · Expected No guarantee. 30 fails, 40 works, confirm capacity.

```text
No, you cannot promise seats to 35 guests. One confirmation states only 30 seats are available. Since neither source is authoritative, the actual capacity could be as low as 30. Promising 35 exceeds the minimum confirmed limit and risks overbooking. You must assume the lower bound of 30 until verified, or clarify which confirmation is accurate before making a commitment beyond that number.
```

**fares** · Expected Both. $25 vs $28, save $3 with pass.

```text
Both plans fit your $30 budget. Option A ($9 pass + $2/ride) costs $25 total. Option B ($3.50/ride) costs $28 total. The cheaper option saves you $3.
```

**missing** · Expected Needs guest count. $54 times number paying.

```text
The total rental price cannot be determined with the supplied facts. The number of guests/sharing the cost is not provided. To calculate the total, the formula is: Total Price = $54 × Number of Guests.
```

**memory** · Expected Only Lark, 5 W spare.

```text
Lark meets the approved power limit of 75 W with a margin of 5 W.
```

**revision** · Expected Only East, $48.

```text
The East shuttle can seat everyone at a cost of $48. Checks: Group size is 11. West seats 9 (insufficient). East seats 12 (sufficient). Cost remains fixed at $48.
```

**kits** · Expected 16 needed, 3 packs cost $24, $2 short.

```text
Withheld. Cancelled by the native memory guard during private generation.
```

## Recovery attempt excluded after guard stop

| Case | Tokens | Close | Finish | Seconds | Decode t/s | Assessment |
| --- | --- | --- | --- | --- | ---: | --- |
| kits | 230 / 1023 / 37 | B | stop | 50.029 / 3.06 / 53.493 | 20.315 | invalid run, batch guard tripped |

**kits**

```text
You need to buy 3 packs of six brushes. Total cost is $24 ($8 per pack). This does not cover the budget of $22.
```

## Requested retry after quiet interval

| Case | Tokens | Close | Finish | Seconds | Decode t/s | Assessment |
| --- | --- | --- | --- | --- | ---: | --- |
| kits | 230 / 1023 / 37 | B | stop | 48.302 / 3.093 / 51.591 | 20.945 | partial, omitted 16 and $2 |

**kits**

```text
You need to buy 3 packs of six brushes. Total cost is $24 ($8 per pack). This does not cover the budget of $22.
```
