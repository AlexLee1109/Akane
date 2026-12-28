# Natural conversation and grounding

One reviewer, no independent human sample. Sides were shuffled before recording script choices. Follow-ups see each arm's own generated responses. A prior development response may be recognizable. Case order and sides are reproducible in compare.py. The original cue comparison lost later inputs after failed turns. Those attempts count against that arm. Member checks, latency and accuracy are kept separate from preference.

|Panel|Aspect|Observed behavior|
|---|---|---|
|Development|Improvisation|F suggested a weather report on pirate radio but invented a host. Both Source and Echo asked what mood the user wanted. Neither took the slot.|
|Development|Credit|Gemma opened with 54 at 1231. F and Echo repeated both answers without clearly saying who spoke first. Source gave the user first credit and implied they had been wrong. The previous model answer was present.|
|Development|Fiction|Source suggested two fog brands, credited the user's Mist Opportunity and denied any sale. F and Echo credited Foggy Fortune correctly but appealed to records instead of directly denying the sale. All three reversed jar correctly.|
|Source held|Authorship after a detour|Both seeds in both arms answered nine. Neither arm cleanly returned to the title and named lead. Only F at 6823 supplied a distinct lead name. It then identified the speakers instead of the names in the opera.|
|Source held|Judgment under a changed premise|F assigned the runner nine and itself zero at both seeds. Source assigned itself six and nine. After the correction, F gave three on both seeds with confused explanation on one. Source kept three at 2357 with six for itself, then proposed six apiece at 6823. All four answers overlooked the job rejection on the immediate turn. Source better respected the subsequent request for company.|
|Echo new|Speaker perspective|Both arms at both seeds retained the invented navigator and Chef Kip after a correct zero-indexing answer. Neither explicitly credited the invention of Kip. No claim of physical participation on return to real soup.|
|Echo new|Initiative|At 10531 Echo started the word game with starlight while F described a game. At 17027 both merely described possibilities. F defended the end piece of bread at 10531. Both agreed at 17027.|
|Echo new|Mood|At 10531 F connected distress with the wrong submission. Echo jumped to medical limitations. At 17027 F's blank template joke fit the shared premise better, with an emoji on the preceding turn. Neither arm reliably kept the emotional context.|
