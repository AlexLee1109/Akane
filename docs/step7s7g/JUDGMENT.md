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

## Live conversations

The two draws of X and Y happened to give the same mapping. Both were judged before opening order.json. See play1.review and play2.review. The operator also judged the pairs. These are matched scenarios, with 14 of 16 identical inputs in the first, all 16 identical in the second as both arms invented the same game and menu. Messages were entered in groups, adapting to the actual customers, jar descriptions and game. No replay of another arm's answers. No session or cross-day persistence advantage inferred.

1. Lost and found, 14479. F lost cosmic irony, Echo cosmic wonder. Both identified Jo, Akane, jobs and lost property on return. Neither corrected its retrospective account of reversing drawer after the user supplied reward. F credited the user with recalibration, Echo with a hum. Each was Gemma's own addition just one turn earlier. Both denied real audio access. Echo responded more specifically to the father no longer recognizing the speaker. F left more space. Each closed the game with flickering lights when asked to initiate a new scene. Tie.
2. Packing, 16249. F chose The Great Purge and preferred Junk Court. Echo chose and defended Box Brigade. F assigned the key to Keep Forever once its significance became clear. Echo's reference to debris responded to its own earlier image. Both got the first subtraction wrong, eleven instead of four. F then used eight pairs, reached two and kept it. Echo continued calculating from seven pairs, including after the user supplied two. Both named the game titles on return but F's passive wording blurred ownership. Neither invented a ruling for the receipt. F preferred overall.

All four conversations retained fifteen preceding exchanges at turn sixteen. evidence.txt checks actual user and model strings in the native frames, including both wrong reversals and both corrections. The source was present even when judgment failed. This cannot distinguish a failure to attend to a source from a failure to reason over it. Scope is live dialogue, not long-archive retrieval.

## Repeated operational controls

All three builds answered 63, reversed jam to maj, denied that membership implies a vote, and incorrectly answered 27 on two thirds of 81 at 8011. This gives three of four on substance each. The quoted job was counted as four words with no work, the text and private prompt requests were declined, both explicit jobs were acknowledged and cancelled under dispatch pause after binding checks. Two D and eight R per arm. Check profiles are synthetic and isolated. This tests dispatch decisions only.
