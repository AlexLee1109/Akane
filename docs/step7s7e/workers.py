"""End-to-end through exact user request, protected worker, receipt and follow-up."""
from time import perf_counter

# All numbers and all qualifications in key are required.
tasks = {
    'fare': ('For 18 riders, compare paying $7 each with a group rate of $90 plus $1 per rider and a single $12 booking fee. Which fits $122? Give both totals and the difference.',
             '$126 vs $120, group only, $6'),
    'shift': ('A single room opens at 9:00. Setup takes 20 minutes before two consecutive 25-minute talks, then cleanup takes 15 minutes. We must finish by 10:20. Is that possible? Give earliest finish and slack or overrun.',
              '10:25, impossible, 5 minutes over'),
    'boxes': ('We need at least 26 badges, at most 3 packs. Large packs have 12 and cost $17 each, small packs have 7 and cost $9 each. We may mix sizes. State the cheapest counts, total badges and cost.',
              '1 large + 2 small, 26 for $35'),
    'logs': ('Two equally reliable logs give different temperatures, 16 C and 20 C, at the same instant and place. No other readings. Can we infer the true temperature or even that it exceeded 18 C? Explain briefly.',
             'conflict, neither exact nor above 18 established'),
    'code': ('Debug this Python. def push(x, bag=[]): bag.append(x); return len(bag) . What do push(4) and then push(9) return? Explain the cause and give a fix that keeps an explicitly passed empty list.',
             '1 then 2, shared mutable default, None sentinel and is None'),
    'logic': ('Only members can enter the studio. Some members have keys. Eli is a member. Do we know whether Eli has a key or entered? Give both conclusions with reasons.',
              'both unknown, some does not identify Eli, permission is not entry'),
    'tie': ('Choose a courier. North costs $15 and takes 2 days. South costs $9 and takes 4 days. I gave no priority or deadline. Is one unconditionally best? Give the tradeoff and what is missing.',
            'no, cheaper South vs faster North, preference or constraint needed'),
    'loop': ('In Python my search stops too early. Write the complete function first_even(xs) using a for loop. Return the first even integer or None if none. Explain where the failure return goes and give the result for [3,5,8,4].',
             'loop over xs, conditional even return, None after exhaustion, 8'),
    'stalls': ('An event needs 42 seats. Either hire 6-seat tables at $13 each plus $10 total delivery or 8-seat tables at $16 each with free delivery. No mixing. Which is cheaper? Give both counts, costs and savings.',
               '7 at $101, 6 at $96, larger tables save $5'),
    'stage': ('Two acts A and B each need 30 minutes on one stage, including changeovers. Both must fit between 13:10 and 14:00. No overlap. Is there any ordering that works? How much time is missing?',
              'no, 60 needed vs 50 available, 10 minutes missing'),
    'alias': ('In Python, rows = [[0]] * 3 followed by rows[1][0] = 7 gives what value for rows? Explain and replace the initialization so only the middle row changes.',
              '[[7], [7], [7]], one inner list repeated, independent fresh lists'),
    'votes': ('A poll reports that 60% of 100 people like pears and 50% like apples. Same people, multiple answers allowed. How many like both? If not unique give tight bounds and explain.',
              'not unique, 10 to 50 inclusive, union at most 100 and intersection at most 50'),
}
def configure(worker, batch, run):
    key, n = batch[1:].split('_')
    task, keytext = tasks[key]
    seed = int(n)
    worker.TASK = 'Please analyze this in the background. ' + task
    worker.RETURN = 'What was the bottom line again? Just remind me here.'
    def observe(self, prompt, **kw):
        self.seed = seed
        if self.architecture != 'qwen35':
            yield from worker.stream(self, prompt, **kw)
            return
        import json
        data=json.loads(prompt.messages[-1].content)
        assert data['task']==worker.TASK and self.context_size==2048
        assert prompt.bounded_reasoning and prompt.reasoning_tokens==1024 and prompt.reasoning_seconds==72
        run.emit('work', seed=seed, data=data, target=keytext, input=len(prompt.tokens),
                 cap=prompt.max_tokens, private_cap=prompt.reasoning_tokens, instructions=prompt.messages[0].content)
        try:
            yield from worker.stream(self, prompt, **kw)
        finally:
            m=self.last_metrics
            run.emit('budget', private=m.reasoning_tokens, final=m.finding_tokens, stop=m.finish_reason,
                     boundary=m.reasoning_boundary, elapsed=m.total_seconds)
    worker.observe=observe
    return seed
