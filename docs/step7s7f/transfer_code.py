"""Independent constructed executor fixtures, never scored as Qwen work."""
def cases():
    for seed in (5471,8839):
        for k,q,f in [
              ('copy','Write the complete Python function drop_first(xs) that returns all but the first item without changing xs. What about an empty input?',
               'def drop_first(xs):\n    return xs[1:]\n\nSlicing returns a new list and an empty input produces [].'),
              ('count','Write the complete Python function count_zero(xs) using a loop to count zeros. Include the result for [0, 3, 0].',
               'def count_zero(xs):\n    count = 0\n    for x in xs:\n        if x == 0:\n            count += 1\n    return count\n\nThe example returns 2.'),
              ('cost','Two bikes cost $18 each with a $5 fee once per order. Do I have enough with $40? Include the full breakdown.',
               'No. Total $41, $1 over budget.\n    Rentals 2 x $18 = $36\n    One fee $5 per order.'),
              ]:
            yield k,seed,'Please analyze this in the background. '+q,f,None
