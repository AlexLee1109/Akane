"""Transactional L1 context admission; rendering and provenance stay with the caller."""
from dataclasses import dataclass, replace

@dataclass(frozen=True, slots=True)
class Selection:
    dialogue: tuple = ()
    summary: tuple = ()
    segments: tuple = ()

class ContextPlanner:
    def __init__(self, render, capacity, history, protected, memory_budget, summary_budget):
        self.render = render
        self.capacity = capacity
        self.history = tuple(history)
        self.memory_budget = memory_budget
        self.summary_budget = summary_budget
        turns = tuple(dict.fromkeys(e.turn_id for e in history))
        self.protected = frozenset(turns[-protected:] if protected else ())
        self.selection = Selection(tuple(e for e in history if e.turn_id in self.protected))
        self.quotes = ()
        self.prompt = render(self.selection)

    def fits(self, prompt):
        return len(prompt.tokens) + prompt.max_tokens <= self.capacity

    def admit(self, selection=None, quotes=None):
        selection = self.selection if selection is None else selection
        quotes = self.quotes if quotes is None else quotes
        candidate = self.render(selection, quotes)
        if not self.fits(candidate):
            return False, 'context_budget', candidate
        if quotes:
            bare = self.render(selection)
            if len(candidate.tokens)-len(bare.tokens) > self.memory_budget:
                return False, 'memory_budget', candidate
        if selection.summary or selection.segments:
            bare = self.render(replace(selection, summary=(), segments=()), quotes)
            if len(candidate.tokens)-len(bare.tokens) > self.summary_budget:
                return False, 'segment_budget', candidate
        self.selection, self.quotes, self.prompt = selection, quotes, candidate
        return True, 'included', candidate

    def add_turn(self, turn):
        ids = {e.turn_id for e in self.selection.dialogue} | {turn}
        return self.admit(replace(self.selection, dialogue=tuple(e for e in self.history if e.turn_id in ids)))
