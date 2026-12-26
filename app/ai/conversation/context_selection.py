"""Transactional L1 context admission; rendering and provenance stay with the caller."""
from dataclasses import dataclass, replace

@dataclass(frozen=True, slots=True)
class Selection:
    dialogue: tuple = ()
    summary: tuple = ()
    segments: tuple = ()

class ContextPlanner:
    def __init__(self, render, capacity, history, protected, memory_budget, summary_budget, *,
                 fitted_history=None):
        self.render = render
        self.capacity = capacity
        self.history = tuple(history)
        self.memory_budget = memory_budget
        self.summary_budget = summary_budget
        turns = tuple(dict.fromkeys(e.turn_id for e in history))
        self.protected = frozenset(turns[-protected:] if protected else ())
        self.selection = Selection(tuple(e for e in history if e.turn_id in self.protected))
        self.quotes = ()
        if fitted_history is None:
            self.prompt = render(self.selection)
        else:
            if not self.fits(fitted_history):
                raise ValueError("Initial history exceeds context capacity.")
            self.selection = Selection(self.history)
            self.prompt = fitted_history

        # The unquoted cost belongs to this exact selection. Quote-only
        # proposals share it, even after an intervening rejection.
        self.bare_tokens = len(self.prompt.tokens)

    def fits(self, prompt):
        return len(prompt.tokens) + prompt.max_tokens <= self.capacity

    def admit(self, selection=None, quotes=None):
        selection = self.selection if selection is None else selection
        quotes = self.quotes if quotes is None else quotes
        candidate = self.render(selection, quotes)
        if not self.fits(candidate):
            return False, 'context_budget', candidate
        bare_tokens = len(candidate.tokens)
        if quotes:
            bare_tokens = self.bare_tokens if selection is self.selection else len(self.render(selection).tokens)
            if len(candidate.tokens) - bare_tokens > self.memory_budget:
                return False, 'memory_budget', candidate
        if selection.summary or selection.segments:
            bare = self.render(replace(selection, summary=(), segments=()), quotes)
            if len(candidate.tokens)-len(bare.tokens) > self.summary_budget:
                return False, 'segment_budget', candidate
        self.selection, self.quotes, self.prompt = selection, quotes, candidate
        self.bare_tokens = bare_tokens
        return True, 'included', candidate

    def add_turn(self, turn):
        ids = {e.turn_id for e in self.selection.dialogue} | {turn}
        return self.admit(replace(self.selection, dialogue=tuple(e for e in self.history if e.turn_id in ids)))
