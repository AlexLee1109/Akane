"""Profile-local search over approved quotes, original exchanges and analytical results."""

from collections import Counter
from dataclasses import dataclass
from math import log1p
import re
from unicodedata import normalize
from uuid import UUID

from .semantic import MAX_EMBEDDED_CHARACTERS, MAX_INDEXED_RECORDS


_STOP_TERMS = frozenset("""
a about again all am an and any are as at be been but by can could do does for from
had has have here how i if in is it its just like looking may me my need new of on one or our out
please really said say she should some something still than that the their them then
there these those they think this time to too up use very was we were what when where
why tell want which who will with would yes you your
hello hey hi good morning evening afternoon thanks thank though now today tomorrow yesterday
re ve ll don didn doesn isn wasn shouldn won
""".split())
_WORD = re.compile(r'[^\W_]+', re.UNICODE)
_DEMONSTRATIVES = frozenset(('that', 'this', 'those', 'these'))
_REFERENCES = _DEMONSTRATIVES | {'it', 'its', 'they', 'them', 'there', 'same'}


@dataclass(frozen=True, slots=True)
class RecallFocus:
    turn_id: UUID
    memory_id: UUID
    remaining: int


def _words(text):
    return _WORD.findall(normalize('NFKC', text).casefold())


def _term(word):
    if len(word) > 4 and word.endswith(('ies', 'ied')):
        return word[:-3] + 'y'
    if len(word) > 5 and word.endswith(('ing', 'ed')):
        stem = word[:-3] if word.endswith('ing') else word[:-2]
        if stem[-1] == stem[-2] and (stem[-1] in 'bdgmnprt' or (len(stem) > 4 and stem.endswith('ll'))):
            stem = stem[:-1]
        return stem
    if len(word) > 4 and word.endswith(('xes', 'ches', 'shes', 'sses', 'zzes')):
        return word[:-2]
    if len(word) > 3 and word.endswith('s') and not word.endswith(('ss', 'us', 'is')):
        return word[:-1]
    return word


def _terms(words):
    return tuple(stem for word in words if len(word) >= 2 and word not in _STOP_TERMS
                 and (stem := _term(word)) not in _STOP_TERMS)


def _continues(words, current, exchange):
    if not words or len(words) > 16:
        return False
    refers_back = bool(_REFERENCES.intersection(words))
    if refers_back and (not current or len(current) == 1 and _DEMONSTRATIVES.intersection(words)):
        return True
    if not current:
        return False
    previous = {term for entry in exchange for term in _terms(_words(entry.text))}
    return (refers_back and bool(current & previous)
            or words[0] == 'the' and len(words) > 1 and _term(words[1]) in previous)


def subject_terms(text):
    return set(_terms(_words(text)))


def related_exchanges(query, exchanges, *, historical=False, cancellation=None):
    """Select up to two whole exchanges, strongest first, breaking ties by recency."""
    words = _words(query)
    terms = set(_terms(words))
    if historical and len(terms) < 2:
        return ()
    ranked = []
    for age, exchange in enumerate(reversed(exchanges)):
        if cancellation is not None:
            cancellation.raise_if_cancelled()
        user_hits = terms & subject_terms(exchange[0].text)
        # A passing mention is insufficient to reopen an older exchange.
        if len(user_hits) < 2 and (historical or age >= 4):
            continue
        hits = user_hits | (terms & subject_terms(exchange[-1].text))
        if hits:
            ranked.append((len(user_hits), len(hits), -age, exchange))
    if ranked:
        return tuple(row[-1] for row in sorted(ranked, reverse=True)[:2])
    if not historical and exchanges:
        if (len(exchanges) >= 2 and len(terms) <= 3 and {'those', 'these', 'they', 'them'}.intersection(words)
                and subject_terms(exchanges[-1][0].text) & subject_terms(exchanges[-2][0].text)):
            return exchanges[-2:][::-1]
        if _continues(words, terms, exchanges[-1]):
            return (exchanges[-1],)
    return ()


def prior_exchanges(query, pairs, semantic, cancellation):
    """Historical recall has no adjacent-turn fallback across conversation boundaries."""
    exact = [pair for pair in reversed(pairs) if pair[0].text == query or str(pair[0].turn_id) in query]
    if exact:
        return exact[:1]
    ranked = related_exchanges(query, pairs, historical=True, cancellation=cancellation)
    if ranked or len(subject_terms(query)) < 2:
        return ranked
    candidates = {}
    for pair in reversed(pairs):
        if len(pair[0].text) <= MAX_EMBEDDED_CHARACTERS:
            candidates.setdefault(pair[0].text, pair)
    match = semantic.match(query, tuple(candidates.values()), cancellation)
    return (match,) if match else ()


def _relevance(hits, frequencies, count):
    return sum(log1p(count / frequencies[term]) for term in sorted(hits))


def relevant_analysis(query, findings, semantic, cancellation, recent, supporting):
    """Prefer the specific task or conclusion. Abstain on weak or ambiguous similarity."""
    current = subject_terms(query)
    frequencies = Counter()
    matches = []
    candidates = {}
    for item in reversed(findings):
        cancellation.raise_if_cancelled()
        if str(item.task_id) in query or item.task == query:
            return item
        task_hits = current & subject_terms(item.task)
        hits = task_hits | (current & subject_terms(item.finding.text))
        for source in item.finding.sources[2:]:
            if source in supporting:
                hits.update(current & subject_terms(supporting[source][:MAX_EMBEDDED_CHARACTERS]))
        if hits:
            frequencies.update(hits)
            matches.append((item, hits, len(task_hits)))
        if len(item.task) <= MAX_EMBEDDED_CHARACTERS:
            candidates.setdefault(item.task, item)
    if matches:
        item, hits, _ = max(matches, key=lambda m: (_relevance(m[1], frequencies, len(findings)), m[2]))
        if len(hits) >= 2 or (len(current) == 1 and frequencies[next(iter(hits))] == 1):
            return item
    if recent and recent[-1].source.uri and _continues(_words(query), current, recent[-2:]):
        for item in reversed(findings):
            if not item.origin and recent[-1].source.uri == f'urn:akane:task:{item.task_id}':
                return item
    if len(current) >= 2:
        return semantic.match(query, tuple(candidates.values()), cancellation)
    return None


def _key(record):
    details = record.details
    return (record.content, details.kind, details.framing, details.event_date, details.relationship) if details else (
        record.content, None, None, None, None,
    )


def semantic_candidates(records):
    # Duplicate evidence should not count as competing candidates.
    active = (record for record in records if record.status == 'active'
              and len(record.content) <= MAX_EMBEDDED_CHARACTERS)
    newest = sorted(active, key=lambda r: (r.approval.approved_at, str(r.memory_id)), reverse=True)
    distinct = {}
    for record in newest:
        distinct.setdefault(_key(record), record)
        if len(distinct) == MAX_INDEXED_RECORDS:
            break
    return tuple(distinct.values())


def relevant_groups(records, pinned_ids, excluded_ids, query, recent, exchange, focus, *, limit, today, cancellation,
                    semantic, evidence=None):
    """Rank direct evidence, then a short reference to the last supplied quote, then a pin."""
    active = {record.memory_id: record for record in records if record.status == 'active'}
    pinned = set(pinned_ids)
    excluded = set(excluded_ids)
    eligible = {identifier: record for identifier, record in active.items() if identifier not in excluded}
    words = _words(query)
    ordered_terms = _terms(words)
    current = set(ordered_terms)
    # A shared proper name or acronym can identify a project on its own.
    names = {word for index, word in enumerate(_WORD.findall(normalize('NFKC', query)))
             if (word.isupper() or index and word.istitle()) and _term(word.casefold()) in current}
    current_phrase = ' ' + ' '.join(ordered_terms) + ' '

    nearby = set()
    for turn in recent:
        terms = set(_terms(_words(turn.text)))
        if current & terms:
            nearby.update(terms - current)

    frequencies = Counter()
    matches = []
    lexical_scores = {} if evidence is not None else None
    if current:
        # A short replacement may omit the subject. Use validated ancestors
        # as search keys only, never as quotes or supporting provenance.
        ancestors = {r.memory_id: r for r in records if r.status == 'superseded' and r.memory_id not in excluded}
        for record in eligible.values():
            cancellation.raise_if_cancelled()
            phrases = [_terms(_words(topic)) for topic in record.details.topics] if record.details else []
            topics = {term for phrase in phrases for term in phrase}
            quote_terms = subject_terms(record.content)
            terms = topics | quote_terms
            prior = ancestors.get(record.supersedes)
            while prior is not None:
                cancellation.raise_if_cancelled()
                terms.update(subject_terms(prior.content))
                prior = ancestors.get(prior.supersedes)
            hits = current & terms
            if hits:
                frequencies.update(hits)
                phrase_match = max((len(phrase) for phrase in phrases if len(phrase) > 1
                                    and ' ' + ' '.join(phrase) + ' ' in current_phrase), default=0)
                weak = (len(current) >= 3 and len(hits) == 1 and not (terms & nearby or hits & topics)
                        and not record.supersedes and record.memory_id not in pinned
                        and not names.intersection(_WORD.findall(normalize('NFKC', record.content)))
                        and max(len(query), len(record.content)) <= MAX_EMBEDDED_CHARACTERS)
                matches.append((record, hits, phrase_match, len(quote_terms & current), len(terms & nearby), weak))

    def score(item):
        record, hits, phrase_match, quote_matches, recent_matches, _ = item
        event = record.details.event_date if record.details else None
        temporal = -abs((event - today).days) if event else float('-inf')
        relevance = _relevance(hits, frequencies, len(eligible))
        if lexical_scores is not None:
            lexical_scores[record.memory_id] = {'matched_terms': len(hits), 'phrase_match': phrase_match,
                                                'weighted_relevance': relevance, 'quote_matches': quote_matches,
                                                'recent_matches': recent_matches, 'pinned': record.memory_id in pinned}
        return (phrase_match, relevance, quote_matches, recent_matches, record.memory_id in pinned,
                temporal, record.source.turn_created_at, str(record.memory_id))

    groups = []
    by_content = {}
    used_terms = set()
    ranked = sorted(matches, key=score, reverse=True)
    if evidence is not None:
        evidence.update(lexical_match_count=len(ranked), eligible_count=len(eligible),
                        lexical_candidates={str(record.memory_id): lexical_scores[record.memory_id]
                                            for record, *_ in ranked[:128]}, group_methods=[])
    for index, (record, hits, *_, weak) in enumerate(ranked):
        key = _key(record)
        group = by_content.get(key)
        outcome = 'overlapping_terms'
        # A single incidental word in a larger query must not short-circuit
        # sentence recall. Keep explicit search labels and contextual support.
        if weak:
            outcome = 'weak_overlap'
        elif group is not None:
            # Keep provenance for identical evidence while charging its words once.
            if len(group) < 3 and all(item.source != record.source for item in group):
                group.append(record)
                outcome = 'supporting_source'
            else:
                outcome = 'support_limit' if len(group) >= 3 else 'duplicate_source'
        elif len(groups) < limit and (len(hits) > 1 or not hits <= used_terms):
            group = [record]
            by_content[key] = group
            groups.append(('related', group))
            used_terms.update(hits)
            outcome = 'selected'
            if evidence is not None:
                evidence['group_methods'].append('lexical')
        elif len(groups) >= limit:
            outcome = 'selection_limit'
        if evidence is not None and index < 128:
            evidence['lexical_candidates'][str(record.memory_id)]['outcome'] = outcome
    if not groups and focus and focus.memory_id in eligible and _continues(words, current, exchange):
        record = eligible[focus.memory_id]
        groups.append(('followup', [record]))
        by_content[_key(record)] = [record]
        if evidence is not None:
            evidence['group_methods'].append('followup')
    if not groups and len(current) >= 3:
        candidates = semantic_candidates(eligible.values())
        if evidence is None:
            match = semantic.match(query, candidates, cancellation)
        else:
            evidence['semantic'] = {}
            match = semantic.match(query, candidates, cancellation, evidence=evidence['semantic'])
        if match is not None:
            group = [match]
            by_content[_key(match)] = group
            groups.append(('related', group))
            if evidence is not None:
                evidence['group_methods'].append('semantic')
    if len(groups) < limit:
        # A pin still supplies explicitly selected evidence. An unmatched one
        # never displaces a relevant quote or opens a follow-up chain.
        for identifier in pinned_ids:
            record = active[identifier]
            if _key(record) not in by_content:
                groups.append(('pinned', [record]))
                if evidence is not None:
                    evidence['group_methods'].append('pin')
                break
    return groups
