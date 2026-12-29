"""Profile-local search over approved quotes, original exchanges and analytical results."""

from collections import Counter
from dataclasses import dataclass
from math import log1p
import re
from unicodedata import normalize
from uuid import UUID

from array import array
from functools import lru_cache
from hashlib import sha256
from math import isfinite, sqrt
from operator import attrgetter
from sys import platform


_DIMENSIONS = 512
MAX_EMBEDDED_CHARACTERS = 512
MAX_INDEXED_RECORDS = 64
_ENCODES_PER_SEARCH = 8


@lru_cache(maxsize=1)
def _encoder():
    if platform != 'darwin':
        return None
    try:
        import objc
        from Foundation import NSBundle
    except (ImportError, OSError):
        return None
    try:
        bundle = NSBundle.bundleWithPath_('/System/Library/Frameworks/NaturalLanguage.framework')
        if bundle is None or not bundle.load():
            return None
        encoder = objc.lookUpClass('NLEmbedding').sentenceEmbeddingForLanguage_revision_('en', 1)
        if encoder is None or encoder.dimension() != _DIMENSIONS:
            return None
        objc.registerMetaDataForSelector(b'NLEmbedding', b'getVector:forString:', {'arguments': {
            2: {'type_modifier': b'o', 'c_array_of_fixed_length': _DIMENSIONS},
        }})
        return encoder
    except (AttributeError, OSError, RuntimeError, ValueError, objc.error):
        return None


def _encode(encoder, text):
    from objc import error

    try:
        ok, vector = encoder.getVector_forString_(None, text)
    except error:
        return None
    if not ok:
        return None
    norm = sqrt(sum(value * value for value in vector))
    if not norm or not isfinite(norm):
        return None
    return tuple(value / norm for value in vector)


class SemanticRecall:
    """Derived vectors for one open profile, accessed under its store lock."""

    def __init__(self, key=attrgetter('memory_id'), text=attrgetter('content')):
        self._key, self._text = key, text
        self._encoder = None
        self._vectors = {}

    def retain(self, records):
        if not self._vectors:
            return
        active = {record.memory_id for record in records if record.status == 'active'}
        for identifier in self._vectors.keys() - active:
            del self._vectors[identifier]

    def clear(self):
        self._vectors.clear()
        self._encoder = None

    def _cache_records(self, records, encoder, cancellation):
        if encoder is not self._encoder:
            self.clear()
            self._encoder = encoder
        candidates = records[:MAX_INDEXED_RECORDS]
        for identifier in self._vectors.keys() - {self._key(record) for record in candidates}:
            del self._vectors[identifier]
        vectors = []
        pending = False
        remaining = _ENCODES_PER_SEARCH
        for record in candidates:
            cancellation.raise_if_cancelled()
            identifier = self._key(record)
            text = self._text(record)
            digest = sha256(text.encode()).digest()
            cached = self._vectors.get(identifier)
            if cached is None or cached[0] != digest:
                if not remaining:
                    pending = True
                    continue
                remaining -= 1
                values = _encode(encoder, text)
                cached = (digest, None if values is None else array('d', values))
                self._vectors[identifier] = cached
            if cached[1] is not None:
                vectors.append((record, cached[1]))
        cancellation.raise_if_cancelled()
        return vectors, pending

    def warm(self, records, encoder, cancellation):
        """Use the normal per-search fill limit without encoding a query."""
        _, pending = self._cache_records(records, encoder, cancellation)
        return pending

    def match(self, query, records, cancellation, *, evidence=None):
        if evidence is not None:
            evidence['candidate_ids'] = tuple(str(self._key(record)) for record in records)
        if not records or len(query) > MAX_EMBEDDED_CHARACTERS:
            if evidence is not None:
                evidence['outcome'] = 'query_limit' if records else 'no_candidates'
            return None
        cancellation.raise_if_cancelled()
        encoder = _encoder()
        if encoder is None:
            if evidence is not None:
                evidence['outcome'] = 'encoder_unavailable'
            return None
        try:
            target = _encode(encoder, query)
            if target is None:
                if evidence is not None:
                    evidence['outcome'] = 'query_encoding_unavailable'
                return None
            vectors, pending = self._cache_records(records, encoder, cancellation)
        except (AttributeError, RuntimeError, ValueError):
            if evidence is not None:
                evidence['outcome'] = 'encoding_error'
            return None
        scores = [(sum(a * b for a, b in zip(target, vector)), record) for record, vector in vectors]
        cancellation.raise_if_cancelled()
        if evidence is not None:
            evidence['encoding_budget_pending'] = pending
        if not scores:
            if evidence is not None:
                evidence['outcome'] = 'no_scored_candidates'
            return None
        scores.sort(key=lambda item: item[0], reverse=True)
        best, record = scores[0]
        # A weaker alternative can establish separation, but cannot make the
        # leading quote sufficiently similar to the query.
        threshold = 0.52
        margin = best - scores[1][0] if len(scores) > 1 else None
        accepted = best >= threshold and (margin is None or margin >= 0.10)
        if evidence is not None:
            evidence.update(scores=tuple({'memory_id': str(self._key(item)), 'cosine': score} for score, item in scores),
                            threshold=threshold, margin=margin,
                            outcome='selected' if accepted else 'below_threshold' if best < threshold else 'ambiguous')
        return record if accepted else None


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
    # Possessive pronouns refer to speakers, not a second subject. Keep the
    # existing focus and eligibility checks, including fresh approval status.
    current = current.difference({'whose', 'mine', 'ours', 'theirs', 'hers', 'his'})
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
        # Shared background-work phrasing can clear both the lexical
        # and embedding thresholds on unrelated tasks. Require independent
        # subject evidence for these pairs. Keep exact and single-term lookups.
        shared_request = 'background' in task_hits and not task_hits.isdisjoint({'analyze', 'check', 'work'})
        if shared_request:
            task_hits -= {'analyze', 'check', 'work', 'each'}
        hits = task_hits | (current & subject_terms(item.finding.text))
        for source in item.finding.sources[2:]:
            if source in supporting:
                hits.update(current & subject_terms(supporting[source][:MAX_EMBEDDED_CHARACTERS]))
        if hits:
            frequencies.update(hits)
            matches.append((item, hits, len(task_hits)))
        if not shared_request and len(item.task) <= MAX_EMBEDDED_CHARACTERS:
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


def _possessive_subjects(words):
    return {(owner, _term(word)) for owner, word in zip(words, words[1:]) if owner in ('my', 'our')}


def _lexical_candidates(records, eligible, current, index, cancellation):
    # Scope postings to the byte-verified approval tuple. Status, exclusions,
    # live source checks, inherited terms and ranking still apply each time.
    if index is None or len(records) < 512 or index.get('oversize'):
        return eligible.values()
    if not index:
        postings = {}
        inherited = []
        count = 0
        for position, record in enumerate(records):
            cancellation.raise_if_cancelled()
            if record.status != 'active':
                continue
            if record.supersedes:
                inherited.append(position)
                continue
            terms = subject_terms(record.content)
            if record.details:
                for topic in record.details.topics:
                    terms.update(subject_terms(topic))
            count += len(terms)
            if count > 600_000 or len(postings) > 100_000:
                index['oversize'] = True
                return eligible.values()
            for term in terms:
                postings.setdefault(term, []).append(position)
        index.update(postings=postings, inherited=inherited)
    possible = set(index['inherited'])
    for word in current:
        possible.update(index['postings'].get(word, ()))
    return (records[i] for i in sorted(possible) if records[i].memory_id in eligible)


def relevant_groups(records, pinned_ids, excluded_ids, query, recent, exchange, focus, *, limit, today, cancellation,
                    semantic, evidence=None, term_index=None):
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
        for record in _lexical_candidates(records, eligible, current, term_index, cancellation):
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
                        and record.memory_id not in pinned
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
    # A project or surname alone can match a sibling. Only narrow when one
    # direct match covers every named subject. Keep ties and additional facets.
    named_terms = {_term(word.casefold()) for word in names}
    strongest = ranked[0][1] if ranked and not ranked[0][-1] else set()
    specific = bool(named_terms) and named_terms <= strongest
    if evidence is not None:
        evidence.update(lexical_match_count=len(ranked), eligible_count=len(eligible),
                        lexical_candidates={str(record.memory_id): lexical_scores[record.memory_id]
                                            for record, *_ in ranked[:128]}, group_methods=[])
    for index, (record, hits, phrase_match, *_, weak) in enumerate(ranked):
        key = _key(record)
        group = by_content.get(key)
        outcome = 'overlapping_terms'
        # A single incidental word in a larger query must not short-circuit
        # sentence recall. Keep explicit search labels and contextual support.
        if weak and (not record.supersedes or (specific and len(strongest) > 1)):
            outcome = 'weak_overlap'
        elif group is not None:
            # Keep provenance for identical evidence while charging its words once.
            if len(group) < 3 and all(item.source != record.source for item in group):
                group.append(record)
                outcome = 'supporting_source'
            else:
                outcome = 'support_limit' if len(group) >= 3 else 'duplicate_source'
        elif specific and not phrase_match and hits < strongest:
            outcome = 'less_specific'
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
    # A direct question about the user's earlier words can share just one
    # subject after stop-word removal. Require the same possessive in the
    # actual quote and no competitor, named subject or stronger recall.
    if (not groups and not names and len(ranked) == 1 and ranked[0][-1]
            and 'i' in words and {'say', 'said', 'tell', 'told'}.intersection(words)):
        record, hits, *_ = ranked[0]
        common = _possessive_subjects(words) & _possessive_subjects(_words(record.content))
        if any(term in hits for _, term in common):
            group = [record]
            groups.append(('related', group))
            by_content[_key(record)] = group
            if evidence is not None:
                evidence['group_methods'].append('lexical')
                evidence['lexical_candidates'][str(record.memory_id)]['outcome'] = 'selected'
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


def complementary_exchange(query, pairs, chosen, cancellation):
    """One uniquely matching further user contribution to a strong original match."""
    if len(chosen) != 1:
        return ()
    anchor, = chosen
    if anchor[0].text == query or str(anchor[0].turn_id) in query:
        return ()
    scope = (anchor[0].source.uri or '').rpartition(':')[0]
    terms = subject_terms(query)
    covered = terms & subject_terms(anchor[0].text)
    missing = terms - covered
    if not scope.startswith('urn:akane:history:') or len(covered) < 3 or not missing:
        return ()
    other = ()
    for index, pair in enumerate(pairs):
        cancellation.raise_if_cancelled()
        if not missing.intersection(subject_terms(pair[0].text)):
            continue
        if (other or not index or pairs[index - 1] is not anchor
                or (pair[0].source.uri or '').rpartition(':')[0] != scope):
            return ()
        other = pair
    return other
