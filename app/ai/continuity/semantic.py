"""Bounded local sentence similarity for contextual recall on macOS."""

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
