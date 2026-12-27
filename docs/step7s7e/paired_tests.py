"""Historical scope and ambiguity constraints on the second selected exchange."""
from types import SimpleNamespace
from unittest.mock import Mock

from app.ai.memory.retrieval import prior_exchanges


def pair(text, session='s', answer='Fine.'):
    def entry(value):
        return SimpleNamespace(turn_id="fixture", text=value, source=SimpleNamespace(uri=f'urn:akane:history:p:{session}:digest'))
    return (entry(text), entry(answer))


def matches(*pairs, query='River otter pottery festival and poster'):
    return prior_exchanges(query, list(pairs), Mock(), Mock())


def test_complement_needs_unique_contribution_from_user_in_same_archive():
    anchor = pair('River otter pottery')
    detail = pair('I drew the poster.')
    assert matches(anchor, detail) == (anchor, detail)
    assert matches(anchor, pair('The poster', 'elsewhere')) == (anchor,)
    assert matches(anchor, pair('My idea', answer='The poster')) == (anchor,)
    assert matches(anchor, pair('More pottery')) == (anchor,)
    assert matches(anchor, detail, pair('Another poster')) == (anchor,)
    assert matches(anchor, pair('Nope'), detail) == (anchor,)
    assert matches(anchor, detail, query='River otter poster') == (anchor,)


def test_direct_pairs_and_exact_match_still_take_precedence():
    anchor = pair('River otter pottery')
    detail = pair('I drew the poster.')
    other = pair('Pottery festival')
    assert matches(anchor, detail, other) == (anchor, other)
    assert matches(anchor, detail, query=anchor[0].text) == [anchor]
