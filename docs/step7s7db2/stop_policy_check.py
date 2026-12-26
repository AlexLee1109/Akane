from types import SimpleNamespace

from app.ai.inference.model import _prefer_likely_end


def test_native_stop_never_changes_the_opening_or_uncertain_continuations():
    steps = []
    _prefer_likely_end(SimpleNamespace(add_custom=steps.append), 37)
    choose, = steps

    def sample(*tokens, selected=0):
        data = [SimpleNamespace(id=key, p=p) for key, p in tokens]
        choices = SimpleNamespace(size=len(data), selected=selected, data=data)
        choose(SimpleNamespace(contents=choices))
        return choices.selected

    assert sample((2, .1), (37, .9)) == 0
    assert sample((2, .1), (37, .9)) == 1
    assert sample((37, .5), (11, .5), selected=1) == 1
    assert sample((11, .1), (37, .3), (4, .6)) == 0
    assert sample((4, .9), (11, .1), selected=1) == 1
    assert sample((4, .9), (37, .1), selected=1) == 1
    assert sample((37, 1.), selected=-1) == -1
    assert sample((37, 1.)) == 0
    assert _prefer_likely_end(object(), 37) is None
