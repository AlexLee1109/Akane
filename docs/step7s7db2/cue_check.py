from dataclasses import replace
import pytest
import test_native


def test_private_cue():
    for samples, expected in [
        ([80,82,90,91,85,83], ['D:']),
        ([80,82,90,85], None),
        ([80,82,90], None),
        ([81,83], [test_native.DelegateDecision(None, ('u0',))]),
    ]:
        case = test_native.NativeAdapterTests()
        case.setUp()
        try:
            case.native._speaker = (90,91)
            backend, prompt = case.token_route(samples)
            output = case.native.stream_spoken(replace(prompt,max_tokens=9), cancellation=case.token)
            if expected is None:
                with pytest.raises(ValueError, match='speaker cue'):
                    next(output)
            else:
                assert list(output)==expected
            assert backend.release_count == int(samples[0]==80 and expected is not None)
            assert backend.released
            assert not backend.injected
        finally:
            case.doCleanups()
