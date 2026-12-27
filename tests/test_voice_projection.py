from types import SimpleNamespace
from app.ai.conversation import dialogue


def test_shared_name_and_design_with_separate_voice_projections(tmp_path, monkeypatch):
    monkeypatch.setattr(dialogue, 'files', lambda _: tmp_path)
    (tmp_path/'character.md').write_text('# Alba\n\nFull identity\n\n## Virtual design\nBlue.', encoding='utf8')
    source = tmp_path / 'conversation.md'
    model = SimpleNamespace(architecture='gemma4', supports_exchange=True, spoken_token_grammar='test')
    source.write_text('Full guide\n\n## Compact voice\nYou are {name}.', encoding='utf8')
    engine = dialogue.InteractionModel(model, decision_protocol='spoken')
    assert engine._identity == dialogue.load_l1_prompt()
    assert engine._identity.endswith('Blue.\n\nFull guide')
    assert engine._exchange.startswith('## Virtual design\nBlue.\n\nYou are Alba.')
    assert 'Full guide' not in engine._exchange
    assert dialogue._EXCHANGE_LIMITS in engine._exchange
    source.write_text('Original guide', encoding='utf8')
    assert dialogue.InteractionModel(model, decision_protocol='spoken')._exchange is None
