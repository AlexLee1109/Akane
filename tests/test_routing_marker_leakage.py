"""Routing labels are protocol metadata, not public conversation."""
import unittest

from app.ai.conversation.decisions import SpokenReplyBody


class RoutingMarkerTests(unittest.TestCase):
    def test_every_split(self):
        cases = {
            "R. I'm good.": "I'm good.",
            "D. I'll check that.": "I'll check that.",
            "R: Hello": "Hello",
            "D: Hello": "Hello",
            "R\nHello": "Hello",
            "D\r\nHello": "Hello",
            "  R.  Hello": "Hello",
            "Really?": "Really?",
            "Django is useful.": "Django is useful.",
            "R&D": "R&D",
            "R": "R",
            "R.foo": "R.foo",
            "D:drive": "D:drive",
            "I use R. and D. as labels.": "I use R. and D. as labels.",
            "R.": "",
            "D:   ": "",
        }
        for wire, expected in cases.items():
            for i in range(len(wire) + 1):
                with self.subTest(wire=wire, split=i):
                    body = SpokenReplyBody()
                    self.assertEqual(body.feed(wire[:i]) + body.feed(wire[i:]) + body.finish(), expected)
            body = SpokenReplyBody()
            self.assertEqual(''.join(body.feed(c) for c in wire) + body.finish(), expected)

    def test_prefix_never_leaks_while_streaming(self):
        body = SpokenReplyBody()
        for chunk in ("R", ".", " ", " "):
            self.assertEqual(body.feed(chunk), "")
        self.assertTrue(body.received)
        self.assertEqual(body.feed("I'm"), "I'm")
        self.assertEqual(body.feed(" good."), " good.")
        self.assertEqual(body.finish(), "")

    def test_marker_does_not_create_an_action(self):
        body = SpokenReplyBody()
        self.assertEqual(body.feed("D. "), "")
        self.assertEqual(body.feed("No new task."), "No new task.")
        self.assertEqual(body.finish(), "")
        self.assertTrue(body.received)


class InteractionRoutingMarkerTests(unittest.TestCase):
    def run_turn(self, chunks, *, mode='decision', native=True, acknowledge=False):
        from threading import Event
        from types import SimpleNamespace
        from unittest.mock import patch
        from uuid import uuid4
        from app.ai.contracts import InteractionRequest
        from app.ai.conversation.cancellation import CancellationToken
        from app.ai.conversation.interaction import InteractionModel
        from app.ai.conversation.model import PreparedPrompt

        class FixtureModel:
            architecture = 'gemma4'
            spoken_token_grammar = 'fixture-native-grammar' if native else None
            last_metrics = SimpleNamespace(finish_reason='stop', started_monotonic=None)

            def stream(self, prompt, *, cancellation):
                yield from chunks

            stream_spoken = stream

        request = InteractionRequest(uuid4(), uuid4(), 'Fixture request',
                                     control_mode=mode, acknowledge_work=acknowledge)
        interaction = InteractionModel(FixtureModel(), identity='Fixture identity',
                                       decision_protocol='spoken')
        with patch.object(InteractionModel, '_assemble',
                          return_value=(PreparedPrompt((), '', (), 64), ())):
            events = list(interaction.stream(request, cancellation=CancellationToken(request.turn_id, Event())))
        text = ''.join(event.text for event in events if event.kind == 'reply_text_delta')
        return interaction, events[-1], text

    def test_native_direct_reply_history_and_decision_agree(self):
        from app.ai.conversation.decisions import DirectDecision
        interaction, terminal, text = self.run_turn(['R', '.', ' ', "I'm good."])
        self.assertEqual(terminal.kind, 'reply_completed')
        self.assertEqual(text, "I'm good.")
        self.assertEqual(interaction.last_decision, DirectDecision(text))
        self.assertEqual(interaction.recent.entries[-1].text, text)

    def test_fallback_wire_and_final_json_have_clean_text(self):
        from app.ai.conversation.decisions import DirectDecision
        cases = [
            (['R:', ' ', 'D', '.', ' ', 'Hello'], 'decision', False, False),
            (['{"mode":"reply","text":"R.', ' Hello"}'], 'final', True, False),
            (['{"mode":"reply","text":"D.', ' Hello"}'], 'final', True, True),
        ]
        for chunks, mode, native, acknowledge in cases:
            with self.subTest(mode=mode, native=native, acknowledge=acknowledge):
                interaction, terminal, text = self.run_turn(chunks, mode=mode, native=native, acknowledge=acknowledge)
                self.assertEqual(terminal.kind, 'reply_completed')
                self.assertEqual(text, 'Hello')
                self.assertEqual(interaction.last_decision, DirectDecision(text))
                self.assertEqual(interaction.recent.entries[-1].text, text)

    def test_true_native_delegation_stays_private(self):
        from app.ai.conversation.decisions import DelegateDecision
        action = DelegateDecision(None, ('u0',))
        interaction, terminal, text = self.run_turn([action])
        self.assertEqual(terminal.kind, 'reply_delegated')
        self.assertEqual(terminal.decision, action)
        self.assertEqual(text, '')
        self.assertEqual(interaction.recent.entries, ())

    def test_echo_does_not_authorize_a_mixed_native_action(self):
        from app.ai.conversation.decisions import DelegateDecision
        interaction, terminal, text = self.run_turn(['D. ', DelegateDecision(None, ('u0',))])
        self.assertEqual(terminal.kind, 'reply_failed')
        self.assertEqual(text, '')
        self.assertIsNone(interaction.last_decision)

    def test_marker_only_is_not_a_successful_reply(self):
        interaction, terminal, text = self.run_turn(['R', '.'])
        self.assertEqual(terminal.kind, 'reply_failed')
        self.assertEqual(text, '')
        self.assertEqual(interaction.recent.entries[-1].outcome, 'failed')

    def test_plain_mode_is_unmodified(self):
        _, terminal, text = self.run_turn(['R. Kelly'], mode='plain')
        self.assertEqual(terminal.kind, 'reply_completed')
        self.assertEqual(text, 'R. Kelly')


if __name__ == '__main__':
    unittest.main()
