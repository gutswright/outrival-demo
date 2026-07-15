import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from main import (
    BOT_A,
    BOT_B,
    ConversationBot,
    TurnCoordinator,
    participant_user_id,
)


def make_bot(settings):
    return ConversationBot(
        settings=settings,
        context=MagicMock(),
        worker=AsyncMock(),
    )


class TurnCoordinatorTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.coordinator = TurnCoordinator("https://room.test?t=token")
        self.bot_a = make_bot(BOT_A)
        self.bot_b = make_bot(BOT_B)
        self.coordinator.add_bot(self.bot_a)
        self.coordinator.add_bot(self.bot_b)

    async def start_conversation(self):
        await self.coordinator.bot_joined(BOT_A.participant_id)
        with patch("builtins.print"):
            await self.coordinator.bot_joined(BOT_B.participant_id)
        await self.coordinator.listener_joined()

    async def test_bot_a_waits_for_listener_after_both_bots_join(self):
        await self.coordinator.bot_joined(BOT_A.participant_id)
        self.bot_a.worker.queue_frame.assert_not_awaited()

        with patch("builtins.print") as print_mock:
            await self.coordinator.bot_joined(BOT_B.participant_id)

        self.assertFalse(self.coordinator.started.is_set())
        self.bot_a.worker.queue_frame.assert_not_awaited()
        print_mock.assert_called_once()

        await self.coordinator.listener_joined()

        self.assertEqual(self.coordinator.talking, BOT_A.participant_id)
        self.assertTrue(self.coordinator.started.is_set())
        self.assertTrue(self.bot_a.turn_open)
        self.bot_a.worker.queue_frame.assert_awaited_once()

    async def test_turn_changes_only_after_text_and_audio_are_finished(self):
        await self.start_conversation()

        await self.coordinator.assistant_response_finished(
            BOT_A.participant_id,
            "AI can simplify repetitive planning.",
        )
        self.assertEqual(self.coordinator.talking, BOT_A.participant_id)
        self.bot_b.worker.queue_frame.assert_not_awaited()

        await self.coordinator.bot_stopped_speaking(BOT_A.participant_id)

        self.assertEqual(self.coordinator.talking, BOT_B.participant_id)
        self.assertTrue(self.bot_b.turn_open)
        self.bot_b.context.add_messages.assert_called_once_with(
            [{
                "role": "user",
                "content": "Bot A said: AI can simplify repetitive planning.",
            }]
        )
        self.bot_b.worker.queue_frame.assert_awaited_once()

    async def test_event_order_does_not_change_handoff(self):
        await self.start_conversation()

        await self.coordinator.bot_stopped_speaking(BOT_A.participant_id)
        self.bot_b.worker.queue_frame.assert_not_awaited()

        await self.coordinator.assistant_response_finished(
            BOT_A.participant_id,
            "What tradeoffs should we consider?",
        )

        self.assertEqual(self.coordinator.talking, BOT_B.participant_id)
        self.bot_b.worker.queue_frame.assert_awaited_once()

    async def test_stop_drains_both_workers(self):
        await self.coordinator.stop()

        self.bot_a.worker.stop_when_done.assert_awaited_once()
        self.bot_b.worker.stop_when_done.assert_awaited_once()

    async def test_stop_prevents_another_turn_from_starting(self):
        await self.start_conversation()
        await self.coordinator.stop()

        await self.coordinator.assistant_response_finished(
            BOT_A.participant_id,
            "This response should not be handed off.",
        )
        await self.coordinator.bot_stopped_speaking(BOT_A.participant_id)

        self.bot_b.worker.queue_frame.assert_not_awaited()

    async def test_goodbye_sequence_finishes_both_workers(self):
        await self.start_conversation()
        self.bot_a.context.reset_mock()
        self.bot_a.worker.queue_frame.reset_mock()

        await self.coordinator.request_goodbye()
        await self.coordinator.assistant_response_finished(
            BOT_A.participant_id,
            "AI could give people more time for creative work.",
        )
        await self.coordinator.bot_stopped_speaking(BOT_A.participant_id)

        self.assertEqual(self.coordinator.talking, BOT_B.participant_id)
        self.bot_b.context.add_messages.assert_called_once_with([
            {
                "role": "user",
                "content": "Bot A said: AI could give people more time for creative work.",
            },
            {
                "role": "developer",
                "content": (
                    "Briefly comment on Bot A's final point, then say goodbye to "
                    "Bot A. Do not introduce a new topic."
                ),
            },
        ])

        await self.coordinator.assistant_response_finished(
            BOT_B.participant_id,
            "That benefit matters if it is shared fairly. Goodbye, Bot A.",
        )
        await self.coordinator.bot_stopped_speaking(BOT_B.participant_id)

        self.assertEqual(self.coordinator.talking, BOT_A.participant_id)
        self.bot_a.context.add_messages.assert_called_once_with([
            {
                "role": "user",
                "content": (
                    "Bot B said: That benefit matters if it is shared fairly. "
                    "Goodbye, Bot A."
                ),
            },
            {
                "role": "developer",
                "content": (
                    "Reply to Bot B's goodbye with one brief farewell. "
                    "Do not introduce a new topic."
                ),
            },
        ])

        await self.coordinator.assistant_response_finished(
            BOT_A.participant_id,
            "Farewell, Bot B.",
        )
        await self.coordinator.bot_stopped_speaking(BOT_A.participant_id)

        self.bot_a.worker.stop_when_done.assert_awaited_once()
        self.bot_b.worker.stop_when_done.assert_awaited_once()


class SettingsTests(unittest.TestCase):
    def test_bots_have_distinct_daily_identities(self):
        self.assertNotEqual(BOT_A.participant_id, BOT_B.participant_id)
        self.assertNotEqual(BOT_A.voice, BOT_B.voice)

    def test_conversation_starts_with_bot_a(self):
        coordinator = TurnCoordinator("https://room.test")
        self.assertEqual(coordinator.talking, BOT_A.participant_id)

    def test_daily_participant_user_id_is_read_from_event_info(self):
        participant = {"id": "session-id", "info": {"userId": "listener"}}
        self.assertEqual(participant_user_id(participant), "listener")


if __name__ == "__main__":
    unittest.main()
