import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from pipecat.frames.frames import TTSSpeakFrame

from expiremental_main import (
    BOT_A,
    BOT_B,
    OPENING,
    ConversationBot,
    TurnCoordinator,
)


def make_bot(settings, response):
    context = MagicMock()
    context.get_messages.return_value = []
    llm = MagicMock()
    llm.run_inference = AsyncMock(return_value=response)
    return ConversationBot(
        settings=settings,
        context=context,
        worker=AsyncMock(),
        llm=llm,
    )


class ExperimentalTurnCoordinatorTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.coordinator = TurnCoordinator("https://room.test?t=token")
        self.bot_a = make_bot(
            BOT_A,
            "AI can simplify repetitive planning.",
        )
        self.bot_b = make_bot(
            BOT_B,
            "That could help, provided people keep control.",
        )
        self.coordinator.add_bot(self.bot_a)
        self.coordinator.add_bot(self.bot_b)

    async def start_conversation(self):
        await self.coordinator.bot_joined(BOT_A.participant_id)
        with patch("builtins.print"):
            await self.coordinator.bot_joined(BOT_B.participant_id)
        await self.coordinator.listener_joined()
        await asyncio.sleep(0)

    async def test_bot_a_still_waits_for_listener(self):
        await self.coordinator.bot_joined(BOT_A.participant_id)
        with patch("builtins.print"):
            await self.coordinator.bot_joined(BOT_B.participant_id)

        self.bot_a.llm.run_inference.assert_not_awaited()
        self.bot_a.worker.queue_frame.assert_not_awaited()

        await self.coordinator.listener_joined()

        self.bot_a.llm.run_inference.assert_awaited_once()
        frame = self.bot_a.worker.queue_frame.await_args.args[0]
        self.assertIsInstance(frame, TTSSpeakFrame)
        self.assertEqual(frame.text, "AI can simplify repetitive planning.")
        self.assertFalse(frame.append_to_context)

    async def test_next_bot_prepares_while_current_bot_is_speaking(self):
        preparation_started = asyncio.Event()
        release_preparation = asyncio.Event()

        async def prepare_bot_b(context):
            preparation_started.set()
            await release_preparation.wait()
            return "Bot B's prepared response."

        self.bot_b.llm.run_inference.side_effect = prepare_bot_b
        await self.start_conversation()
        await preparation_started.wait()

        preparation_context = self.bot_b.llm.run_inference.await_args.args[0]
        self.assertEqual(preparation_context.get_messages(), [
            {
                "role": "user",
                "content": "Bot A said: AI can simplify repetitive planning.",
            }
        ])
        self.assertEqual(self.coordinator.talking, BOT_A.participant_id)
        self.bot_b.worker.queue_frame.assert_not_awaited()

        handoff = asyncio.create_task(
            self.coordinator.bot_stopped_speaking(BOT_A.participant_id)
        )
        await asyncio.sleep(0)

        # Bot A has stopped, but Bot B still cannot speak until preparation
        # finishes.
        self.bot_b.worker.queue_frame.assert_not_awaited()
        release_preparation.set()
        await handoff

        self.assertEqual(self.coordinator.talking, BOT_B.participant_id)
        frame = self.bot_b.worker.queue_frame.await_args.args[0]
        self.assertEqual(frame.text, "Bot B's prepared response.")

    async def test_prepared_turn_is_committed_only_when_it_speaks(self):
        await self.start_conversation()

        self.bot_a.context.add_messages.assert_called_once_with([
            {"role": "developer", "content": OPENING},
            {
                "role": "assistant",
                "content": "AI can simplify repetitive planning.",
            },
        ])
        self.bot_b.context.add_messages.assert_not_called()

        await self.coordinator.bot_stopped_speaking(BOT_A.participant_id)

        self.bot_b.context.add_messages.assert_called_once_with([
            {
                "role": "user",
                "content": "Bot A said: AI can simplify repetitive planning.",
            },
            {
                "role": "assistant",
                "content": "That could help, provided people keep control.",
            },
        ])

    async def test_goodbye_replaces_the_speculative_normal_response(self):
        self.bot_a.llm.run_inference.side_effect = [
            "AI could give people more time for creative work.",
            "Farewell, Bot B.",
        ]
        self.bot_b.llm.run_inference.side_effect = [
            "This normal response should never be spoken.",
            "That benefit matters if it is shared fairly. Goodbye, Bot A.",
        ]
        await self.start_conversation()

        await self.coordinator.request_goodbye()
        await asyncio.sleep(0)

        self.assertEqual(self.bot_b.llm.run_inference.await_count, 2)
        closing_context = self.bot_b.llm.run_inference.await_args.args[0]
        self.assertEqual(closing_context.get_messages(), [
            {
                "role": "user",
                "content": (
                    "Bot A said: AI could give people more time for creative work."
                ),
            },
            {
                "role": "developer",
                "content": (
                    "Briefly comment on Bot A's final point, then say goodbye to "
                    "Bot A. Do not introduce a new topic."
                ),
            },
        ])

        await self.coordinator.bot_stopped_speaking(BOT_A.participant_id)
        await asyncio.sleep(0)

        closing_frame = self.bot_b.worker.queue_frame.await_args.args[0]
        self.assertEqual(
            closing_frame.text,
            "That benefit matters if it is shared fairly. Goodbye, Bot A.",
        )
        farewell_context = self.bot_a.llm.run_inference.await_args.args[0]
        self.assertEqual(farewell_context.get_messages()[-2:], [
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

        await self.coordinator.bot_stopped_speaking(BOT_B.participant_id)
        farewell_frame = self.bot_a.worker.queue_frame.await_args.args[0]
        self.assertEqual(farewell_frame.text, "Farewell, Bot B.")

        await self.coordinator.bot_stopped_speaking(BOT_A.participant_id)
        self.bot_a.worker.stop_when_done.assert_awaited_once()
        self.bot_b.worker.stop_when_done.assert_awaited_once()

    async def test_stop_cancels_unspoken_preparation_and_drains_workers(self):
        preparation_started = asyncio.Event()

        async def wait_forever(context):
            preparation_started.set()
            await asyncio.Event().wait()

        self.bot_b.llm.run_inference.side_effect = wait_forever
        await self.start_conversation()
        await preparation_started.wait()

        await self.coordinator.stop()

        self.assertIsNone(self.bot_b.preparation)
        self.bot_a.worker.stop_when_done.assert_awaited_once()
        self.bot_b.worker.stop_when_done.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
