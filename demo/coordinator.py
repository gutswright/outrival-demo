"""Coordinate inference and speaking turns between the two bots."""

import asyncio
from dataclasses import dataclass

from pipecat.frames.frames import TTSSpeakFrame
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.openai.llm import OpenAILLMService

from settings import BOT_A, BOT_A_OPENING, BOT_B, BotSettings

Messages = tuple[dict[str, str], ...]


@dataclass
class PreparedTurn:
    messages: Messages
    task: asyncio.Task[str | None]


@dataclass
class ConversationBot:
    settings: BotSettings
    context: LLMContext
    worker: PipelineWorker
    llm: OpenAILLMService
    turn_open: bool = False
    response_text: str = ""
    preparation: PreparedTurn | None = None


class TurnCoordinator:
    """Prepare text concurrently while allowing only one bot to play audio."""

    def __init__(self, join_url: str):
        self.talking = BOT_A.participant_id
        self.started = asyncio.Event()
        self._join_url = join_url
        self._bots: dict[str, ConversationBot] = {}
        self._joined: set[str] = set()
        self._listener_joined = False
        self._link_shown = False
        self._stopping = False
        self._closing_phase = "conversation"
        self._lock = asyncio.Lock()

    def add_bot(self, bot: ConversationBot):
        self._bots[bot.settings.participant_id] = bot

    async def bot_joined(self, bot_id: str):
        async with self._lock:
            self._joined.add(bot_id)
            bots_ready = self._joined == set(self._bots)
            show_link = bots_ready and not self._link_shown
            if show_link:
                self._link_shown = True
            # self._link_shown = is show_link
            start_conversation = self._start_if_ready(bots_ready)

        if show_link:
            print(f"\nJoin the Daily room as a listener:\n{self._join_url}\n")
        if start_conversation:
            await self._speak_opening()

    async def listener_joined(self):
        async with self._lock:
            self._listener_joined = True
            start_conversation = self._start_if_ready(self._joined == set(self._bots))

        if start_conversation:
            await self._speak_opening()

    def _start_if_ready(self, bots_ready: bool) -> bool:
        if bots_ready and self._listener_joined and not self.started.is_set():
            self.started.set()
            return True
        return False

    async def _speak_opening(self):
        await self._prepare_and_speak(
            BOT_A.participant_id,
            ({"role": "developer", "content": BOT_A_OPENING},),
        )

    async def bot_stopped_speaking(self, bot_id: str):
        next_bot_id = None
        should_stop = False

        async with self._lock:
            bot = self._bots[bot_id]
            if self._stopping or bot_id != self.talking or not bot.turn_open:
                return
            bot.turn_open = False

            if self._closing_phase == "farewell":
                self._closing_phase = "complete"
                should_stop = True
            else:
                if self._closing_phase == "finish_current":
                    self._closing_phase = "comment_and_goodbye"
                elif self._closing_phase == "comment_and_goodbye":
                    self._closing_phase = "farewell"

                next_bot_id = self._opposite_bot_id(bot_id)
                self.talking = next_bot_id

        if should_stop:
            await self.stop()
        elif next_bot_id:
            await self._speak_prepared(next_bot_id)

    async def request_goodbye(self):
        """Replace the speculative next turn with the required closing turn."""

        replaced_task = None
        async with self._lock:
            if not self._stopping and self._closing_phase == "conversation":
                self._closing_phase = "finish_current"
                bot = self._bots[self.talking]
                if bot.turn_open and bot.response_text:
                    replaced_task = self._set_preparation_locked(
                        self._opposite_bot_id(self.talking),
                        self._followup_messages(bot),
                    )

        await self._finish_replaced_task(replaced_task)

    async def _prepare_and_speak(self, bot_id: str, messages: Messages):
        async with self._lock:
            if self._stopping:
                return
            replaced_task = self._set_preparation_locked(bot_id, messages)

        await self._finish_replaced_task(replaced_task)
        await self._speak_prepared(bot_id)

    def _set_preparation_locked(
        self,
        bot_id: str,
        messages: Messages,
    ) -> asyncio.Task[str | None] | None:
        """Start inference from a snapshot without changing durable history."""

        bot = self._bots[bot_id]
        previous_task = bot.preparation.task if bot.preparation else None
        if previous_task and not previous_task.done():
            previous_task.cancel()

        snapshot = LLMContext(messages=[*bot.context.get_messages(), *messages])
        task = asyncio.create_task(
            bot.llm.run_inference(snapshot),
            name=f"prepare-{bot_id}",
        )
        bot.preparation = PreparedTurn(messages=messages, task=task)
        return previous_task

    async def _speak_prepared(self, bot_id: str):
        async with self._lock:
            if self._stopping or bot_id != self.talking:
                return
            bot = self._bots[bot_id]
            preparation = bot.preparation

        if not preparation:
            return

        try:
            prepared_text = await preparation.task
        except asyncio.CancelledError:
            return
        except Exception:
            await self.stop()
            raise

        text = (prepared_text or "").strip() or "I did not hear a response."
        async with self._lock:
            bot = self._bots[bot_id]
            if self._stopping or bot_id != self.talking or bot.preparation is not preparation:
                return

            bot.preparation = None
            bot.context.add_messages([
                *preparation.messages,
                {"role": "assistant", "content": text},
            ])
            bot.turn_open = True
            bot.response_text = text

            messages = self._followup_messages(bot)
            replaced_task = None
            if messages:
                replaced_task = self._set_preparation_locked(
                    self._opposite_bot_id(bot_id),
                    messages,
                )

            await bot.worker.queue_frame(TTSSpeakFrame(text=text, append_to_context=False))

        await self._finish_replaced_task(replaced_task)

    def _followup_messages(self, bot: ConversationBot) -> Messages:
        if self._closing_phase in {"farewell", "complete"}:
            return ()

        messages = (
            {
                "role": "user",
                "content": f"{bot.settings.display_name} said: {bot.response_text}",
            },
        )
        if self._closing_phase == "finish_current":
            messages += (
                {
                    "role": "developer",
                    "content": (
                        f"Briefly comment on {bot.settings.display_name}'s final point, then say "
                        f"goodbye to {bot.settings.display_name}. Do not introduce a new topic."
                    ),
                },
            )
        elif self._closing_phase == "comment_and_goodbye":
            messages += (
                {
                    "role": "developer",
                    "content": (
                        f"Reply to {bot.settings.display_name}'s goodbye with one brief farewell. Do not introduce a new topic."
                    ),
                },
            )
        return messages

    @staticmethod
    def _opposite_bot_id(bot_id: str) -> str:
        return BOT_B.participant_id if bot_id == BOT_A.participant_id else BOT_A.participant_id

    @staticmethod
    async def _finish_replaced_task(task: asyncio.Task[str | None] | None):
        if task:
            await asyncio.gather(task, return_exceptions=True)

    async def stop(self):
        async with self._lock:
            if self._stopping:
                return
            self._stopping = True
            workers = [bot.worker for bot in self._bots.values()]
            preparation_tasks = [bot.preparation.task for bot in self._bots.values() if bot.preparation]
            for bot in self._bots.values():
                bot.preparation = None

        for task in preparation_tasks:
            if not task.done():
                task.cancel()
        if preparation_tasks:
            await asyncio.gather(*preparation_tasks, return_exceptions=True)
        await asyncio.gather(*(worker.stop_when_done() for worker in workers))
