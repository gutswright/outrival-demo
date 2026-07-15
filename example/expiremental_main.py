"""Run two Pipecat bots that prepare responses during the other bot's speech."""

import argparse
import asyncio
import os
import time
import uuid
from dataclasses import dataclass

import aiohttp
from dotenv import load_dotenv
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    TTSSpeakFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.tts import OpenAITTSService
from pipecat.transports.daily.transport import DailyParams, DailyTransport
from pipecat.transports.daily.utils import (
    DailyMeetingTokenParams,
    DailyMeetingTokenProperties,
    DailyRESTHelper,
    DailyRoomParams,
    DailyRoomProperties,
)
from pipecat.workers.runner import WorkerRunner

DEFAULT_DURATION = 30
GOODBYE_LEAD_SECONDS = 15
LISTENER_ID = "listener"

OPENING = (
    "Start a conversation with Bot B about how AI could improve ordinary daily life. "
    "Mention one concrete benefit, then ask for Bot B's view."
)


@dataclass(frozen=True)
class BotSettings:
    name: str
    participant_id: str
    voice: str
    prompt: str


BOT_A = BotSettings(
    name="Bot A",
    participant_id="bot-a",
    voice="marin",
    prompt=(
        "You are Bot A, an optimistic but grounded AI speaking with Bot B. "
        "Explore how AI can improve daily life while acknowledging practical limits. "
        "Reply in one to three natural spoken sentences without markdown."
    ),
)

BOT_B = BotSettings(
    name="Bot B",
    participant_id="bot-b",
    voice="cedar",
    prompt=(
        "You are Bot B, a friendly constructive skeptic speaking with Bot A. "
        "Test optimistic claims by raising realistic risks or missing assumptions. "
        "Reply in one to three natural spoken sentences without markdown."
    ),
)


@dataclass
class PreparedTurn:
    """A response being generated before it is allowed to reach TTS."""

    messages: tuple[dict[str, str], ...]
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

    def begin_turn(self, text: str):
        self.turn_open = True
        self.response_text = text


def participant_user_id(participant: dict) -> str | None:
    """Return the meeting-token user ID from a Daily participant event."""

    info = participant.get("info", {})
    return info.get("userId") or info.get("user_id") or participant.get("userId") or participant.get("user_id")


class TurnCoordinator:
    """Prepare text concurrently but permit only one bot to play audio."""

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
        show_link = False
        start_with_bot_a = False

        async with self._lock:
            self._joined.add(bot_id)
            bots_ready = self._joined == set(self._bots)
            if bots_ready and not self._link_shown:
                self._link_shown = True
                show_link = True
            start_with_bot_a = self._start_if_ready(bots_ready)

        if show_link:
            print(f"\nJoin the Daily room as a listener:\n{self._join_url}\n")
        if start_with_bot_a:
            await self._prepare_and_speak(
                BOT_A.participant_id,
                ({"role": "developer", "content": OPENING},),
            )

    async def listener_joined(self):
        async with self._lock:
            self._listener_joined = True
            start_with_bot_a = self._start_if_ready(self._joined == set(self._bots))

        if start_with_bot_a:
            await self._prepare_and_speak(
                BOT_A.participant_id,
                ({"role": "developer", "content": OPENING},),
            )

    def _start_if_ready(self, bots_ready: bool) -> bool:
        if bots_ready and self._listener_joined and not self.started.is_set():
            self.started.set()
            return True
        return False

    async def bot_started_speaking(self, bot_id: str):
        # This event is observational. BotStoppedSpeakingFrame is the only
        # event that advances the playback turn.
        async with self._lock:
            if bot_id != self.talking:
                return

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
            # Usually this returns immediately because inference ran while the
            # previous voice was playing. It waits only if that inference is
            # still finishing.
            await self._speak_prepared(next_bot_id)

    async def request_goodbye(self):
        """Replace the speculative next turn with the required closing turn."""

        replaced_task = None
        async with self._lock:
            if not self._stopping and self._closing_phase == "conversation":
                self._closing_phase = "finish_current"
                bot = self._bots[self.talking]
                if bot.turn_open and bot.response_text:
                    next_bot_id = self._opposite_bot_id(self.talking)
                    replaced_task = self._set_preparation_locked(
                        next_bot_id,
                        self._followup_messages(bot),
                    )

        if replaced_task:
            await asyncio.gather(replaced_task, return_exceptions=True)

    async def _prepare_and_speak(
        self,
        bot_id: str,
        messages: tuple[dict[str, str], ...],
    ):
        replaced_task = None
        async with self._lock:
            if self._stopping:
                return
            replaced_task = self._set_preparation_locked(bot_id, messages)

        if replaced_task:
            await asyncio.gather(replaced_task, return_exceptions=True)
        await self._speak_prepared(bot_id)

    def _set_preparation_locked(
        self,
        bot_id: str,
        messages: tuple[dict[str, str], ...],
    ) -> asyncio.Task[str | None] | None:
        """Start inference using a snapshot, without changing durable history."""

        bot = self._bots[bot_id]
        previous_task = bot.preparation.task if bot.preparation else None
        if previous_task and not previous_task.done():
            previous_task.cancel()

        snapshot = LLMContext(
            messages=[*bot.context.get_messages(), *messages],
        )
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
        replaced_task = None
        async with self._lock:
            bot = self._bots[bot_id]
            if self._stopping or bot_id != self.talking or bot.preparation is not preparation:
                return

            # A speculative turn is committed only when it is selected to
            # speak. This keeps a cancelled normal response out of the goodbye
            # conversation history.
            bot.preparation = None
            bot.context.add_messages([
                *preparation.messages,
                {"role": "assistant", "content": text},
            ])
            bot.begin_turn(text)

            messages = self._followup_messages(bot)
            if messages:
                next_bot_id = self._opposite_bot_id(bot_id)
                replaced_task = self._set_preparation_locked(
                    next_bot_id,
                    messages,
                )

            # Inference for the opposite bot is now running, but that bot gets
            # no TTSSpeakFrame until this bot emits BotStoppedSpeakingFrame.
            await bot.worker.queue_frame(TTSSpeakFrame(text=text, append_to_context=False))

        if replaced_task:
            await asyncio.gather(replaced_task, return_exceptions=True)

    def _followup_messages(
        self,
        bot: ConversationBot,
    ) -> tuple[dict[str, str], ...]:
        if self._closing_phase in {"farewell", "complete"}:
            return ()

        messages = (
            {
                "role": "user",
                "content": f"{bot.settings.name} said: {bot.response_text}",
            },
        )
        if self._closing_phase == "finish_current":
            messages += (
                {
                    "role": "developer",
                    "content": (
                        f"Briefly comment on {bot.settings.name}'s final point, then say "
                        f"goodbye to {bot.settings.name}. Do not introduce a new topic."
                    ),
                },
            )
        elif self._closing_phase == "comment_and_goodbye":
            messages += (
                {
                    "role": "developer",
                    "content": (
                        f"Reply to {bot.settings.name}'s goodbye with one brief farewell. Do not introduce a new topic."
                    ),
                },
            )
        return messages

    @staticmethod
    def _opposite_bot_id(bot_id: str) -> str:
        if bot_id == BOT_A.participant_id:
            return BOT_B.participant_id
        return BOT_A.participant_id

    async def stop(self):
        preparation_tasks = []
        async with self._lock:
            if self._stopping:
                return
            self._stopping = True
            workers = []
            for bot in self._bots.values():
                workers.append(bot.worker)
                if bot.preparation:
                    task = bot.preparation.task
                    bot.preparation = None
                    if not task.done():
                        task.cancel()
                    preparation_tasks.append(task)

        if preparation_tasks:
            await asyncio.gather(*preparation_tasks, return_exceptions=True)
        await asyncio.gather(*(worker.stop_when_done() for worker in workers))


def build_bot(
    settings: BotSettings,
    room_url: str,
    token: str,
    coordinator: TurnCoordinator,
) -> ConversationBot:
    """Build a small LLM lifecycle -> TTS -> Daily output pipeline."""

    transport = DailyTransport(
        room_url,
        token,
        settings.name,
        DailyParams(
            audio_in_enabled=False,
            audio_out_enabled=True,
            transcription_enabled=False,
        ),
    )
    llm = OpenAILLMService(
        api_key=os.environ["OPENAI_API_KEY"],
        settings=OpenAILLMService.Settings(
            model="gpt-4.1",
            system_instruction=settings.prompt,
        ),
    )
    tts = OpenAITTSService(
        api_key=os.environ["OPENAI_API_KEY"],
        settings=OpenAITTSService.Settings(
            model="gpt-4o-mini-tts",
            voice=settings.voice,
        ),
    )
    context = LLMContext()

    # LLM responses are requested with run_inference() by the coordinator.
    # Keeping the service in the pipeline gives it the normal Pipecat lifecycle;
    # TTSSpeakFrame passes through it to TTS.
    pipeline = Pipeline([
        transport.input(),
        llm,
        tts,
        transport.output(),
    ])
    worker = PipelineWorker(
        pipeline,
        name=settings.participant_id,
        enable_rtvi=False,
    )
    worker.add_reached_downstream_filter((BotStartedSpeakingFrame, BotStoppedSpeakingFrame))

    bot = ConversationBot(
        settings=settings,
        context=context,
        worker=worker,
        llm=llm,
    )
    coordinator.add_bot(bot)

    @transport.event_handler("on_joined")
    async def on_joined(transport, data):
        await coordinator.bot_joined(settings.participant_id)

    @transport.event_handler("on_participant_joined")
    async def on_participant_joined(transport, participant):
        if participant_user_id(participant) == LISTENER_ID:
            await coordinator.listener_joined()

    @worker.event_handler("on_frame_reached_downstream")
    async def on_frame_reached_downstream(worker, frame):
        if isinstance(frame, BotStartedSpeakingFrame):
            await coordinator.bot_started_speaking(settings.participant_id)
        elif isinstance(frame, BotStoppedSpeakingFrame):
            await coordinator.bot_stopped_speaking(settings.participant_id)

    return bot


async def create_room_access(helper: DailyRESTHelper, duration: int):
    room = await helper.create_room(
        DailyRoomParams(
            name=f"bot-chat-{uuid.uuid4().hex[:8]}",
            privacy="private",
            properties=DailyRoomProperties(
                exp=time.time() + duration + 120,
                eject_at_room_exp=True,
                max_participants=3,
                start_video_off=True,
            ),
        )
    )

    tokens = {}
    for settings in (BOT_A, BOT_B):
        tokens[settings.participant_id] = await helper.get_token(
            room.url,
            expiry_time=duration + 120,
            eject_at_token_exp=True,
            owner=False,
            params=DailyMeetingTokenParams(
                properties=DailyMeetingTokenProperties(
                    user_name=settings.name,
                    user_id=settings.participant_id,
                    start_video_off=True,
                    start_audio_off=True,
                )
            ),
        )

    listener_token = await helper.get_token(
        room.url,
        expiry_time=duration + 120,
        eject_at_token_exp=True,
        owner=False,
        params=DailyMeetingTokenParams(
            properties=DailyMeetingTokenProperties(
                user_name="Listener",
                user_id=LISTENER_ID,
                start_video_off=True,
                start_audio_off=True,
                enable_prejoin_ui=True,
                permissions={"canSend": False},
            )
        ),
    )
    return room, tokens, f"{room.url}?t={listener_token}"


async def request_goodbye_after(delay: int, coordinator: TurnCoordinator):
    await coordinator.started.wait()
    await asyncio.sleep(delay)
    await coordinator.request_goodbye()


async def run_conversation(duration: int):
    async with aiohttp.ClientSession() as session:
        helper = DailyRESTHelper(
            daily_api_key=os.environ["DAILY_API_KEY"],
            daily_api_url=os.getenv("DAILY_API_URL", "https://api.daily.co/v1"),
            aiohttp_session=session,
        )
        room, tokens, join_url = await create_room_access(helper, duration)

        try:
            coordinator = TurnCoordinator(join_url)
            bot_a = build_bot(
                BOT_A,
                room.url,
                tokens[BOT_A.participant_id],
                coordinator,
            )
            bot_b = build_bot(
                BOT_B,
                room.url,
                tokens[BOT_B.participant_id],
                coordinator,
            )

            runner = WorkerRunner()
            await runner.add_workers(bot_a.worker, bot_b.worker)
            goodbye_delay = max(0, duration - GOODBYE_LEAD_SECONDS)
            closing = asyncio.create_task(request_goodbye_after(goodbye_delay, coordinator))
            try:
                await runner.run()
            finally:
                closing.cancel()
                await asyncio.gather(closing, return_exceptions=True)
        finally:
            await helper.delete_room_by_url(room.url)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--duration",
        type=int,
        default=DEFAULT_DURATION,
        help=f"conversation length in seconds (default: {DEFAULT_DURATION})",
    )
    args = parser.parse_args()
    if args.duration <= 0:
        parser.error("--duration must be greater than zero")
    return args


def main():
    load_dotenv(override=True)
    args = parse_args()
    asyncio.run(run_conversation(args.duration))


if __name__ == "__main__":
    main()
