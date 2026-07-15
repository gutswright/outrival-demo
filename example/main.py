"""Run an explicitly turn-taking conversation between two Pipecat bots."""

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
    LLMRunFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    AssistantTurnStoppedMessage,
    LLMContextAggregatorPair,
)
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
class ConversationBot:
    settings: BotSettings
    context: LLMContext
    worker: PipelineWorker
    turn_open: bool = False
    response_ready: bool = False
    speech_stopped: bool = False
    response_text: str = ""

    def begin_turn(self):
        self.turn_open = True
        self.response_ready = False
        self.speech_stopped = False
        self.response_text = ""


@dataclass(frozen=True)
class TurnAction:
    next_bot_id: str | None
    messages: tuple[dict[str, str], ...] = ()


def participant_user_id(participant: dict) -> str | None:
    """Return the meeting-token user ID from a Daily participant event."""

    info = participant.get("info", {})
    return (
        info.get("userId")
        or info.get("user_id")
        or participant.get("userId")
        or participant.get("user_id")
    )


class TurnCoordinator:
    """Hands a completed spoken turn from one bot to the other."""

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
            await self._queue_turn(
                BOT_A.participant_id,
                ({"role": "developer", "content": OPENING},),
            )

    async def listener_joined(self):
        async with self._lock:
            self._listener_joined = True
            start_with_bot_a = self._start_if_ready(
                self._joined == set(self._bots)
            )

        if start_with_bot_a:
            await self._queue_turn(
                BOT_A.participant_id,
                ({"role": "developer", "content": OPENING},),
            )

    def _start_if_ready(self, bots_ready: bool) -> bool:
        if bots_ready and self._listener_joined and not self.started.is_set():
            self.started.set()
            return True
        return False

    async def bot_started_speaking(self, bot_id: str):
        # `talking` is set before a response is requested. This event confirms
        # that the expected bot has actually begun sending audio. Turn
        # advancement deliberately happens only on BotStoppedSpeakingFrame.
        async with self._lock:
            if bot_id != self.talking:
                return

    async def assistant_response_finished(self, bot_id: str, text: str):
        action = None

        async with self._lock:
            bot = self._bots[bot_id]
            if self._stopping or bot_id != self.talking or not bot.turn_open:
                return
            bot.response_text = text.strip()
            bot.response_ready = True
            action = self._finish_turn_if_ready(bot)

        if action:
            await self._perform(action)

    async def bot_stopped_speaking(self, bot_id: str):
        action = None

        async with self._lock:
            bot = self._bots[bot_id]
            if self._stopping or bot_id != self.talking or not bot.turn_open:
                return
            bot.speech_stopped = True
            action = self._finish_turn_if_ready(bot)

        if action:
            await self._perform(action)

    async def request_goodbye(self):
        """Let the active turn finish, then begin the two-turn farewell."""

        async with self._lock:
            if not self._stopping and self._closing_phase == "conversation":
                self._closing_phase = "finish_current"

    def _finish_turn_if_ready(self, bot: ConversationBot) -> TurnAction | None:
        if not bot.response_ready or not bot.speech_stopped:
            return None

        bot.turn_open = False
        text = bot.response_text or "I did not hear a response."
        next_bot_id = (
            BOT_B.participant_id if bot.settings.participant_id == BOT_A.participant_id else BOT_A.participant_id
        )
        user_message = {
            "role": "user",
            "content": f"{bot.settings.name} said: {text}",
        }

        if self._closing_phase == "farewell":
            self._closing_phase = "complete"
            return TurnAction(next_bot_id=None)

        messages = (user_message,)
        if self._closing_phase == "finish_current":
            self._closing_phase = "comment_and_goodbye"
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
            self._closing_phase = "farewell"
            messages += (
                {
                    "role": "developer",
                    "content": (
                        f"Reply to {bot.settings.name}'s goodbye with one brief farewell. Do not introduce a new topic."
                    ),
                },
            )

        self.talking = next_bot_id
        return TurnAction(next_bot_id=next_bot_id, messages=messages)

    async def _perform(self, action: TurnAction):
        if action.next_bot_id is None:
            await self.stop()
            return
        await self._queue_turn(
            action.next_bot_id,
            action.messages,
        )

    async def _queue_turn(
        self,
        bot_id: str,
        messages: tuple[dict[str, str], ...],
    ):
        async with self._lock:
            if self._stopping or bot_id != self.talking:
                return
            bot = self._bots[bot_id]
            bot.begin_turn()
            bot.context.add_messages(list(messages))
            await bot.worker.queue_frame(LLMRunFrame())

    async def stop(self):
        async with self._lock:
            if self._stopping:
                return
            self._stopping = True
            workers = [bot.worker for bot in self._bots.values()]

        await asyncio.gather(*(worker.stop_when_done() for worker in workers))


def build_bot(
    settings: BotSettings,
    room_url: str,
    token: str,
    coordinator: TurnCoordinator,
) -> ConversationBot:
    """Build the same input -> LLM -> TTS -> output pipeline as original.py."""

    transport = DailyTransport(
        room_url,
        token,
        settings.name,
        DailyParams(
            # Bot turns are handed over as text, so only the human listener
            # needs to receive their audio. No STT or input filtering is needed.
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
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(context)

    pipeline = Pipeline([
        transport.input(),
        user_aggregator,
        llm,
        tts,
        transport.output(),
        assistant_aggregator,
    ])
    worker = PipelineWorker(
        pipeline,
        name=settings.participant_id,
        enable_rtvi=False,
    )
    worker.add_reached_downstream_filter((BotStartedSpeakingFrame, BotStoppedSpeakingFrame))

    bot = ConversationBot(settings=settings, context=context, worker=worker)
    coordinator.add_bot(bot)

    @transport.event_handler("on_joined")
    async def on_joined(transport, data):
        await coordinator.bot_joined(settings.participant_id)

    @transport.event_handler("on_participant_joined")
    async def on_participant_joined(transport, participant):
        if participant_user_id(participant) == LISTENER_ID:
            await coordinator.listener_joined()

    @assistant_aggregator.event_handler("on_assistant_turn_stopped")
    async def on_assistant_turn_stopped(
        aggregator,
        message: AssistantTurnStoppedMessage,
    ):
        await coordinator.assistant_response_finished(
            settings.participant_id,
            message.content or "",
        )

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
