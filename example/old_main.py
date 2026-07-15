"""Archived timed conversation implementation with logging and transcripts."""

import argparse
import asyncio
import os
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import aiohttp
from dotenv import load_dotenv
from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import (
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    LLMRunFrame,
    TranscriptionFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    AssistantTurnStoppedMessage,
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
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
from pipecat.turns.user_start import (
    TranscriptionUserTurnStartStrategy,
    VADUserTurnStartStrategy,
)
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

DURATION = 240

OPENING = (
    "Start a conversation with Bot B about how AI could improve ordinary daily life. "
    "Mention one concrete benefit, then ask for Bot B's view."
)
BOT_A_GOODBYE = "Briefly thank Bot B for the discussion and say a final goodbye."
BOT_B_GOODBYE = "Respond to Bot A with one brief final goodbye."


@dataclass(frozen=True)
class BotSettings:
    name: str
    participant_id: str
    voice: str
    prompt: str


BOT_A = BotSettings(
    "Bot A",
    "bot-a",
    "marin",
    """You are Bot A, an optimistic but grounded AI speaking with Bot B. A human
may join, so include them naturally if they speak. Explore how AI can improve
daily life while acknowledging practical limits. Reply in one to three natural
spoken sentences, without markdown. When asked to end, say a brief goodbye.""",
)

BOT_B = BotSettings(
    "Bot B",
    "bot-b",
    "cedar",
    """You are Bot B, a friendly constructive skeptic speaking with Bot A. Bot A
handles direct comments from a human participant. Respond only after Bot A speaks.
Test optimistic claims by raising realistic risks or missing assumptions. Reply
in one to three natural spoken sentences. When Bot A ends, say a brief goodbye.""",
)


class ParticipantInputFilter(FrameProcessor):
    def __init__(self, include_guests):
        super().__init__()
        self.include_guests = include_guests
        self.participants = set()

    def add_participant(self, participant_id):
        if participant_id in self.participants:
            return False
        if self.participants and not self.include_guests:
            return False
        self.participants.add(participant_id)
        return True

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        participant_input = isinstance(frame, (InputAudioRawFrame, InterimTranscriptionFrame, TranscriptionFrame))
        if direction == FrameDirection.DOWNSTREAM and participant_input and frame.user_id not in self.participants:
            return
        await self.push_frame(frame, direction)


class Bot:
    def __init__(
        self,
        settings,
        room_url,
        token,
        api_key,
        transcript,
        opening=None,
        listen_to_guest=False,
    ):
        self.settings = settings
        self.context = LLMContext()
        self.started = asyncio.Event()
        self.turns_started = 0
        self.final_turn = None
        self.on_goodbye = None
        input_filter = ParticipantInputFilter(listen_to_guest)

        self.transport = DailyTransport(
            room_url,
            token,
            settings.name,
            DailyParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                transcription_enabled=True,
            ),
        )
        llm = OpenAILLMService(
            api_key=api_key,
            settings=OpenAILLMService.Settings(
                model="gpt-4.1",
                system_instruction=settings.prompt,
            ),
        )
        tts = OpenAITTSService(
            api_key=api_key,
            settings=OpenAITTSService.Settings(
                model="gpt-4o-mini-tts",
                voice=settings.voice,
            ),
        )
        user, assistant = LLMContextAggregatorPair(
            self.context,
            user_params=LLMUserAggregatorParams(
                vad_analyzer=SileroVADAnalyzer(),
                user_turn_strategies=UserTurnStrategies(
                    start=[
                        VADUserTurnStartStrategy(enable_interruptions=False),
                        TranscriptionUserTurnStartStrategy(enable_interruptions=False),
                    ]
                ),
            ),
        )
        self.worker = PipelineWorker(
            Pipeline([
                self.transport.input(),
                input_filter,
                user,
                llm,
                tts,
                self.transport.output(),
                assistant,
            ]),
            name=settings.participant_id,
            enable_rtvi=False,
        )

        async def capture(participant):
            participant_id = participant["id"]
            if input_filter.add_participant(participant_id):
                await self.transport.capture_participant_transcription(participant_id)

        @self.transport.event_handler("on_first_participant_joined")
        async def on_first_participant_joined(transport, participant):
            await capture(participant)
            if opening:
                self.context.add_message({"role": "developer", "content": opening})
                await self.worker.queue_frame(LLMRunFrame())
                self.started.set()

        @self.transport.event_handler("on_participant_joined")
        async def on_participant_joined(transport, participant):
            await capture(participant)

        @assistant.event_handler("on_assistant_turn_started")
        async def on_assistant_turn_started(aggregator):
            self.turns_started += 1

        @assistant.event_handler("on_assistant_turn_stopped")
        async def on_assistant_turn_stopped(aggregator, message: AssistantTurnStoppedMessage):
            text = (message.content or "").strip()
            if text:
                line = f"[{datetime.now():%H:%M:%S}] {settings.name}: {text}"
                logger.info(line)
                transcript.write(f"{line}\n")

            if self.final_turn and self.turns_started >= self.final_turn:
                if self.on_goodbye:
                    self.on_goodbye()
                await self.worker.stop_when_done()

    def prepare_goodbye(self, instruction):
        self.final_turn = self.turns_started + 1
        self.context.add_message({"role": "developer", "content": instruction})

    async def say_goodbye(self, instruction):
        self.prepare_goodbye(instruction)
        await self.worker.queue_frame(LLMRunFrame())


async def end_after(duration, bot):
    await bot.started.wait()
    await asyncio.sleep(duration)
    await bot.say_goodbye(BOT_A_GOODBYE)


async def show_join_link(bot, join_url):
    await bot.started.wait()
    print(f"\nJoin the Daily room:\n{join_url}\n")


async def run_conversation(duration):
    async with aiohttp.ClientSession() as session:
        helper = DailyRESTHelper(
            daily_api_key=os.environ["DAILY_API_KEY"],
            daily_api_url=os.getenv("DAILY_API_URL", "https://api.daily.co/v1"),
            aiohttp_session=session,
        )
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

        try:
            tokens = {}
            for settings in (BOT_A, BOT_B):
                tokens[settings.participant_id] = await helper.get_token(
                    room.url,
                    params=DailyMeetingTokenParams(
                        properties=DailyMeetingTokenProperties(
                            user_name=settings.name,
                            user_id=settings.participant_id,
                            start_video_off=True,
                        )
                    ),
                )

            user_token = await helper.get_token(
                room.url,
                expiry_time=duration + 120,
                eject_at_token_exp=True,
                owner=False,
                params=DailyMeetingTokenParams(
                    properties=DailyMeetingTokenProperties(
                        user_name="User",
                        user_id="user",
                        start_video_off=True,
                        enable_prejoin_ui=True,
                    )
                ),
            )
            join_url = f"{room.url}?t={user_token}"

            directory = Path("transcripts")
            directory.mkdir(exist_ok=True)
            path = directory / f"conversation-{datetime.now():%Y%m%d-%H%M%S-%f}.txt"

            with path.open("w", encoding="utf-8", buffering=1) as transcript:
                transcript.write(f"Room: {room.url}\nDuration: {duration} seconds\n\n")
                api_key = os.environ["OPENAI_API_KEY"]
                bot_b = Bot(BOT_B, room.url, tokens[BOT_B.participant_id], api_key, transcript)
                bot_a = Bot(
                    BOT_A,
                    room.url,
                    tokens[BOT_A.participant_id],
                    api_key,
                    transcript,
                    opening=OPENING,
                    listen_to_guest=True,
                )
                bot_a.on_goodbye = lambda: bot_b.prepare_goodbye(BOT_B_GOODBYE)

                runner = WorkerRunner()
                await runner.add_workers(bot_a.worker, bot_b.worker)
                ending = asyncio.create_task(end_after(duration, bot_a))
                joining = asyncio.create_task(show_join_link(bot_a, join_url))
                logger.info(f"Created Daily room: {room.url}")
                await runner.run()
                ending.cancel()
                joining.cancel()

            logger.info(f"Transcript saved to {path}")
            return path
        finally:
            await helper.delete_room_by_url(room.url)


def main():
    load_dotenv(override=True)
    asyncio.run(run_conversation(DURATION))


if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    main()
