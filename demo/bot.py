"""Build a Pipecat pipeline for one conversation bot."""

import os

from pipecat.frames.frames import BotStoppedSpeakingFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.tts import OpenAITTSService
from pipecat.transports.daily.transport import DailyParams, DailyTransport

from coordinator import ConversationBot, TurnCoordinator
from settings import (
    LISTENER_ID,
    OPENAI_LLM_MODEL,
    OPENAI_TTS_MODEL,
    BotSettings,
)


def build_bot(
    settings: BotSettings,
    room_url: str,
    token: str,
    coordinator: TurnCoordinator,
) -> ConversationBot:
    transport = DailyTransport(
        room_url,
        token,
        settings.display_name,
        DailyParams(
            audio_in_enabled=False,
            audio_out_enabled=True,
            transcription_enabled=False,
        ),
    )
    llm = OpenAILLMService(
        api_key=os.environ["OPENAI_API_KEY"],
        settings=OpenAILLMService.Settings(
            model=OPENAI_LLM_MODEL,
            system_instruction=settings.system_instruction,
        ),
    )
    tts = OpenAITTSService(
        api_key=os.environ["OPENAI_API_KEY"],
        settings=OpenAITTSService.Settings(
            model=OPENAI_TTS_MODEL,
            voice=settings.voice,
        ),
    )
    context = LLMContext()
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
    worker.add_reached_downstream_filter((BotStoppedSpeakingFrame,))  # What does this do?

    bot = ConversationBot(
        settings=settings,
        context=context,
        worker=worker,
        llm=llm,
    )
    coordinator.add_bot(bot)

    @transport.event_handler("on_joined")
    async def on_joined(_transport, _data):
        await coordinator.bot_joined(settings.participant_id)

    # How do these event handlers work?
    # Are these event_handlers keywords or just things the ai chose?

    @transport.event_handler("on_participant_joined")
    async def on_participant_joined(_transport, participant):
        if participant["info"]["userId"] == LISTENER_ID:
            await coordinator.listener_joined()

    @worker.event_handler("on_frame_reached_downstream")
    async def on_frame_reached_downstream(_worker, _frame):
        await coordinator.bot_stopped_speaking(settings.participant_id)

    return bot
