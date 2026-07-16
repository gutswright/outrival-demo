"""Run two Pipecat bots that prepare responses during the other bot's speech."""

import asyncio
import os
from contextlib import suppress

import aiohttp
from dotenv import load_dotenv
from pipecat.transports.daily.utils import DailyRESTHelper
from pipecat.workers.runner import WorkerRunner

from bot import build_bot
from coordinator import TurnCoordinator
from daily_room import create_room_access
from settings import (
    BOT_A,
    BOT_B,
    CONVERSATION_DURATION,
    DAILY_API_URL,
    GOODBYE_LEAD_SECONDS,
)


async def request_goodbye_after(delay: int, coordinator: TurnCoordinator):
    await coordinator.started.wait()
    await asyncio.sleep(delay)
    await coordinator.request_goodbye()


async def run_conversation():
    async with aiohttp.ClientSession() as session:
        helper = DailyRESTHelper(
            daily_api_key=os.environ["DAILY_API_KEY"],
            daily_api_url=DAILY_API_URL,
            aiohttp_session=session,
        )
        access = await create_room_access(helper, CONVERSATION_DURATION)

        try:
            coordinator = TurnCoordinator(access.listener_url)
            bots = [
                build_bot(
                    settings,
                    access.room_url,
                    access.bot_tokens[settings.participant_id],
                    coordinator,
                )
                for settings in (BOT_A, BOT_B)
            ]

            runner = WorkerRunner()
            await runner.add_workers(*(bot.worker for bot in bots))  # what do you call this expression?
            goodbye_delay = max(
                0,
                CONVERSATION_DURATION - GOODBYE_LEAD_SECONDS,
            )
            closing = asyncio.create_task(request_goodbye_after(goodbye_delay, coordinator))
            try:
                await runner.run()
            finally:
                closing.cancel()
                with suppress(asyncio.CancelledError):
                    await closing
        finally:
            await helper.delete_room_by_url(access.room_url)


def main():
    load_dotenv(override=True)
    asyncio.run(run_conversation())


if __name__ == "__main__":
    main()
