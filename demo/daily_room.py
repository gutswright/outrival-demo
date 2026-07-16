"""Create the temporary Daily room and participant tokens."""

import time
import uuid
from dataclasses import dataclass

from pipecat.transports.daily.utils import (
    DailyMeetingTokenParams,
    DailyMeetingTokenProperties,
    DailyRESTHelper,
    DailyRoomParams,
    DailyRoomProperties,
)

from settings import ACCESS_GRACE_PERIOD, BOTS, LISTENER_ID


@dataclass(frozen=True)
class RoomAccess:
    room_url: str
    bot_tokens: dict[str, str]
    listener_url: str


async def _create_token(
    helper: DailyRESTHelper,
    room_url: str,
    duration: int,
    *,
    name: str,
    participant_id: str,
    listener: bool = False,
) -> str:
    listener_properties = (
        {
            "enable_prejoin_ui": True,
            "permissions": {"canSend": False},
        }
        if listener
        else {}
    )
    return await helper.get_token(
        room_url,
        expiry_time=duration + ACCESS_GRACE_PERIOD,
        eject_at_token_exp=True,
        owner=False,
        params=DailyMeetingTokenParams(
            properties=DailyMeetingTokenProperties(
                user_name=name,
                user_id=participant_id,
                start_video_off=True,
                start_audio_off=True,
                **listener_properties,
            )
        ),
    )


async def create_room_access(
    helper: DailyRESTHelper,
    duration: int,
) -> RoomAccess:
    room = await helper.create_room(
        DailyRoomParams(
            name=f"bot-chat-{uuid.uuid4().hex[:8]}",
            privacy="private",
            properties=DailyRoomProperties(
                exp=time.time() + duration + ACCESS_GRACE_PERIOD,
                eject_at_room_exp=True,
                max_participants=3,
                start_video_off=True,
            ),
        )
    )

    bot_tokens = {}
    for bot in BOTS:
        bot_tokens[bot.participant_id] = await _create_token(
            helper,
            room.url,
            duration,
            name=bot.display_name,
            participant_id=bot.participant_id,
        )

    listener_token = await _create_token(
        helper,
        room.url,
        duration,
        name="Listener",
        participant_id=LISTENER_ID,
        listener=True,
    )
    return RoomAccess(
        room_url=room.url,
        bot_tokens=bot_tokens,
        listener_url=f"{room.url}?t={listener_token}",
    )
