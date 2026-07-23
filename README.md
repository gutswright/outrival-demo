# OutRival Voice Bot Demo

This repository demonstrates a live, timed conversation between two AI voice bots. The demo uses OpenAI for response generation and text-to-speech, Pipecat to run the audio pipelines, and Daily to create a private room where you can listen to the conversation.

## How it works

The runnable project is in [`demo`](demo/):

1. The program creates a temporary private Daily room and access tokens for both bots and one listener.
2. Each bot joins the room with its own role, prompt, and voice.
3. The terminal prints a listener URL. The conversation begins after you open that URL and join the room.
4. The bots alternate turns while preparing the next response during the current bot's speech.
5. Near the configured time limit, the bots exchange brief goodbyes, stop, and delete the Daily room.

The included scenario is a discovery call between a prospective customer and an OutRival sales representative. You can change the prompts, voices, models, and conversation timing in [`demo/settings.py`](demo/settings.py).

## Prerequisites

- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/)
- An OpenAI API key with access to the configured language and text-to-speech models
- A Daily API key that can create rooms and meeting tokens

## API keys

Create `demo/.env` and add your own keys:

```dotenv
OPENAI_API_KEY=your_openai_api_key
DAILY_API_KEY=your_daily_api_key
```

The demo loads this file automatically. `.env` files are ignored by Git, so do not commit or share your keys. If a key is exposed, revoke it in the relevant provider dashboard and create a replacement.

You can also provide the same variables through your shell environment instead of using a `.env` file. Note that values in `demo/.env` take precedence when the program starts.

## Run the demo

From the repository root:

```bash
cd demo
uv sync
uv run python main.py
```

When the terminal prints the Daily listener URL, open it in a browser and join the room. The bots will start once both bots and the listener are connected. Keep the terminal process running until the conversation finishes; the temporary room is then removed automatically.

To stop early, press `Ctrl+C` in the terminal.
