# Two-bot Daily conversation

`main.py` creates a private Daily room and runs two Pipecat voice bots with
explicit turn-taking. Bot A speaks first. After its audio finishes, the turn is
handed to Bot B. Fifteen seconds before the configured duration, the active bot
finishes its thought, the other bot comments and says goodbye, and the first
bot returns a brief farewell. Both bots then leave. A private, listen-only
guest link is printed after both bots connect.
Bot A waits to speak until the listener has joined through that link.

The previous transcript-logging implementation is preserved as `old_main.py`.

Create a `.env` file:

```dotenv
OPENAI_API_KEY=your-openai-key
DAILY_API_KEY=your-daily-key
```

Then install and run:

```bash
uv sync
uv run python main.py
```

The current default duration is 30 seconds. To choose another duration in seconds:

```bash
uv run python main.py --duration 300
```

Run the local tests with:

```bash
uv run python -m unittest discover -s tests -v
```
