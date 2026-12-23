"""Root runner entrypoint (`uv run bot.py -t webrtc` or `-t twilio`)."""

from voice_agent.bot import bot, cli_main

__all__ = ["bot", "cli_main"]

if __name__ == "__main__":
    cli_main()
