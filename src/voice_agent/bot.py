"""Pipecat development runner entrypoint supporting WebRTC and Telephony."""

from dotenv import load_dotenv
from loguru import logger
from pipecat.runner.types import RunnerArguments
from pipecat.workers.runner import WorkerRunner

from voice_agent.config import get_settings
from voice_agent.core.pipeline import create_voice_agent
from voice_agent.transports.factory import create_agent_transport

load_dotenv(override=True)


async def bot(runner_args: RunnerArguments) -> None:
    """Unified session entrypoint invoked by Pipecat's runner for Web & Phone."""
    settings = get_settings()
    transport = await create_agent_transport(runner_args, settings)
    call_data = getattr(runner_args, "call_data", None)
    session_id = getattr(call_data, "call_id", None) or None
    bundle = create_voice_agent(
        transport=transport,
        settings=settings,
        session_id=session_id,
    )

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    logger.info(
        f"Starting {settings.agent_name} "
        f"(session_id={bundle.session_id}, stt={settings.stt_provider}, "
        f"llm={settings.llm_model}, tts={settings.tts_provider}, "
        f"tts_agg={settings.tts_aggregation_mode}, barge_in={settings.barge_in_mode}, "
        f"smart_turn={settings.enable_smart_turn})"
    )
    await runner.add_workers(bundle.worker)
    await runner.run()


def cli_main() -> None:
    """Launch Pipecat's development runner CLI."""
    from pipecat.runner.run import main

    main()


if __name__ == "__main__":
    cli_main()
