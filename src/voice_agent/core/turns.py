"""VAD, Smart Turn detection, and configurable barge-in (interruption) strategies."""

from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.turns.user_start import (
    MinWordsUserTurnStartStrategy,
    TranscriptionUserTurnStartStrategy,
    VADUserTurnStartStrategy,
)
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import (
    StrategyMode,
    UserTurnStrategies,
    UserTurnStrategiesParams,
)

from voice_agent.config import AgentSettings


def build_vad_analyzer(settings: AgentSettings) -> SileroVADAnalyzer:
    """Create a local CPU Silero VAD analyzer tuned for sub-500ms voice turns."""
    return SileroVADAnalyzer(
        params=VADParams(
            confidence=settings.vad_confidence,
            start_secs=settings.vad_start_secs,
            stop_secs=settings.vad_stop_secs,
            min_volume=settings.vad_min_volume,
        )
    )


def build_turn_strategies(
    settings: AgentSettings,
) -> tuple[UserTurnStrategies, UserTurnStrategiesParams]:
    """Build user turn start (barge-in) and stop (completion) strategies.

    - ``instant`` (default): Triggers user turn / interruption as soon as VAD or
      transcription detects speech, giving the fastest barge-in response.
    - ``min_words``: Requires ``min_interruption_words`` spoken words before
      interrupting the bot, filtering out short backchannels like "yeah" or "uh-huh".
    """
    if settings.barge_in_mode == "min_words":
        start_strategies = [
            MinWordsUserTurnStartStrategy(
                min_words=settings.min_interruption_words,
                use_interim=settings.min_words_use_interim,
            )
        ]
    else:
        start_strategies = [
            VADUserTurnStartStrategy(),
            TranscriptionUserTurnStartStrategy(),
        ]

    stop_strategies = (
        [
            TurnAnalyzerUserTurnStopStrategy(
                turn_analyzer=LocalSmartTurnAnalyzerV3(
                    cpu_count=settings.smart_turn_cpu_count
                )
            )
        ]
        if settings.enable_smart_turn
        else None
    )

    strategies = UserTurnStrategies(start=start_strategies, stop=stop_strategies)
    strategy_params = UserTurnStrategiesParams(
        start_mode=StrategyMode.FIRST,
        stop_mode=StrategyMode.ALL,
    )
    return strategies, strategy_params


def build_context_aggregator_pair(
    context: LLMContext,
    settings: AgentSettings,
) -> LLMContextAggregatorPair:
    """Create the synchronized user + assistant aggregator pair for the pipeline."""
    strategies, strategy_params = build_turn_strategies(settings)
    user_params = LLMUserAggregatorParams(
        vad_analyzer=build_vad_analyzer(settings),
        user_turn_strategies=strategies,
        user_turn_strategies_params=strategy_params,
        user_turn_stop_timeout=settings.user_turn_stop_timeout_secs,
        user_idle_timeout=settings.user_idle_timeout_secs,
    )
    return LLMContextAggregatorPair(context, user_params=user_params)
