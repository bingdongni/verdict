"""ProtocolChain — compose multiple protocols into a multi-phase pipeline."""

from __future__ import annotations

from verdict.agents.base import ReasoningAgent
from verdict.core.decision import Decision
from verdict.logging import get_logger
from verdict.protocols.base import (
    DeliberationProtocol,
    ProtocolResult,
    protocol_registry,
)

log = get_logger(__name__)


@protocol_registry.register("chain")
class ProtocolChain(DeliberationProtocol):
    """Execute a sequence of protocols, feeding each result into the next.

    The final protocol's result becomes the chain's output.  Intermediate
    results are recorded in metadata for audit purposes.

    Example::

        chain = ProtocolChain(steps=[
            StructuredDebate(max_rounds=3),
            BayesianAggregation(),
        ])
        result = await chain.execute(decision, agents)
    """

    protocol_type = "chain"

    def __init__(self, *, steps: list[DeliberationProtocol] | None = None, **kwargs: object) -> None:
        super().__init__(**{k: v for k, v in kwargs.items() if k in ("protocol_id", "max_rounds", "convergence_threshold", "config")})  # type: ignore[arg-type]
        self.steps = steps or []

    async def execute(
        self,
        decision: Decision,
        agents: list[ReasoningAgent],
    ) -> ProtocolResult:
        if not self.steps:
            from verdict.exceptions import ProtocolConfigError
            raise ProtocolConfigError("ProtocolChain has no steps")

        intermediate: list[ProtocolResult] = []
        final: ProtocolResult | None = None

        for i, protocol in enumerate(self.steps):
            log.info("chain_step", step=i, protocol=protocol.protocol_id)
            result = await protocol.execute(decision, agents)
            intermediate.append(result)
            final = result

        assert final is not None
        final.metadata["chain_intermediate"] = [
            {"protocol": r.protocol_id, "recommendation": r.recommendation, "confidence": r.confidence}
            for r in intermediate
        ]
        final.protocol_id = self.protocol_id
        total_rounds = sum(r.rounds_used for r in intermediate)
        final.rounds_used = total_rounds

        return final
