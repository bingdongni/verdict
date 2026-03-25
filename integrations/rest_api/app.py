"""FastAPI REST API exposing Verdict's deliberation capabilities.

Start with::

    uvicorn verdict.integrations.rest_api.app:app --reload
"""

from __future__ import annotations

import asyncio
from typing import Any

from pydantic import BaseModel, Field

try:
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
except ImportError as exc:
    msg = "Install verdict-engine[dashboard] for REST API support"
    raise ImportError(msg) from exc

from verdict._version import __version__
from verdict.agents.base import agent_registry
from verdict.core.decision import Decision
from verdict.logging import get_logger
from verdict.protocols.base import protocol_registry
from verdict.types import JsonDict, OptionName

log = get_logger(__name__)

app = FastAPI(
    title="Verdict API",
    description="Verifiable Multi-Agent Decision Reasoning Engine",
    version=__version__,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class DeliberateRequest(BaseModel):
    """Request body for the /deliberate endpoint."""

    decision: dict[str, Any]
    agents: list[dict[str, str]] = Field(
        default=[{"type": "bayesian"}, {"type": "devils_advocate"}],
        description="List of agent configs with 'type' and optional 'model'.",
    )
    protocol: str = "structured_debate"
    protocol_config: dict[str, Any] = Field(default_factory=dict)
    model: str = "openai/gpt-4o"


class DeliberateResponse(BaseModel):
    """Response body from the /deliberate endpoint."""

    session_id: str
    recommendation: OptionName
    confidence: float
    verification_score: float
    memo_markdown: str
    total_tokens: int
    latency_ms: float
    metadata: JsonDict = Field(default_factory=dict)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.get("/agents")
async def list_agents() -> dict[str, list[str]]:
    import verdict.agents  # noqa: F401 — trigger registrations
    return {"agents": agent_registry.available}


@app.get("/protocols")
async def list_protocols() -> dict[str, list[str]]:
    import verdict.protocols  # noqa: F401
    return {"protocols": protocol_registry.available}


@app.post("/deliberate", response_model=DeliberateResponse)
async def deliberate(req: DeliberateRequest) -> DeliberateResponse:
    """Run a full tribunal deliberation session."""
    import verdict.agents  # noqa: F401
    import verdict.protocols  # noqa: F401
    from verdict.tribunal import Tribunal

    try:
        decision = Decision.model_validate(req.decision)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid decision: {exc}") from exc

    agent_list = []
    for acfg in req.agents:
        atype = acfg.get("type", "bayesian")
        amodel = acfg.get("model", req.model)
        try:
            agent_list.append(agent_registry.create(atype, model=amodel))
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        proto = protocol_registry.create(req.protocol, **req.protocol_config)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    tribunal = Tribunal(agents=agent_list, protocol=proto)

    try:
        result = await tribunal.deliberate(decision)
    except Exception as exc:
        log.error("deliberation_failed", error=str(exc))
        raise HTTPException(status_code=500, detail=f"Deliberation failed: {exc}") from exc

    return DeliberateResponse(
        session_id=result.session_id,
        recommendation=result.recommendation,
        confidence=result.confidence,
        verification_score=result.verification.health_score,
        memo_markdown=result.memo.to_markdown(),
        total_tokens=result.total_tokens,
        latency_ms=result.latency_ms,
    )


@app.post("/validate")
async def validate_decision(decision: dict[str, Any]) -> dict[str, Any]:
    """Validate a decision definition without running deliberation."""
    try:
        d = Decision.model_validate(decision)
        feasible = d.feasible_options()
        return {
            "valid": True,
            "name": d.name,
            "options": d.option_names,
            "objectives": [o.name for o in d.objectives],
            "feasible_count": len(feasible),
        }
    except Exception as exc:
        return {"valid": False, "error": str(exc)}
