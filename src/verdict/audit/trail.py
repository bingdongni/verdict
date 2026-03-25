"""Audit trail — full-lifecycle event recording and querying."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from verdict.logging import get_logger
from verdict.types import AgentId, EventType, JsonDict, SessionId

log = get_logger(__name__)


class AuditEvent(BaseModel):
    """Immutable record of a single event during deliberation."""

    event_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    session_id: str = ""
    timestamp: float = Field(default_factory=time.time)
    event_type: EventType
    agent_id: AgentId = ""
    protocol_id: str = ""
    round_number: int = -1
    summary: str = ""
    detail: JsonDict = Field(default_factory=dict)


class AuditTrail:
    """Collects, stores, and queries audit events.

    Supports in-memory operation (for tests and simple use) and
    optional JSON file persistence.

    Usage::

        trail = AuditTrail(session_id="abc123")
        trail.record(EventType.AGENT_REASONING, agent_id="bayesian_1",
                     summary="Updated posteriors")
        events = trail.query(event_type=EventType.AGENT_REASONING)
    """

    def __init__(
        self,
        session_id: str | None = None,
        persist_path: Path | str | None = None,
    ) -> None:
        self.session_id = session_id or uuid4().hex[:16]
        self._events: list[AuditEvent] = []
        self._persist_path = Path(persist_path) if persist_path else None
        self._by_type: dict[EventType, list[AuditEvent]] = defaultdict(list)
        self._by_agent: dict[AgentId, list[AuditEvent]] = defaultdict(list)

    def record(
        self,
        event_type: EventType,
        *,
        agent_id: str = "",
        protocol_id: str = "",
        round_number: int = -1,
        summary: str = "",
        detail: JsonDict | None = None,
    ) -> AuditEvent:
        """Create and store an audit event.

        Args:
            event_type: Category of the event.
            agent_id: Agent responsible (if applicable).
            protocol_id: Active protocol (if applicable).
            round_number: Current deliberation round.
            summary: One-line human-readable summary.
            detail: Arbitrary structured data.

        Returns:
            The stored ``AuditEvent``.
        """
        event = AuditEvent(
            session_id=self.session_id,
            event_type=event_type,
            agent_id=agent_id,
            protocol_id=protocol_id,
            round_number=round_number,
            summary=summary,
            detail=detail or {},
        )
        self._events.append(event)
        self._by_type[event_type].append(event)
        if agent_id:
            self._by_agent[agent_id].append(event)
        return event

    def query(
        self,
        *,
        event_type: EventType | None = None,
        agent_id: str | None = None,
        round_number: int | None = None,
        since: float | None = None,
        limit: int = 1000,
    ) -> list[AuditEvent]:
        """Retrieve events matching the given filters.

        All filters are AND-combined.  Omitted filters match everything.
        """
        if event_type and agent_id is None and round_number is None and since is None:
            return self._by_type.get(event_type, [])[:limit]
        if agent_id and event_type is None and round_number is None and since is None:
            return self._by_agent.get(agent_id, [])[:limit]

        results: list[AuditEvent] = []
        for e in self._events:
            if event_type and e.event_type != event_type:
                continue
            if agent_id and e.agent_id != agent_id:
                continue
            if round_number is not None and e.round_number != round_number:
                continue
            if since is not None and e.timestamp < since:
                continue
            results.append(e)
            if len(results) >= limit:
                break
        return results

    @property
    def events(self) -> list[AuditEvent]:
        return list(self._events)

    @property
    def event_count(self) -> int:
        return len(self._events)

    def agent_summary(self, agent_id: AgentId) -> dict[str, Any]:
        """Statistics for a specific agent's participation."""
        agent_events = self._by_agent.get(agent_id, [])
        return {
            "agent_id": agent_id,
            "total_events": len(agent_events),
            "event_types": list({e.event_type for e in agent_events}),
            "first_event": agent_events[0].timestamp if agent_events else None,
            "last_event": agent_events[-1].timestamp if agent_events else None,
        }

    def timeline(self) -> list[dict[str, Any]]:
        """Return events as a chronological list of dicts for visualisation."""
        return [
            {
                "t": e.timestamp,
                "type": e.event_type,
                "agent": e.agent_id,
                "summary": e.summary,
            }
            for e in sorted(self._events, key=lambda x: x.timestamp)
        ]

    def persist(self, path: Path | str | None = None) -> Path:
        """Write all events to a JSON file."""
        target = Path(path) if path else self._persist_path
        if target is None:
            target = Path(f"audit_{self.session_id}.json")
        data = [e.model_dump() for e in self._events]
        target.write_text(json.dumps(data, indent=2, default=str))
        log.info("audit_persisted", path=str(target), events=len(data))
        return target

    @classmethod
    def load(cls, path: Path | str) -> AuditTrail:
        """Load events from a JSON file."""
        raw = json.loads(Path(path).read_text())
        trail = cls()
        for item in raw:
            event = AuditEvent.model_validate(item)
            trail._events.append(event)
            trail._by_type[event.event_type].append(event)
            if event.agent_id:
                trail._by_agent[event.agent_id].append(event)
        if trail._events:
            trail.session_id = trail._events[0].session_id
        return trail
