"""Tests for verdict.audit.trail."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from verdict.audit.trail import AuditEvent, AuditTrail
from verdict.types import EventType


class TestAuditTrail:
    def test_record_and_retrieve(self) -> None:
        trail = AuditTrail(session_id="test_session")
        trail.record(EventType.SESSION_START, summary="Started")
        trail.record(EventType.AGENT_REASONING, agent_id="a1", summary="Reasoning")
        assert trail.event_count == 2

    def test_query_by_type(self) -> None:
        trail = AuditTrail()
        trail.record(EventType.AGENT_REASONING, agent_id="a1")
        trail.record(EventType.VOTE_CAST, agent_id="a1")
        trail.record(EventType.AGENT_REASONING, agent_id="a2")
        results = trail.query(event_type=EventType.AGENT_REASONING)
        assert len(results) == 2

    def test_query_by_agent(self) -> None:
        trail = AuditTrail()
        trail.record(EventType.AGENT_REASONING, agent_id="a1")
        trail.record(EventType.AGENT_REASONING, agent_id="a2")
        trail.record(EventType.VOTE_CAST, agent_id="a1")
        results = trail.query(agent_id="a1")
        assert len(results) == 2

    def test_query_by_round(self) -> None:
        trail = AuditTrail()
        trail.record(EventType.PROTOCOL_ROUND, round_number=0)
        trail.record(EventType.PROTOCOL_ROUND, round_number=1)
        trail.record(EventType.PROTOCOL_ROUND, round_number=1)
        results = trail.query(round_number=1)
        assert len(results) == 2

    def test_query_combined_filters(self) -> None:
        trail = AuditTrail()
        trail.record(EventType.AGENT_REASONING, agent_id="a1", round_number=0)
        trail.record(EventType.AGENT_REASONING, agent_id="a1", round_number=1)
        trail.record(EventType.AGENT_REASONING, agent_id="a2", round_number=1)
        results = trail.query(event_type=EventType.AGENT_REASONING, agent_id="a1", round_number=1)
        assert len(results) == 1

    def test_agent_summary(self) -> None:
        trail = AuditTrail()
        trail.record(EventType.AGENT_REASONING, agent_id="a1")
        trail.record(EventType.AGENT_CONCLUSION, agent_id="a1")
        summary = trail.agent_summary("a1")
        assert summary["total_events"] == 2
        assert EventType.AGENT_REASONING in summary["event_types"]

    def test_timeline_ordered(self) -> None:
        trail = AuditTrail()
        trail.record(EventType.SESSION_START, summary="First")
        trail.record(EventType.SESSION_END, summary="Second")
        tl = trail.timeline()
        assert len(tl) == 2
        assert tl[0]["t"] <= tl[1]["t"]

    def test_persist_and_load(self) -> None:
        trail = AuditTrail(session_id="persist_test")
        trail.record(EventType.SESSION_START, summary="Hello")
        trail.record(EventType.AGENT_REASONING, agent_id="a1", summary="Thought")

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = trail.persist(f.name)

        loaded = AuditTrail.load(path)
        assert loaded.event_count == 2
        assert loaded.session_id == "persist_test"
        events = loaded.query(event_type=EventType.AGENT_REASONING)
        assert len(events) == 1
        assert events[0].agent_id == "a1"

    def test_events_immutable_copy(self) -> None:
        trail = AuditTrail()
        trail.record(EventType.SESSION_START)
        events = trail.events
        assert len(events) == 1
        events.clear()
        assert trail.event_count == 1  # Original unchanged

    def test_record_returns_event(self) -> None:
        trail = AuditTrail()
        event = trail.record(EventType.SESSION_START, summary="test", detail={"k": "v"})
        assert isinstance(event, AuditEvent)
        assert event.summary == "test"
        assert event.detail == {"k": "v"}
