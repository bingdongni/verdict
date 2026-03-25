# Audit Trail

Every reasoning step, vote, belief update, and verification check is recorded in a structured audit trail. This is essential for compliance in regulated industries (finance, healthcare, legal).

## What Gets Recorded

- **Session lifecycle**: start, end, duration, total tokens
- **Agent reasoning**: each step in the reasoning chain with timestamps
- **Protocol rounds**: votes, consensus scores, convergence progress
- **Belief updates**: prior → posterior transitions
- **Objections**: concerns raised and responses
- **Verification**: each check result and health score
- **Errors**: any failures during deliberation

## Querying the Trail

```python
trail = AuditTrail(session_id="my_session")

# Query by event type
reasoning_events = trail.query(event_type=EventType.AGENT_REASONING)

# Query by agent
agent_events = trail.query(agent_id="bayesian_1")

# Query by round
round_2_events = trail.query(round_number=2)

# Combined filters
specific = trail.query(
    event_type=EventType.VOTE_CAST,
    agent_id="bayesian_1",
    round_number=3,
)
```

## Persistence

```python
# Save to JSON
trail.persist("audit_output.json")

# Load from JSON
trail = AuditTrail.load("audit_output.json")
```

## Timeline Visualisation

```python
timeline = trail.timeline()
# Returns: [{"t": timestamp, "type": event_type, "agent": id, "summary": text}, ...]
```

## Agent Summary

```python
summary = trail.agent_summary("bayesian_1")
# Returns: {"total_events": 12, "event_types": [...], "first_event": ..., "last_event": ...}
```
