"""MCP Server exposing Verdict's core capabilities as tools.

This allows Claude Desktop, Cursor, and other MCP-compatible clients
to invoke Verdict's deliberation engine directly.

Start with::

    python -m verdict.integrations.mcp_server.server
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from verdict._version import __version__
from verdict.agents.base import agent_registry
from verdict.core.decision import Decision
from verdict.logging import get_logger
from verdict.protocols.base import protocol_registry

log = get_logger(__name__)

TOOL_DEFINITIONS = [
    {
        "name": "verdict_deliberate",
        "description": (
            "Run a multi-agent deliberation on a decision problem. "
            "Returns a verified recommendation with confidence score, "
            "audit trail, and executive memo."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "decision_json": {
                    "type": "string",
                    "description": "JSON string of a Verdict Decision object",
                },
                "agents": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Agent types to use (e.g. ['bayesian', 'devils_advocate'])",
                    "default": ["bayesian", "devils_advocate"],
                },
                "protocol": {
                    "type": "string",
                    "description": "Deliberation protocol (e.g. 'structured_debate')",
                    "default": "structured_debate",
                },
                "model": {
                    "type": "string",
                    "description": "LLM model identifier",
                    "default": "openai/gpt-4o",
                },
            },
            "required": ["decision_json"],
        },
    },
    {
        "name": "verdict_validate",
        "description": "Validate a decision definition without running deliberation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "decision_json": {
                    "type": "string",
                    "description": "JSON string of a Verdict Decision object",
                },
            },
            "required": ["decision_json"],
        },
    },
    {
        "name": "verdict_list_agents",
        "description": "List all available reasoning agent types.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "verdict_list_protocols",
        "description": "List all available deliberation protocols.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


async def handle_tool_call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Dispatch an MCP tool call to the appropriate handler.

    Args:
        name: Tool name from the MCP request.
        arguments: Tool arguments.

    Returns:
        Result dict to be returned to the MCP client.
    """
    import verdict.agents  # noqa: F401
    import verdict.protocols  # noqa: F401

    if name == "verdict_deliberate":
        return await _handle_deliberate(arguments)
    elif name == "verdict_validate":
        return _handle_validate(arguments)
    elif name == "verdict_list_agents":
        return {"agents": agent_registry.available}
    elif name == "verdict_list_protocols":
        return {"protocols": protocol_registry.available}
    else:
        return {"error": f"Unknown tool: {name}"}


async def _handle_deliberate(args: dict[str, Any]) -> dict[str, Any]:
    from verdict.tribunal import Tribunal

    try:
        decision_data = json.loads(args["decision_json"])
        decision = Decision.model_validate(decision_data)
    except Exception as exc:
        return {"error": f"Invalid decision: {exc}"}

    model = args.get("model", "openai/gpt-4o")
    agent_types = args.get("agents", ["bayesian", "devils_advocate"])
    protocol_type = args.get("protocol", "structured_debate")

    agent_list = []
    for atype in agent_types:
        try:
            agent_list.append(agent_registry.create(atype, model=model))
        except KeyError:
            return {"error": f"Unknown agent type: {atype}"}

    try:
        proto = protocol_registry.create(protocol_type)
    except KeyError:
        return {"error": f"Unknown protocol: {protocol_type}"}

    tribunal = Tribunal(agents=agent_list, protocol=proto)

    try:
        result = await tribunal.deliberate(decision)
    except Exception as exc:
        return {"error": f"Deliberation failed: {exc}"}

    return {
        "session_id": result.session_id,
        "recommendation": result.recommendation,
        "confidence": round(result.confidence, 3),
        "verification_score": round(result.verification.health_score, 3),
        "memo": result.memo.to_markdown(),
        "total_tokens": result.total_tokens,
        "dissent": result.memo.key_dissent,
    }


def _handle_validate(args: dict[str, Any]) -> dict[str, Any]:
    try:
        decision_data = json.loads(args["decision_json"])
        d = Decision.model_validate(decision_data)
        return {
            "valid": True,
            "name": d.name,
            "options": d.option_names,
            "objectives": [o.name for o in d.objectives],
            "stakeholders": [s.name for s in d.stakeholders],
        }
    except Exception as exc:
        return {"valid": False, "error": str(exc)}


def run_stdio_server() -> None:
    """Run the MCP server over stdin/stdout (standard MCP transport).

    This function blocks until the client disconnects.
    """
    import sys

    log.info("mcp_server_starting", version=__version__)

    async def _serve() -> None:
        reader = asyncio.StreamReader()
        protocol = asyncio.StreamReaderProtocol(reader)
        await asyncio.get_event_loop().connect_read_pipe(lambda: protocol, sys.stdin)

        while True:
            line = await reader.readline()
            if not line:
                break
            try:
                request = json.loads(line.decode())
            except json.JSONDecodeError:
                continue

            method = request.get("method", "")
            req_id = request.get("id")

            if method == "initialize":
                response = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {
                            "name": "verdict",
                            "version": __version__,
                        },
                    },
                }
            elif method == "tools/list":
                response = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"tools": TOOL_DEFINITIONS},
                }
            elif method == "tools/call":
                params = request.get("params", {})
                tool_name = params.get("name", "")
                tool_args = params.get("arguments", {})
                result = await handle_tool_call(tool_name, tool_args)
                response = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {"type": "text", "text": json.dumps(result, indent=2)}
                        ]
                    },
                }
            else:
                response = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }

            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()

    asyncio.run(_serve())


if __name__ == "__main__":
    run_stdio_server()
