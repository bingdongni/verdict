"""Verdict CLI — run decisions from the command line."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from verdict._version import __version__

app = typer.Typer(
    name="verdict",
    help="Verifiable Multi-Agent Decision Reasoning Engine",
    no_args_is_help=True,
)
console = Console()


@app.command()
def version() -> None:
    """Print the installed verdict version."""
    console.print(f"verdict {__version__}")


@app.command()
def run(
    decision_file: Path = typer.Argument(..., help="Path to a decision JSON/YAML file"),
    model: str = typer.Option("openai/gpt-4o", help="LLM model identifier"),
    agents: str = typer.Option("bayesian,devils_advocate", help="Comma-separated agent types"),
    protocol: str = typer.Option("structured_debate", help="Deliberation protocol"),
    max_rounds: int = typer.Option(3, help="Maximum protocol rounds"),
    output: Path | None = typer.Option(None, help="Write result JSON to this path"),
) -> None:
    """Run a decision deliberation from a file."""
    from verdict.agents.base import agent_registry
    from verdict.core.decision import Decision
    from verdict.protocols.base import protocol_registry
    from verdict.tribunal import Tribunal

    if decision_file.suffix in (".yml", ".yaml"):
        decision = Decision.from_yaml(decision_file)
    else:
        decision = Decision.from_json(decision_file)

    agent_list = []
    for atype in agents.split(","):
        atype = atype.strip()
        agent_list.append(agent_registry.create(atype, model=model))

    proto = protocol_registry.create(protocol, max_rounds=max_rounds)
    tribunal = Tribunal(agents=agent_list, protocol=proto)

    console.print(Panel(f"[bold]{decision.name}[/bold]\n{decision.description}", title="Decision"))
    console.print(f"Agents: {[a.agent_id for a in agent_list]}")
    console.print(f"Protocol: {proto.protocol_id} (max {max_rounds} rounds)")

    with console.status("Deliberating..."):
        result = asyncio.run(tribunal.deliberate(decision))

    table = Table(title="Result")
    table.add_column("Field", style="bold")
    table.add_column("Value")
    table.add_row("Recommendation", result.recommendation)
    table.add_row("Confidence", f"{result.confidence:.1%}")
    table.add_row("Verification", f"{result.verification.health_score:.1%}")
    table.add_row("Rounds", str(result.protocol_result.rounds_used))
    table.add_row("Tokens", f"{result.total_tokens:,}")
    table.add_row("Latency", f"{result.latency_ms:.0f}ms")
    console.print(table)

    if result.memo.key_dissent:
        console.print(Panel("\n".join(result.memo.key_dissent), title="Dissent"))

    if output:
        output.write_text(result.model_dump_json(indent=2))
        console.print(f"Result written to {output}")


@app.command()
def agents() -> None:
    """List all registered agent types."""
    from verdict.agents.base import agent_registry
    # Trigger registrations by importing
    import verdict.agents  # noqa: F401

    table = Table(title="Available Agents")
    table.add_column("Type", style="bold")
    for name in agent_registry.available:
        table.add_row(name)
    console.print(table)


@app.command()
def protocols() -> None:
    """List all registered protocol types."""
    from verdict.protocols.base import protocol_registry
    import verdict.protocols  # noqa: F401

    table = Table(title="Available Protocols")
    table.add_column("Type", style="bold")
    for name in protocol_registry.available:
        table.add_row(name)
    console.print(table)


@app.command()
def validate(decision_file: Path = typer.Argument(..., help="Decision file to validate")) -> None:
    """Validate a decision file without running deliberation."""
    from verdict.core.decision import Decision

    try:
        if decision_file.suffix in (".yml", ".yaml"):
            decision = Decision.from_yaml(decision_file)
        else:
            decision = Decision.from_json(decision_file)
        console.print(f"[green]Valid[/green]: {decision.name}")
        console.print(f"  Options: {decision.option_names}")
        console.print(f"  Objectives: {[o.name for o in decision.objectives]}")
        console.print(f"  Stakeholders: {[s.name for s in decision.stakeholders]}")
        feasible = decision.feasible_options()
        console.print(f"  Feasible options: {[o.name for o in feasible]}/{len(decision.options)}")
    except Exception as exc:
        console.print(f"[red]Invalid[/red]: {exc}")
        raise typer.Exit(code=1) from exc


if __name__ == "__main__":
    app()
