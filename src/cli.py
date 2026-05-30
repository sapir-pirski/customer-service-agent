"""Interactive command-line interface for the dataset analyst agent."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel

from src.agent import CustomerServiceAgent
from src.config import ConfigurationError


def run_cli(
    *,
    session_id: str = "default",
    user_id: str | None = None,
    max_iterations: int | None = None,
) -> None:
    """Run the interactive CLI loop."""

    console = Console()
    effective_user_id = user_id or session_id
    try:
        agent = CustomerServiceAgent(max_iterations=max_iterations)
    except ConfigurationError as exc:
        console.print(f"[red]{exc}[/red]")
        return

    console.print(
        Panel.fit(
            "Customer Service Data Analyst Agent\n"
            f"Session: {session_id}\n"
            f"User: {effective_user_id}\n"
            "Type 'exit' to quit.",
            title="LangGraph ReAct CLI",
        )
    )

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nGoodbye.")
            return

        if user_input.lower() in {"exit", "quit", "q"}:
            console.print("Goodbye.")
            return
        if not user_input:
            continue

        result = agent.invoke(
            user_input, session_id=session_id, user_id=effective_user_id
        )

        console.print("\n[bold cyan]Reasoning steps[/bold cyan]")
        for index, step in enumerate(result["reasoning_steps"], start=1):
            console.print(f"[bold]{index}. {step['title']}[/bold]")
            console.print(step["detail"])

        console.print("\n[bold green]Final answer[/bold green]")
        console.print(result["answer"])
