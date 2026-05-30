"""CLI entry point for the customer service data analyst agent."""

from __future__ import annotations

import argparse

from src.cli import run_cli


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Run the customer service data analyst agent CLI."
    )
    parser.add_argument(
        "--session",
        default="default",
        help="Conversation session ID used for persistent LangGraph checkpoints.",
    )
    parser.add_argument(
        "--user",
        default=None,
        help="User ID for persistent profile memory. Defaults to the session ID.",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=None,
        help="Maximum ReAct iterations. Values are clamped to 10-15.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the CLI."""

    args = parse_args()
    run_cli(
        session_id=args.session,
        user_id=args.user,
        max_iterations=args.max_iterations,
    )


if __name__ == "__main__":
    main()
