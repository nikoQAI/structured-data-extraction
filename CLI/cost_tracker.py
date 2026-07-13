"""Token usage tracking and cost calculation for Claude API responses."""

from __future__ import annotations

from dataclasses import dataclass, field

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from config import INPUT_PRICE_PER_TOKEN, OUTPUT_PRICE_PER_TOKEN


@dataclass
class TurnUsage:
    """Token usage and cost for a single API turn."""

    input_tokens: int
    output_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def input_cost(self) -> float:
        return self.input_tokens * INPUT_PRICE_PER_TOKEN

    @property
    def output_cost(self) -> float:
        return self.output_tokens * OUTPUT_PRICE_PER_TOKEN

    @property
    def total_cost(self) -> float:
        return self.input_cost + self.output_cost


@dataclass
class CostTracker:
    """Accumulates per-turn and session-wide token usage and costs."""

    session_input_tokens: int = 0
    session_output_tokens: int = 0
    turn_count: int = 0
    turns: list[TurnUsage] = field(default_factory=list)

    @property
    def session_total_tokens(self) -> int:
        return self.session_input_tokens + self.session_output_tokens

    @property
    def session_input_cost(self) -> float:
        return self.session_input_tokens * INPUT_PRICE_PER_TOKEN

    @property
    def session_output_cost(self) -> float:
        return self.session_output_tokens * OUTPUT_PRICE_PER_TOKEN

    @property
    def session_total_cost(self) -> float:
        return self.session_input_cost + self.session_output_cost

    def record_turn(self, input_tokens: int, output_tokens: int) -> TurnUsage:
        """Record usage from a completed API response and return turn metrics."""
        turn = TurnUsage(input_tokens=input_tokens, output_tokens=output_tokens)
        self.turns.append(turn)
        self.turn_count += 1
        self.session_input_tokens += input_tokens
        self.session_output_tokens += output_tokens
        return turn

    def print_turn_summary(self, turn: TurnUsage, console: Console | None = None) -> None:
        """Print a rich panel summarizing the current turn and session totals."""
        console = console or Console()

        table = Table(show_header=True, header_style="bold cyan", expand=True)
        table.add_column("Metric", style="dim")
        table.add_column("This Turn", justify="right")
        table.add_column("Session Total", justify="right")

        table.add_row(
            "Input Tokens",
            f"{turn.input_tokens:,}",
            f"{self.session_input_tokens:,}",
        )
        table.add_row(
            "Output Tokens",
            f"{turn.output_tokens:,}",
            f"{self.session_output_tokens:,}",
        )
        table.add_row(
            "Total Tokens",
            f"{turn.total_tokens:,}",
            f"{self.session_total_tokens:,}",
        )
        table.add_row("", "", "")
        table.add_row(
            "Input Cost",
            f"${turn.input_cost:.6f}",
            f"${self.session_input_cost:.6f}",
        )
        table.add_row(
            "Output Cost",
            f"${turn.output_cost:.6f}",
            f"${self.session_output_cost:.6f}",
        )
        table.add_row(
            "Total Cost",
            f"[bold green]${turn.total_cost:.6f}[/bold green]",
            f"[bold green]${self.session_total_cost:.6f}[/bold green]",
        )

        console.print()
        console.print(
            Panel(
                table,
                title=f"[bold]Token Usage & Cost — Turn #{self.turn_count}[/bold]",
                border_style="blue",
            )
        )
