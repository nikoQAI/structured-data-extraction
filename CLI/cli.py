#!/usr/bin/env python3
"""Terminal CLI for codebase Q&A and structured document extraction."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import anthropic
from anthropic import Anthropic
from dotenv import load_dotenv
from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.spinner import Spinner
from rich.syntax import Syntax
from rich.text import Text

from config import (
    EXTRACTION_SCHEMA_PATH,
    INVALID_REPO_LINK_MESSAGE,
    MAX_OUTPUT_TOKENS,
    MODEL_ID,
    REPO_HINT_MESSAGE,
    SYSTEM_PROMPT_TEMPLATE,
)
from cost_tracker import CostTracker
from document_loader import DocumentLoadError, load_document
from extractor import ExtractionError, extract_structured_data
from repo_downloader import (
    InvalidRepoLinkError,
    RepoDownloadError,
    clone_repository,
    extract_repo_url,
    normalize_repo_url,
)
from repo_parser import RepoParseError, build_codebase_context, get_context_stats
from schema_validator import load_json_schema, validate_extraction

# Load .env from CLI/ or project root
_project_root = Path(__file__).resolve().parent.parent
load_dotenv(_project_root / ".env")
load_dotenv(Path(__file__).resolve().parent / ".env")

console = Console()
error_console = Console(stderr=True)

EXIT_COMMANDS = frozenset({"exit", "quit", "q"})


def create_anthropic_client() -> Anthropic:
    """Create Anthropic client with optional custom base URL."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Create a .env file or export the variable."
        )

    kwargs: dict[str, Any] = {"api_key": api_key}
    base_url = os.environ.get("ANTHROPIC_BASE_URL")
    if base_url:
        kwargs["base_url"] = base_url
    return Anthropic(**kwargs)


def print_welcome() -> None:
    """Display the startup welcome screen."""
    banner = Text.from_markup(
        "[bold cyan]Codebase Q&A CLI[/bold cyan]\n"
        "[dim]Ask natural-language questions about any public GitHub repository[/dim]"
    )
    console.print()
    console.print(Panel(banner, border_style="cyan", padding=(1, 2)))
    console.print()
    console.print(f"[yellow]{REPO_HINT_MESSAGE}[/yellow]")
    console.print()


def resolve_repo_url(cli_arg: str | None) -> str | None:
    """Prompt until a valid GitHub owner/repo URL is provided."""
    if cli_arg:
        canonical = extract_repo_url(normalize_repo_url(cli_arg))
        if canonical:
            return canonical
        console.print(f"[yellow]{INVALID_REPO_LINK_MESSAGE}[/yellow]")
        console.print()

    while True:
        console.print("[bold]Enter a public GitHub repository URL:[/bold]")
        try:
            url = console.input("[cyan]URL[/cyan] > ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye![/dim]")
            return None

        if not url:
            continue

        if url.lower() in EXIT_COMMANDS:
            console.print("[dim]Goodbye![/dim]")
            return None

        canonical = extract_repo_url(normalize_repo_url(url))
        if canonical:
            return canonical

        console.print(f"[yellow]{INVALID_REPO_LINK_MESSAGE}[/yellow]")
        console.print()


def build_system_prompt(codebase_context: str) -> str:
    """Embed parsed codebase XML into the system prompt."""
    return SYSTEM_PROMPT_TEMPLATE.format(codebase_context=codebase_context)


def setup_repository(url: str) -> tuple[Any, Path, str]:
    """Clone and parse a repository."""
    with console.status("[bold green]Cloning repository...[/bold green]", spinner="dots"):
        temp_dir, repo_path = clone_repository(url)

    with console.status("[bold green]Parsing codebase...[/bold green]", spinner="dots"):
        stats = get_context_stats(repo_path)
        codebase_context = build_codebase_context(repo_path)
        system_prompt = build_system_prompt(codebase_context)

    console.print(
        f"[green]Ready![/green] Loaded [bold]{stats['file_count']}[/bold] files "
        f"({stats['total_chars']:,} characters of context)."
    )
    console.print(
        "[dim]Type your questions below. Use 'exit', 'quit', or Ctrl+C to leave.[/dim]\n"
    )

    return temp_dir, repo_path, system_prompt


def stream_response(
    client: Anthropic,
    system_prompt: str,
    message_history: list[dict[str, str]],
) -> tuple[str, int, int]:
    """Stream Claude's response and return (full_text, input_tokens, output_tokens)."""
    accumulated = ""
    input_tokens = 0
    output_tokens = 0

    markdown = Markdown("")
    spinner = Spinner("dots", text=Text(" Thinking...", style="dim"))

    try:
        with client.messages.stream(
            model=MODEL_ID,
            max_tokens=MAX_OUTPUT_TOKENS,
            system=system_prompt,
            messages=message_history,
        ) as stream:
            with Live(
                Group(spinner, markdown),
                console=console,
                refresh_per_second=12,
                transient=False,
            ) as live:
                for text in stream.text_stream:
                    accumulated += text
                    markdown = Markdown(accumulated)
                    live.update(Group(markdown))

            final_message = stream.get_final_message()
            input_tokens = final_message.usage.input_tokens
            output_tokens = final_message.usage.output_tokens

    except KeyboardInterrupt:
        console.print("\n[yellow]Response interrupted.[/yellow]")
        if not accumulated:
            return "", 0, 0
        return accumulated, 0, 0

    return accumulated, input_tokens, output_tokens


def handle_api_error(exc: Exception) -> None:
    """Print a user-friendly message for Anthropic API errors."""
    if isinstance(exc, anthropic.RateLimitError):
        error_console.print(
            "[bold red]Rate limit exceeded.[/bold red] "
            "Please wait a moment and try again."
        )
    elif isinstance(exc, anthropic.APITimeoutError):
        error_console.print(
            "[bold red]Request timed out.[/bold red] "
            "The API did not respond in time. Please try again."
        )
    elif isinstance(exc, anthropic.APIError):
        error_console.print(
            f"[bold red]API error:[/bold red] {exc.message}"
            if hasattr(exc, "message")
            else f"[bold red]API error:[/bold red] {exc}"
        )
    else:
        error_console.print(f"[bold red]Unexpected error:[/bold red] {exc}")


def run_chat_loop(
    client: Anthropic,
    system_prompt: str,
    cost_tracker: CostTracker,
) -> None:
    """Interactive multi-turn REPL for codebase Q&A."""
    message_history: list[dict[str, str]] = []

    while True:
        try:
            user_input = console.input("[bold cyan]You[/bold cyan] > ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not user_input:
            continue

        if user_input.lower() in EXIT_COMMANDS:
            console.print("[dim]Goodbye![/dim]")
            break

        message_history.append({"role": "user", "content": user_input})

        console.print()
        console.print("[bold magenta]Assistant[/bold magenta]")

        try:
            response_text, input_tokens, output_tokens = stream_response(
                client, system_prompt, message_history
            )
        except (
            anthropic.APIError,
            anthropic.APITimeoutError,
            anthropic.RateLimitError,
        ) as exc:
            handle_api_error(exc)
            message_history.pop()
            continue
        except Exception as exc:
            handle_api_error(exc)
            message_history.pop()
            continue

        if not response_text:
            message_history.pop()
            console.print()
            continue

        message_history.append({"role": "assistant", "content": response_text})

        if input_tokens or output_tokens:
            turn = cost_tracker.record_turn(input_tokens, output_tokens)
            cost_tracker.print_turn_summary(turn, console)

        console.print()


def run_qa_command(args: argparse.Namespace) -> int:
    """Run the GitHub codebase Q&A mode."""
    print_welcome()

    try:
        client = create_anthropic_client()
    except RuntimeError as exc:
        error_console.print(f"[bold red]Error:[/bold red] {exc}")
        return 1

    repo_url = resolve_repo_url(args.url)
    if not repo_url:
        return 0

    temp_dir = None
    while True:
        try:
            temp_dir, _repo_path, system_prompt = setup_repository(repo_url)
            break
        except InvalidRepoLinkError:
            console.print(f"[yellow]{INVALID_REPO_LINK_MESSAGE}[/yellow]")
            console.print()
            repo_url = resolve_repo_url(None)
            if not repo_url:
                return 0
        except RepoDownloadError as exc:
            error_console.print(f"[bold red]Clone failed:[/bold red] {exc}")
            console.print()
            repo_url = resolve_repo_url(None)
            if not repo_url:
                return 0
        except RepoParseError as exc:
            error_console.print(f"[bold red]Parse failed:[/bold red] {exc}")
            return 1

    cost_tracker = CostTracker()

    try:
        run_chat_loop(client, system_prompt, cost_tracker)
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()

    if cost_tracker.turn_count > 0:
        console.print(
            Panel(
                f"[bold]Session complete.[/bold] "
                f"{cost_tracker.turn_count} turn(s), "
                f"{cost_tracker.session_total_tokens:,} total tokens, "
                f"[green]${cost_tracker.session_total_cost:.6f}[/green] total cost.",
                border_style="dim",
            )
        )

    return 0


def _print_extraction_summary(result_data: dict[str, Any], valid: bool) -> None:
    entities = result_data.get("entities", [])
    dates = result_data.get("dates", [])
    relationships = result_data.get("relationships", [])
    status = result_data.get("metadata", {}).get("validation_status", "unknown")

    status_color = "green" if valid else "yellow"
    console.print(
        Panel(
            f"[bold]Extraction complete[/bold]\n"
            f"Status: [{status_color}]{status}[/{status_color}]\n"
            f"Entities: {len(entities)} | Dates: {len(dates)} | "
            f"Relationships: {len(relationships)}",
            border_style=status_color,
        )
    )


def run_extract_command(args: argparse.Namespace) -> int:
    """Run structured extraction on a PDF, web page, or text/HTML file."""
    schema_path = Path(args.schema) if args.schema else EXTRACTION_SCHEMA_PATH

    try:
        client = create_anthropic_client()
    except RuntimeError as exc:
        error_console.print(f"[bold red]Error:[/bold red] {exc}")
        return 1

    with console.status("[bold green]Loading document...[/bold green]", spinner="dots"):
        try:
            doc = load_document(args.source)
        except DocumentLoadError as exc:
            error_console.print(f"[bold red]Load failed:[/bold red] {exc}")
            return 1

    console.print(
        f"[green]Loaded[/green] {doc.source_type} document "
        f"({len(doc.text):,} characters)"
    )
    if doc.warnings:
        for warning in doc.warnings:
            console.print(f"[yellow]Warning:[/yellow] {warning}")

    with console.status("[bold green]Extracting structured data...[/bold green]", spinner="dots"):
        try:
            response = extract_structured_data(client, doc, schema_path)
        except ExtractionError as exc:
            handle_api_error(exc)
            return 1

    output_json = json.dumps(response.data, indent=2, ensure_ascii=False)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(output_json + "\n", encoding="utf-8")
        console.print(f"[green]Wrote[/green] {output_path}")
    else:
        console.print(Syntax(output_json, "json", theme="monokai", word_wrap=True))

    _print_extraction_summary(response.data, response.valid)

    if response.warnings:
        console.print("\n[bold]Warnings:[/bold]")
        for warning in response.warnings:
            console.print(f"  [yellow]-[/yellow] {warning}")

    if response.input_tokens or response.output_tokens:
        cost_tracker = CostTracker()
        turn = cost_tracker.record_turn(response.input_tokens, response.output_tokens)
        cost_tracker.print_turn_summary(turn, console)

    return 0 if response.valid else 1


def run_validate_command(args: argparse.Namespace) -> int:
    """Validate a JSON file against the extraction schema."""
    schema_path = Path(args.schema) if args.schema else EXTRACTION_SCHEMA_PATH
    json_path = Path(args.file)

    if not json_path.exists():
        error_console.print(f"[bold red]File not found:[/bold red] {json_path}")
        return 1

    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        error_console.print(f"[bold red]Invalid JSON:[/bold red] {exc.msg}")
        return 1

    outcome = validate_extraction(data, schema_path)
    if outcome.valid:
        console.print("[green]Valid[/green] — file conforms to extraction schema.")
        return 0

    console.print("[red]Invalid[/red] — validation errors:")
    for err in outcome.errors:
        console.print(f"  [red]-[/red] {err}")
    return 1


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser with subcommands."""
    parser = argparse.ArgumentParser(
        description="Codebase Q&A and structured document extraction CLI",
    )
    subparsers = parser.add_subparsers(dest="command")

    qa_parser = subparsers.add_parser("qa", help="Ask questions about a GitHub repository")
    qa_parser.add_argument("url", nargs="?", help="Public GitHub repository URL")

    extract_parser = subparsers.add_parser(
        "extract",
        help="Extract structured entities, dates, and relationships from a document",
    )
    extract_parser.add_argument(
        "source",
        help="PDF path, local HTML/txt file, or http(s) URL",
    )
    extract_parser.add_argument(
        "--output",
        "-o",
        help="Write JSON output to this file",
    )
    extract_parser.add_argument(
        "--schema",
        help="Path to JSON schema (default: CLI/schemas/extraction_schema.json)",
    )

    validate_parser = subparsers.add_parser(
        "validate",
        help="Validate an extraction JSON file against the schema",
    )
    validate_parser.add_argument("file", help="JSON file to validate")
    validate_parser.add_argument(
        "--schema",
        help="Path to JSON schema (default: CLI/schemas/extraction_schema.json)",
    )

    return parser


def main() -> int:
    """Entry point for the CLI application."""
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "qa":
        return run_qa_command(args)
    if args.command == "extract":
        return run_extract_command(args)
    if args.command == "validate":
        return run_validate_command(args)

    # Default: show help (or treat bare GitHub URL as qa for backward compatibility)
    if len(sys.argv) > 1 and sys.argv[1].startswith("http"):
        legacy_args = argparse.Namespace(command="qa", url=sys.argv[1])
        return run_qa_command(legacy_args)

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
