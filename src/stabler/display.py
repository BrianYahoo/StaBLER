"""Transient terminal display. Non-interactive calls remain silent."""

from contextlib import contextmanager

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)


@contextmanager
def progress(label, total, enabled):
    console = Console(stderr=True)
    if not enabled or not console.is_terminal:
        yield lambda *args: None
        return
    with Progress(
        SpinnerColumn("dots", style="cyan"),
        TextColumn("[bold cyan]{task.description}"),
        BarColumn(bar_width=None, complete_style="dark_cyan", finished_style="green"),
        MofNCompleteColumn(),
        TextColumn("{task.fields[detail]}"),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
        expand=True,
    ) as display:
        task = display.add_task(label, total=total, detail="")

        def update(index, detail=""):
            display.update(task, completed=index, detail=detail)

        yield update
