"""CLI entry point for the ist3d datastore viewer."""

from pathlib import Path

import typer

from ist3d.viewer import DatastoreViewer

app = typer.Typer()
app.pretty_exceptions_enable = False
VIEW_PATH_ARGUMENT = typer.Argument(
    None,
    help="Experiment root or istdatastore path. Opens a picker if omitted.",
)


@app.command()
def view(path: Path | None = VIEW_PATH_ARGUMENT) -> None:
    """
    Open a view-only ndv GUI for an ist3d datastore.

    Parameters
    ----------
    path : Path | None
        Experiment or datastore directory. Opens a picker when omitted.
    """
    DatastoreViewer(path).run()


def main() -> None:
    """Run the viewer CLI."""
    app()


if __name__ == "__main__":
    main()
