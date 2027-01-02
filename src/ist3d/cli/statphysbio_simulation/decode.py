"""Decode one StatPhysBio acquisition with its sampling and fitting presets."""

import typer

from ist3d.cli.decode import _decode_command

app = typer.Typer(pretty_exceptions_enable=False)
decode_pixels = app.command()(_decode_command(simulation=True))


def main() -> None:
    """Run the simulation decoding CLI."""
    app()


if __name__ == "__main__":
    main()
