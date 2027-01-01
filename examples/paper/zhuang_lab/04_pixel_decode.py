"""Run the paper's paired decodes on the segmented Zhuang datastore."""

import sys
from pathlib import Path
from typing import Literal

import typer

from ist3d import istDatastore, istDecode
from ist3d.utils.dataio import resolve_datastore_path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from decode import run

app = typer.Typer(pretty_exceptions_enable=False)


@app.command()
def main(
    root_path: Path,
    reprocess_existing: bool = False,
    decoder: Literal["iterative", "cosid"] = "iterative",
) -> None:
    """Fit the selected decoder and assign both spot sets to existing cells.

    Parameters
    ----------
    root_path : Path
        Zhuang experiment or datastore directory.
    reprocess_existing : bool, default=False
        Repeat only filtering and cell assignment for both named runs.
    decoder : {'iterative', 'cosid'}, default 'iterative'
        Decoding strategy.
    """
    path = resolve_datastore_path(root_path)
    if reprocess_existing:
        ds = istDatastore(path)
        for area in (3, 2):
            istDecode(
                ds,
                merfish_bits=ds.num_bits,
                decoder=decoder,
                decode_run_key=f"{decoder}-{area}px",
            ).optimize_filtering()
        return
    if decoder == "cosid":
        from penalties import search

        search("zhuang", path.parent, path.parent / "elife-90029-fig2-data1-v1.xlsx")
    run("zhuang", path.parent, decoder)


if __name__ == "__main__":
    app()
