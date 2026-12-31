"""Typeset the simulation tables at the manuscript's print width."""

import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd


def tex(text: str) -> str:
    """Typeset units, decoder names and mathematical labels.

    Parameters
    ----------
    text : str
        Column heading, cell or caption in manuscript text.
    """
    text = text.replace("%", r"\%").replace("F₁", r"$\mathrm{F}_1$")
    text = text.replace("L₂", r"$L_2$").replace("e⁻", r"$\mathrm{e}^{-}$")
    text = text.replace("Spacing (µm)", r"Spacing (\unit{\micro\meter})")
    text = text.replace("Time (s)", r"Time (\unit{\second})")
    text = re.sub(r"(\d+(?:\.\d+)?) µm", r"\\qty{\1}{\\micro\\meter}", text)
    text = re.sub(r"(\d+) nm", r"\\qty{\1}{\\nano\\meter}", text)
    text = re.sub(r"(\d+)\N{MULTIPLICATION SIGN}", r"\\qty{\1}{\\times}", text)
    text = text.replace("\N{EN DASH}", "--").replace("\N{MINUS SIGN}", "$-$")
    if text in ("ist3d-iterative", "ist3d-CoSiD", "Serval-CoSiD"):
        return rf"\texttt{{{text}}}"
    return re.sub(r"^(\d+\.) ", r"\\makebox[1.4em][r]{\1}\\enspace ", text)


def write_table(
    path: Path,
    data: pd.DataFrame,
    display: pd.DataFrame,
    alignment: str,
    title: str,
    caption: str,
    *,
    rules: tuple[int, ...] = (),
) -> None:
    """Save full-precision CSV and matching Markdown, LaTeX and PDF tables.

    Parameters
    ----------
    path : Path
        Table path without extension.
    data : pandas.DataFrame
        Unrounded scores or individual tuning measurements.
    display : pandas.DataFrame
        Formatted cells in print order with column headings.
    alignment : str
        LaTeX column alignment, one character per column.
    title, caption : str
        Bold heading and explanatory text below the table.
    rules : tuple of int, default ()
        Zero-based row indices at which a new group starts.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path.with_suffix(".csv"), index=False)
    header = list(display.columns)
    rows = display.astype(str).values.tolist()
    align = {"l": ":---", "r": "---:", "c": ":---:"}
    md = [header, [align[k] for k in alignment], *rows]
    path.with_suffix(".md").write_text(
        "".join("| " + " | ".join(row) + " |\n" for row in md)
        + f"\n**{title}**. {caption}\n"
    )
    columns = list(map(tex, header))
    if alignment == "lccc":
        columns[0] = rf"\makebox[0.34\linewidth][l]{{{columns[0]}}}"
        columns[1:] = [rf"\makebox[0.20\linewidth]{{{v}}}" for v in columns[1:]]
    lines = [
        r"\begin{table*}[!ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2pt}",
        r"\renewcommand{\arraystretch}{1.22}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + alignment + "@{}}",
        r"\hline",
        " & ".join(columns) + r" \\",
        r"\hline",
    ]
    for i, row in enumerate(rows):
        if i in rules:
            lines.append(r"\hline")
        lines.append(" & ".join(map(tex, row)) + r" \\")
    lines.extend(
        [
            r"\hline",
            r"\end{tabular*}",
            rf"\caption{{\textbf{{{tex(title)}}}. {tex(caption)}}}",
            rf"\label{{tab:{path.name.replace('_', '-')}}}",
            r"\end{table*}",
        ]
    )
    source = "\n".join(lines) + "\n"
    path.with_suffix(".tex").write_text(source)
    with TemporaryDirectory() as tmp:
        template = Path(__file__).with_suffix(".tex").read_text()
        (Path(tmp) / "table.tex").write_text(template.replace("%TABLE%", source))
        process = subprocess.run(
            [
                "pdflatex",
                "-no-shell-escape",
                "-halt-on-error",
                "-interaction=nonstopmode",
                "table.tex",
            ],
            cwd=tmp,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if process.returncode or "Overfull " in process.stdout:
            raise RuntimeError(process.stdout[-3000:])
        path.with_suffix(".pdf").write_bytes((Path(tmp) / "table.pdf").read_bytes())
