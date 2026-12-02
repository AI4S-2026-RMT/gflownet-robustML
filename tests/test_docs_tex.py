"""The committed LaTeX docs must match what ``docs/tex/build.py`` generates from the Markdown."""

from __future__ import annotations

import importlib.util
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "docs" / "tex"


def _build():
    spec = importlib.util.spec_from_file_location("docs_tex_build", TEX / "build.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tex_is_up_to_date() -> None:
    stale = [
        name
        for name, content in _build().outputs().items()
        if not (TEX / name).is_file() or (TEX / name).read_text() != content
    ]
    assert not stale, f"rerun `python docs/tex/build.py`; stale: {stale}"


def test_converter_handles_the_markdown_subset() -> None:
    convert = _build().Converter("demo")
    lines = convert.blocks(
        [
            "# Title",
            "",
            "Text with $\\tau=0.5$, `a_b`, **bold *it*** and 50% & [link](other.md#setup).",
            "",
            "| A | B |",
            "|---|---:|",
            "| $x$ | 1 |",
            "",
            "1. item",
            "   continued",
            "",
            "   $$y=1$$",
            "- next",
        ]
    )
    text = "\n".join(lines)
    assert r"\section{Title}\label{doc:demo}" in text
    assert r"$\tau=0.5$" in text and r"\texttt{a\_\allowbreak{}b}" in text
    assert r"\textbf{bold \emph{it}}" in text and r"50\% \&" in text
    assert r"\hyperref[other:setup]{link}" in text
    assert r"\begin{longtable}{lr}" in text and r"$x$ & 1 \\" in text
    assert "\\item item\ncontinued\n\n\\[\ny=1\n\\]" in text
    assert text.index(r"\end{enumerate}") < text.index(r"\begin{itemize}")
