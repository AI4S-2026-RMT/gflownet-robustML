"""Generate LaTeX versions of the Markdown docs: ``docs/tex/<name>.tex`` plus ``main.tex``.

Run from the repository root with ``python docs/tex/build.py``; it needs only the standard
library. The Markdown files stay the source of truth (they render on GitHub); rerun this
script after editing them and commit both. Compile with ``pdflatex main.tex`` (twice, for the
table of contents) inside ``docs/tex/``, or upload the folder to Overleaf.

The converter covers the Markdown subset the docs use: ATX headings, paragraphs, bullet and
numbered lists (with indented continuation blocks), pipe tables, fenced code, inline
``$...$`` and display ``$$...$$`` maths (already LaTeX, copied verbatim), links, inline
code, bold and italic. Links between docs become cross-references in the combined PDF;
links to repository files become footnotes with the path.
"""

from __future__ import annotations

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent
ORDER = [
    "spec_6_1",
    "experiments_6_1",
    "results_6_1",
    "imdb_restricted",
    "imdb_medium",
    "imdb_large",
    "imdb_full",
]
SECTIONS = ["section", "subsection", "subsubsection", "paragraph"]
TEXT_ESCAPES = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"$\sim$",
    "^": r"\textasciicircum{}",
    "$": r"\$",
    "<": r"\textless{}",
    ">": r"\textgreater{}",
}
PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage[a4paper,margin=2.2cm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{longtable,booktabs,array}
\usepackage[nosep]{enumitem}
\usepackage{fvextra}
\usepackage{xurl}
\usepackage[colorlinks,linkcolor=blue!50!black,urlcolor=blue!50!black]{hyperref}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0.5em}
\setcounter{tocdepth}{1}
\fvset{breaklines,breakanywhere,fontsize=\small}

\title{gflownet-robustML: specification, protocols and results}
\date{}

\begin{document}
\maketitle
\tableofcontents
"""


def slug(text: str) -> str:
    """GitHub's heading anchor: lowercase, punctuation dropped, spaces to hyphens."""
    text = re.sub(r"[`*$\\]", "", text.strip().lower())
    return re.sub(r"\s", "-", re.sub(r"[^\w\s-]", "", text))


def escape(text: str) -> str:
    return "".join(TEXT_ESCAPES.get(c, c) for c in text)


def code(text: str) -> str:
    """Inline code: monospace, breakable after path separators."""
    out = escape(text)
    for sep in ("/", r"\_", "."):
        out = out.replace(sep, sep + r"\allowbreak{}")
    return r"\texttt{" + out + "}"


class Converter:
    def __init__(self, name: str) -> None:
        self.name = name

    # ------------------------------------------------------------------ inline
    def link(self, text: str, url: str) -> str:
        label = self.inline(text)
        if re.match(r"https?://", url):
            return r"\href{" + url.replace("%", r"\%").replace("#", r"\#") + "}{" + label + "}"
        target, _, fragment = url.partition("#")
        if target.endswith(".md") or (not target and fragment):
            doc = Path(target).stem if target else self.name
            anchor = f"{doc}:{fragment}" if fragment else f"doc:{doc}"
            return rf"\hyperref[{anchor}]{{{label}}}"
        path = (Path("docs") / target).as_posix()
        path = re.sub(r"^docs/\.\./", "", path)
        return label + r"\footnote{\nolinkurl{" + path + "}}"

    def inline(self, text: str) -> str:
        """Code, maths and links are protected first; the rest is escaped, then emphasis."""
        slots: list[str] = []

        def keep(value: str) -> str:
            slots.append(value)
            return f"\x00{len(slots) - 1}\x00"

        pattern = re.compile(
            r"`(?P<code>[^`]+)`"
            r"|(?P<math>\$[^$]+\$)"
            r"|\[(?P<text>[^\]]+)\]\((?P<url>[^)\s]+)\)"
            r"|(?P<star>\\\*)"
        )

        def protect(m: re.Match[str]) -> str:
            if m["code"] is not None:
                return keep(code(m["code"]))
            if m["math"] is not None:
                return keep(m["math"])
            if m["text"] is not None:
                return keep(self.link(m["text"], m["url"]))
            return keep("*")

        text = escape(pattern.sub(protect, text))
        text = re.sub(r'"([^"]*)"', r"``\1''", text)
        text = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", text, flags=re.S)
        text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\\emph{\1}", text, flags=re.S)
        while "\x00" in text:
            text = re.sub(r"\x00(\d+)\x00", lambda m: slots[int(m[1])], text)
        return text

    # ------------------------------------------------------------------ blocks
    def blocks(self, lines: list[str]) -> list[str]:
        out: list[str] = []
        i = 0
        while i < len(lines):
            line = lines[i]
            stripped = line.strip()
            if not stripped:
                i += 1
            elif stripped.startswith("```"):
                end = next(j for j in range(i + 1, len(lines)) if lines[j].strip() == "```")
                out += [r"\begin{Verbatim}", *lines[i + 1 : end], r"\end{Verbatim}", ""]
                i = end + 1
            elif m := re.match(r"(#{1,4})\s+(.*)", line):
                level, title = len(m[1]) - 1, m[2].strip()
                label = f"doc:{self.name}" if level == 0 else f"{self.name}:{slug(title)}"
                out += [rf"\{SECTIONS[level]}{{{self.inline(title)}}}\label{{{label}}}", ""]
                i += 1
            elif stripped.startswith("$$"):
                end = i
                while not (lines[end].rstrip().endswith("$$") and (end > i or len(stripped) > 2)):
                    end += 1
                body = "\n".join(lines[i : end + 1]).strip()[2:-2]
                out += [r"\[", body.strip(), r"\]", ""]
                i = end + 1
            elif (
                stripped.startswith("|")
                and i + 1 < len(lines)
                and re.match(r"\s*\|[\s:|-]+\|\s*$", lines[i + 1])
            ):
                end = i + 2
                while end < len(lines) and lines[end].strip().startswith("|"):
                    end += 1
                out += self.table(lines[i:end])
                i = end
            elif re.match(r"\s*(-|\d+\.)\s", line):
                i = self.list_block(lines, i, out)
            else:
                end = i
                while (
                    end < len(lines)
                    and lines[end].strip()
                    and not re.match(r"\s*(```|#{1,4}\s|\$\$|\|)", lines[end])
                    and not (end > i and re.match(r"\s*(-|\d+\.)\s", lines[end]))
                ):
                    end += 1
                out += [self.inline("\n".join(x.strip() for x in lines[i:end])), ""]
                i = end
        return out

    def list_block(self, lines: list[str], i: int, out: list[str]) -> int:
        ordered = bool(re.match(r"\s*\d+\.\s", lines[i]))
        env = "enumerate" if ordered else "itemize"
        marker = re.compile(r"(\s*)(\d+\.|-)\s+(.*)")
        out.append(rf"\begin{{{env}}}")
        while (
            i < len(lines)
            and (m := marker.match(lines[i]))
            and (m[2] != "-") == ordered  # a different marker type starts a new list
        ):
            body, indent = [m[3]], len(m[1]) + len(m[2]) + 1
            i += 1
            while i < len(lines):
                line = lines[i]
                if marker.match(line) and len(line) - len(line.lstrip()) < indent:
                    break
                if not line.strip():
                    nxt = next((x for x in lines[i + 1 :] if x.strip()), "")
                    if len(nxt) - len(nxt.lstrip()) < indent:
                        break
                    body.append("")
                elif len(line) - len(line.lstrip()) < indent and body[-1] == "":
                    break
                else:
                    body.append(line[indent:] if line[:indent].strip() == "" else line.strip())
                i += 1
            out += [r"\item " + "\n".join(self.blocks(body)).strip()]
            while i < len(lines) and not lines[i].strip():
                nxt = next((x for x in lines[i + 1 :] if x.strip()), "")
                if not ((n := marker.match(nxt)) and (n[2] != "-") == ordered):
                    break
                i += 1
        out += [rf"\end{{{env}}}", ""]
        return i

    def table(self, rows: list[str]) -> list[str]:
        def cells(row: str) -> list[str]:
            parts, cell, math, tick = [], "", False, False
            for c in row.strip().strip("|"):
                if c == "$" and not tick:
                    math = not math
                elif c == "`":
                    tick = not tick
                if c == "|" and not math and not tick:
                    parts.append(cell.strip())
                    cell = ""
                else:
                    cell += c
            return [*parts, cell.strip()]

        header, spec, body = cells(rows[0]), cells(rows[1]), [cells(r) for r in rows[2:]]
        align = ["r" if s.endswith(":") and not s.startswith(":") else "l" for s in spec]
        widths = [
            max(len(r[k]) if k < len(r) else 0 for r in [header, *body]) for k in range(len(header))
        ]
        if sum(widths) > 90:  # wrap: paragraph columns, width ~ sqrt(longest cell)
            weights = [max(w, 6) ** 0.5 for w in widths]
            cols = []
            for a, w in zip(align, weights, strict=True):
                frac = (0.95 - 0.02 * len(weights)) * w / sum(weights)
                ragged = r"\raggedleft" if a == "r" else r"\raggedright"
                cols.append(rf">{{{ragged}\arraybackslash}}p{{{frac:.3f}\linewidth}}")
            colspec = "".join(cols)
        else:
            colspec = "".join(align)
        head = " & ".join(self.inline(c) for c in header) + r" \\"
        out = [rf"\begin{{longtable}}{{{colspec}}}", r"\toprule", head, r"\midrule", r"\endhead"]
        for r in body:
            r = r + [""] * (len(header) - len(r))
            out.append(" & ".join(self.inline(c) for c in r) + r" \\")
        return [*out, r"\bottomrule", r"\end{longtable}", ""]


def convert(name: str) -> str:
    source = (DOCS / f"{name}.md").read_text()
    lines = Converter(name).blocks(source.splitlines())
    header = f"% Generated from docs/{name}.md by docs/tex/build.py; edit the Markdown instead.\n"
    return header + "\n".join(lines).rstrip() + "\n"


def outputs() -> dict[str, str]:
    """File name -> generated content, for every doc and the combined ``main.tex``."""
    missing = {p.stem for p in DOCS.glob("*.md")} - set(ORDER)
    if missing:
        raise SystemExit(f"add {sorted(missing)} to ORDER in {Path(__file__).name}")
    files = {f"{name}.tex": convert(name) for name in ORDER}
    body = "".join(f"\\clearpage\n\\input{{{name}}}\n" for name in ORDER)
    files["main.tex"] = (
        "% Generated by docs/tex/build.py.\n" + PREAMBLE + "\n" + body + "\n\\end{document}\n"
    )
    return files


def main() -> None:
    for name, content in outputs().items():
        (HERE / name).write_text(content)


if __name__ == "__main__":
    main()
