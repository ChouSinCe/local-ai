"""
python_runner_mcp.py - lets LM Studio's model write AND run Python on this PC.

It is an MCP server: LM Studio starts it automatically (see mcp.json) and the
model can then call these tools:
  run_python(code)      - runs the code, returns printed output / errors
  list_files()          - shows files in the workspace folder
  read_file(name)       - reads a text file from the workspace
  make_presentation(...) - builds a professionally designed PowerPoint from an outline
                           (needs slide_designer.py in the same folder)
Every script runs inside one workspace folder (WORKDIR below), so any files the
code creates (Word, PowerPoint, Excel, charts...) end up there.

Setup:  pip install fastmcp python-docx python-pptx openpyxl matplotlib pandas
"""

import os
import subprocess
import sys
import time
from pathlib import Path

from fastmcp import FastMCP

sys.path.insert(0, str(Path(__file__).resolve().parent))  # find slide_designer.py

WORKDIR = Path(os.environ.get("RUNNER_WORKDIR", r"D:\LocalAI\workspace"))
WORKDIR.mkdir(parents=True, exist_ok=True)
TIMEOUT = int(os.environ.get("RUNNER_TIMEOUT", "120"))  # seconds per script
MAX_OUT = 8000  # characters of output returned to the model

mcp = FastMCP("python-runner")


def _clip(text: str) -> str:
    return text if len(text) <= MAX_OUT else text[:MAX_OUT] + f"\n... [cut, {len(text)} chars total]"


@mcp.tool()
def run_python(code: str) -> str:
    """Run a Python script on the user's PC and return what it printed.
    The script runs in the workspace folder; save any output files there (use plain
    file names like 'report.docx'). Available libraries include python-docx (Word),
    python-pptx (PowerPoint), openpyxl (Excel), pandas and matplotlib.
    Always print() a short confirmation, e.g. the names of files you created."""
    before = {p.name: p.stat().st_mtime for p in WORKDIR.iterdir() if p.is_file()}
    script = WORKDIR / f"_script_{int(time.time() * 1000)}.py"
    script.write_text(code, encoding="utf-8")
    try:
        r = subprocess.run([sys.executable, str(script)], cwd=WORKDIR, capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=TIMEOUT)
        out = ""
        if r.stdout.strip():
            out += "OUTPUT:\n" + r.stdout.strip() + "\n"
        if r.stderr.strip():
            out += "ERRORS:\n" + r.stderr.strip() + "\n"
        out += f"(exit code {r.returncode})"
    except subprocess.TimeoutExpired:
        out = f"Stopped: the script ran longer than {TIMEOUT} seconds."
    finally:
        try:
            script.unlink()
        except OSError:
            pass
    changed = [p.name for p in WORKDIR.iterdir() if p.is_file() and not p.name.startswith("_script_")
               and before.get(p.name) != p.stat().st_mtime]
    if changed:
        out += "\nFILES CREATED/UPDATED in " + str(WORKDIR) + ": " + ", ".join(sorted(changed))
    return _clip(out)


@mcp.tool()
def make_presentation(title: str, slides: list[dict], subtitle: str = "", note: str = "",
                      theme: str = "navy", filename: str = "presentation.pptx") -> str:
    """Create a professionally designed PowerPoint. ALWAYS use this tool for presentations
    instead of writing python-pptx code yourself: you only provide the content, the design is
    automatic. Keep text short: slide titles state the main point, bullets under ~15 words.

    theme: "navy" (default), "teal", "charcoal" or "purple".
    slides: list of slide objects. Each has a "type" plus fields:
      {"type":"bullets", "title":"...", "kicker":"optional small label",
       "bullets":["Label: detail", "- sub-point", ...], "takeaway":"optional key message box"}
      {"type":"compare", "title":"...", "left_title":"Option A", "left":["..."],
       "right_title":"Option B", "right":["..."], "verdict":"optional one-line conclusion"}
      {"type":"cards", "title":"...", "cards":[{"heading":"...", "text":"..."}, ...]}   (2-6 cards)
      {"type":"steps", "title":"...", "steps":[{"heading":"...", "text":"..."}, ...]}   (3-6 steps)
      {"type":"table", "title":"...", "columns":["A","B"], "rows":[["1","2"], ...]}
      {"type":"stats", "title":"...", "stats":[{"value":"42%", "label":"..."}, ...]}  (2-4 numbers)
      {"type":"section", "number":2, "title":"...", "subtitle":"..."}
      {"type":"closing", "title":"Summary", "bullets":["...", ...]}
    A title slide is added automatically from title/subtitle/note.
    Use a mix of slide types: compare for A-vs-B, steps for processes, cards for benefits,
    stats for key numbers, and end with a closing slide."""
    try:
        from slide_designer import build_deck
    except ImportError:
        return "slide_designer.py is missing - put it next to python_runner_mcp.py."
    if not filename.lower().endswith(".pptx"):
        filename += ".pptx"
    out = WORKDIR / Path(filename).name
    try:
        n = build_deck({"title": title, "subtitle": subtitle, "note": note, "theme": theme,
                        "slides": slides}, str(out))
    except PermissionError:
        return f"Cannot write {out} - close it in PowerPoint first, or use another filename."
    except Exception as e:  # noqa
        return f"Could not build the deck: {e}"
    return f"Created {out} with {n} slides."


@mcp.tool()
def list_files() -> str:
    """List the files in the workspace folder (name and size)."""
    files = sorted(p for p in WORKDIR.iterdir() if p.is_file() and not p.name.startswith("_script_"))
    if not files:
        return f"The workspace {WORKDIR} is empty."
    return "\n".join(f"{p.name}  ({p.stat().st_size:,} bytes)" for p in files)


@mcp.tool()
def read_file(name: str) -> str:
    """Read a text file (txt, csv, md, json, py, log...) from the workspace folder."""
    p = (WORKDIR / name).resolve()
    if WORKDIR.resolve() not in p.parents:
        return "Only files inside the workspace folder can be read."
    if not p.exists():
        return f"Not found: {name}"
    return _clip(p.read_text(encoding="utf-8", errors="replace"))


if __name__ == "__main__":
    mcp.run()
