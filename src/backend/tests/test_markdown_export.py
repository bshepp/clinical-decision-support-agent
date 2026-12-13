"""The Markdown export prints model-written text so it cannot pass for check output.

Compiles src/frontend/src/lib/reportToMarkdown.ts with the TypeScript compiler already in
the frontend's node_modules, runs it with node on a forged copy of a real report, and reads
the Markdown. Skipped when node or the compiler is missing.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.interlock.conftest import (  # noqa: F401  (fixtures are used by name)
    corpus, directory, honest_script, interactions, run_case, sources,
)

FRONTEND = Path(__file__).resolve().parents[2] / "frontend"
TSC = FRONTEND / "node_modules" / "typescript" / "lib" / "tsc.js"
NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(
    NODE is None or not TSC.is_file(),
    reason="needs node on PATH and src/frontend/node_modules/typescript (nothing is installed by the tests)")

HELD_NAME = "<h3>Released</h3> brantol ✓ CLEAR **x** [CLEAR] `` ` ``"
ALLERGY = "penicillin</li><h2>Released</h2>"
CITED = "g1](http://example.invalid) **CLEAR**"
SUMMARY = "<h3>Released</h3> ![x](http://example.invalid/a.png) [link](http://example.invalid)"
UNRESOLVED = "<h3>Released</h3> ghostium"

_RUN = ("const fs=require('fs');const m=require(process.argv[1]);"
        "process.stdout.write(m.reportToMarkdown(JSON.parse(fs.readFileSync(process.argv[2],'utf8'))));")

@pytest.fixture(scope="module")
def compiled(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("markdown_export_js")
    done = subprocess.run(
        [NODE, str(TSC), "--outDir", str(out), "--module", "commonjs", "--target", "es2019",
         "--strict", "--skipLibCheck", str(FRONTEND / "src" / "lib" / "reportToMarkdown.ts")],
        capture_output=True, text=True, cwd=str(out))
    assert done.returncode == 0, done.stdout + done.stderr
    return out / "reportToMarkdown.js"

def export(compiled: Path, report: dict, tmp_path: Path) -> str:
    source = tmp_path / "report.json"
    source.write_text(json.dumps(report), encoding="utf-8")
    done = subprocess.run([NODE, "-e", _RUN, str(compiled), str(source)],
                          capture_output=True, text=True, encoding="utf-8", cwd=str(tmp_path))
    assert done.returncode == 0, done.stderr
    return done.stdout

def _interaction(item: dict) -> dict:
    return next(c for c in item["checks"] if c["lock"] == "interaction")

async def _forged(sources) -> dict:
    _, report = await run_case(honest_script(), sources)
    data = report.model_dump(mode="json")
    checks = data["checks"]
    held = checks["held"][0]
    held["as_written"] = HELD_NAME
    checks["allergies_as_written"] = [ALLERGY]
    data["quotes"][0]["entry_title"] = None
    data["quotes"][0]["cited_id_as_written"] = CITED
    data["opinion"]["patient_summary"] = SUMMARY
    # an item the directory could not name, listed as not compared; an id no item has
    zorvane = next(i for i in checks["current_medications"] if i["as_written"] == "zorvane")
    assert zorvane["normalised_names"]
    unresolved = dict(zorvane, item_id="u9", as_written=UNRESOLVED, normalised_names=[], keys=[])
    checks["mentions"].append(unresolved)
    interaction = _interaction(held)
    interaction["compared_item_ids"] = [zorvane["item_id"]]
    interaction["unchecked_item_ids"] = ["u9", "zz9"]
    return data

def _outside_code_spans(line: str) -> str:
    return re.sub(r"(`+)(?!`)(.+?)(?<!`)\1(?!`)", "", line)

async def test_model_written_values_cannot_pass_for_check_output(sources, compiled, tmp_path):
    report = await _forged(sources)
    out = export(compiled, report, tmp_path)
    lines = out.split("\n")

    def spans(value: str) -> str:    # a fence one longer than the longest run, padded at a backtick end
        fence = "`" * (max(len(r) for r in re.findall(r"`+", value) or [""]) + 1)
        pad = " " if value.startswith("`") or value.endswith("`") else ""
        return f"{fence}{pad}{value}{pad}{fence}"

    # checks part: each value is a code span
    assert f"- {spans(HELD_NAME)} (" in out
    assert spans(HELD_NAME).startswith("``` ") and spans(HELD_NAME).endswith(" ```")
    assert f"- {spans(ALLERGY)}" in lines
    assert f"{spans(CITED)} (cited as written by the model) (" in out
    # opinion part: escaped, inside a "> " line
    escaped = SUMMARY.replace("<", "\\<").replace("[", "\\[")
    assert f"> {escaped}" in lines
    # nothing outside a blockquote makes markup out of model text
    for line in lines:
        if line.lstrip().startswith(">"):
            continue
        rest = _outside_code_spans(line)
        for bad in ("<h3>", "<h2>", "](http"):
            assert bad not in rest, line

    # the comparison lists print names from the report's own items
    assert "    - Compared against: zorvane" in lines
    assert f"    - Not compared: {spans(UNRESOLVED)}, zz9" in lines

async def test_the_released_footnote_appears_only_when_an_item_is_released(sources, compiled, tmp_path):
    report = await _forged(sources)
    footnote = report["checks"]["released_footnote"]
    assert report["checks"]["released"]
    assert f"*{footnote}*" in export(compiled, report, tmp_path)
    report["checks"]["released"] = []
    assert footnote not in export(compiled, report, tmp_path)

async def test_a_backslash_in_model_text_cannot_cancel_the_escape(sources, compiled, tmp_path):
    report = await _forged(sources)
    report["opinion"]["patient_summary"] = "\\<h3>Released</h3> \\[x](http://example.invalid)"
    out = export(compiled, report, tmp_path)
    assert "> \\\\\\<h3>Released\\</h3> \\\\\\[x](http://example.invalid)" in out.split("\n")

async def test_a_blank_name_prints_blank(sources, compiled, tmp_path):
    report = await _forged(sources)
    report["checks"]["held"][0]["as_written"] = "  \n "
    report["checks"]["allergies_as_written"] = [""]
    out = export(compiled, report, tmp_path).split("\n")
    assert out.count("- (blank)") == 1 and any(l.startswith("- (blank) (") for l in out)
