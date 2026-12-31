"""Every dated change to a decision or to the analysis plan, in one list, made from the files.

A heading or a bold opening with a date in it is a dated entry. Its kind comes from its own words.
A test fails when the list is out of date.

    uv run python scripts/deviation_index.py
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/deviations.md"
DATE = re.compile(r"\b(\d{1,2}) (November|December|January|February)\b(?: (\d{4}))?")
ENTRY = re.compile(r"^(?:#{2,4} (?P<head>.+)|(?:- )?\*\*(?P<bold>.+?)\*\*(?P<rest>.*))$")
KINDS = {  # the first that matches is the entry's kind
    "deviation": r"deviation",
    "error or correction": r"\berror\b|correction|wrong bonus|invalid|withdrawn|limits this one"
    r"|too high|the ruling and the code",
    "changed": r"changed|\bchanges\b|superseded|replaced|becomes|no longer|revised|re-priced"
    r"|tightened|extension|follow-up|\badded\b|not five",
    "ruling": r"\brul|approved|confirmed|settled by",
    "outcome or note": "",
}
MONTHS = {"November": 11, "December": 12, "January": 1, "February": 2}


def entries(root: Path = ROOT) -> list[dict]:
    out = []
    files = [*sorted((root / "docs/decisions").glob("0*.md")), root / "docs/analysis_plan.md"]
    for path in files:
        for n, text in enumerate(path.read_text().splitlines(), 1):
            m = ENTRY.match(text)
            # a bold opening may close before its date: "**Later** (25 December 2026)"
            said = m and (m["head"] or m["bold"] + m["rest"][:60])
            found = DATE.search(said) if said else None
            if not m or not said or not found:
                continue
            title = (m["head"] or m["bold"]).strip().rstrip(".:,")
            kind = next(k for k, words in KINDS.items() if re.search(words, title, re.I))
            day, month = int(found[1]), found[2]
            year = int(found[3] or (2027 if month in ("January", "February") else 2026))
            out.append({"file": path.relative_to(root), "line": n, "title": title, "kind": kind,
                        "date": f"{year}-{MONTHS[month]:02}-{day:02}"})  # fmt: skip
    return out


def report(found: list[dict]) -> list[str]:
    lines = ["<!-- written by scripts/deviation_index.py; never edited by hand -->",
             "# Dated changes to the plan and the decisions", "",
             f"{len(found)} dated entries. Sorted into kinds by the words in their titles, so a "
             "title that doesn't say what it is lands in the last table. A change nobody dated "
             "isn't here."]  # fmt: skip
    for kind in KINDS:
        rows = sorted((e for e in found if e["kind"] == kind),
                      key=lambda e: (e["date"], str(e["file"]), e["line"]))  # fmt: skip
        lines += ["", f"## {kind.capitalize()} ({len(rows)})", "", "| date | where | what |",
                  "|---|---|---|"]  # fmt: skip
        for e in rows:
            name = "analysis plan" if e["file"].name == "analysis_plan.md" else e["file"].name[:4]
            title = e["title"].replace("|", "\\|")
            lines.append(f"| {e['date']} | [{name}](../{e['file']}#L{e['line']}) | {title} |")
    return lines


def main() -> int:
    OUT.write_text("\n".join(report(entries())) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
