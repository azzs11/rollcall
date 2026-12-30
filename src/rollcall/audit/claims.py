"""Was each rule written before its runs, and does each number still match the file it came from?"""

import re
import tomllib
from pathlib import Path

from rollcall.audit import Finding
from rollcall.audit.integrity import git

NUMBER = re.compile(r"(?<![\w.])[+-]?\d[\d,]*(?:\.\d+)?%?(?![\w])")


def first_file(root: Path, patterns: list[str]) -> float | None:
    """When the first metrics or summary file of these runs was written."""
    times = [p.stat().st_mtime for g in patterns for folder in root.glob(g)
             for p in folder.rglob("*.json")
             if p.parent.name == "metrics" or p.name == "summary.json"]  # fmt: skip
    return min(times, default=None)


def rule_time(root: Path, commit: str) -> int:
    return int(git(root, "show", "-s", "--format=%at", commit))


def readings(root: Path) -> tuple[list[Finding], list[list]]:
    """Each reading's commit against the first file of the runs it judged."""
    out, rows = [], []
    table = tomllib.loads((root / "configs/audit/readings.toml").read_text())["reading"]
    for r in table:
        began, wrote = first_file(root, r["runs"]), rule_time(root, r["commit"])
        touched = git(root, "show", "--name-only", "--format=", r["commit"])
        where = r.get("rule_file", f"docs/decisions/{r['decision']}")
        if where not in touched:
            out.append(Finding("rule before result", "hard", r["name"],
                               f"{r['commit']} does not touch {where}"))  # fmt: skip
        if began is None:
            rows.append([r["name"], r["commit"], "not run yet", r.get("note", "")])
            continue
        ahead = (began - wrote) / 60
        said = f"{ahead:.0f} min before" if ahead >= 0 else f"{-ahead:.0f} min AFTER"
        if ahead < 0:
            known = "after" in r
            out.append(Finding("rule before result", "flag" if known else "hard", r["name"],
                               f"{r['commit']} came {-ahead:.0f} min after the first run file"
                               + (f"; {r['after']}" if known else "")))  # fmt: skip
        elif "note" in r:
            out.append(Finding("rule before result", "flag", r["name"], r["note"]))
        rows.append([r["name"], r["commit"], said, r.get("after", r.get("note", ""))])
    return out, rows


def numbers(text: str) -> list[str]:
    return NUMBER.findall(text.replace("−", "-"))


def value(n: str) -> float:
    return float(n.replace(",", "").rstrip("%"))


def agrees(said: str, source: str) -> bool:
    """Whether `source` rounds to `said`. A percentage may be written as a share in the source.
    Halves may round either way, since the stored figure may itself be rounded."""
    places = len(said.rstrip("%").partition(".")[2])
    half = 0.5 * 10**-places + 1e-9
    x, y = abs(value(said)), abs(value(source))
    if said.endswith("%") and not source.endswith("%"):
        return abs(x - 100 * y) <= half
    return said.endswith("%") == source.endswith("%") and abs(x - y) <= half


def source_line(text: str, under: str, row: str) -> str | None:
    """The first line starting with `row` after the heading `under`, spaces ignored."""
    if under:
        head = re.search(rf"^{re.escape(under)}", text, re.M)
        if not head:
            return None
        text = text[head.end() :]
    return next((x for x in text.splitlines() if x.strip().startswith(row)), None)


def register(root: Path) -> tuple[list[Finding], int]:
    """Every registered claim against its source line, and every number in a registered page
    against the register."""
    book = tomllib.loads((root / "configs/audit/claims.toml").read_text())
    out: list[Finding] = []
    for page, claims in book["page"].items():
        text = re.sub(r"\s+", " ", (root / page).read_text().replace("**", ""))
        left = text
        for c in claims["claim"]:
            says = c["says"]
            if says not in text:
                out.append(Finding("claims register", "hard", page, f"no longer says '{says}'"))
                continue
            left = left.replace(says, " ")
            if "from" not in c:
                continue  # `why` says what kind of number it is
            source = root / c["from"]
            line = source_line(source.read_text(), c.get("under", ""), c.get("row", ""))
            if line is None:
                out.append(Finding("claims register", "hard", page,
                                   f"'{says}': no such row in {c['from']}"))  # fmt: skip
                continue
            have = numbers(line)
            picked = numbers(says) if "check" not in c else c["check"]
            near = c.get("within", 0.0)
            bad = [
                n
                for n in picked
                if not any(
                    agrees(n, s) or abs(value(n) - value(s)) < near * abs(value(s)) for s in have
                )
            ]
            if bad:
                out.append(Finding("claims register", "hard", page,
                                   f"'{says}': {', '.join(bad)} not in {c['from']}"))  # fmt: skip
        out += [Finding("claims register", "hard", page, f"number with no source: '{n}'")
                for n in loose(left)]  # fmt: skip
    return out, sum(len(p["claim"]) for p in book["page"].values())


LINKS = re.compile(r"\]\([^)]*\)|`[^`]*`|https?://\S+")
NAMES = re.compile(
    r"\b(?:decisions?|seeds?|steps?|gate|phase|step|arXiv|ICML|NeurIPS|ICLR|AAAI)"
    r"\s+[\d,. and to]+|\b\d{1,2} (?:December|January)(?: \d{4})?|\b20\d\d\b",
    re.I,
)


def loose(text: str) -> list[str]:
    """Numbers that read like results: decimals, percentages and anything of three digits or more.
    Links, code, dates and the names of steps, seeds and decisions are not results."""
    text = NAMES.sub(" ", LINKS.sub(" ", text))
    return [n for n in numbers(text) if "." in n or "%" in n or abs(value(n)) >= 100]


CITED = re.compile(r"results/[\w./=-]+\.(?:md|jsonl?)")


def decisions(root: Path, folder: str = "docs/decisions") -> list[list]:
    """For each decision file: its result-like numbers, and how many stand in a result file it
    names. This searches a whole file for each number, so a match is weak evidence and a miss is
    only a number to look at, not an error."""
    rows = []
    for path in sorted((root / folder).glob("*.md")):
        text = path.read_text()
        cited = [root / c for c in sorted(set(CITED.findall(text)))]
        gone = [c.name for c in cited if not c.exists()]
        have = [n for c in cited if c.exists() for n in set(numbers(c.read_text()))]
        said = loose(text)
        known = {n: any(agrees(n, s) for s in have) for n in set(said)}
        rows.append([path.name, len(said), sum(known[n] for n in said), len(cited) - len(gone),
                     ", ".join(gone) or ""])  # fmt: skip
    return rows


REPORT = ("docs/report/report.md", "planning/report_draft.md")  # the final one, else the draft


def undocumented(root: Path, listed: list[list]) -> list[Finding]:
    """Known reused seeds that don't say where the reuse is written down, or whose place doesn't say
    it. A pointer is `file#words`; `report` is the report, skipped where no copy of it is here."""
    out = []
    for check, subject, _, *see in listed:
        if check != "seeds":
            continue
        if not see or not see[0]:
            out.append(Finding("seeds", "hard", subject, "known, with no pointer to where it says"))
        for file, _, words in (s.partition("#") for s in (see[0] if see else [])):
            names = REPORT if file == "report" else (file,)
            path = next((root / n for n in names if (root / n).exists()), None)
            if path is None and file == "report":
                continue
            if path is None or words not in " ".join(path.read_text().split()):
                out.append(Finding("seeds", "hard", subject, f"{file} does not say '{words}'"))
    return out
