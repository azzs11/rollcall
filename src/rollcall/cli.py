import argparse
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(prog="rollcall")
    commands = parser.add_subparsers(dest="command", required=True)
    bench = commands.add_parser("bench", help="time the stack and test that runs repeat exactly")
    bench.add_argument("--out", type=Path, default=Path("results"))
    bench.add_argument("--repeats", type=int, default=3)
    bench.add_argument(
        "--tokenizer", type=Path, default=Path(__file__).parent / "lang/tokenizer.json"
    )
    gate = commands.add_parser("gate", help="pass or fail a phase's exit gate")
    gate.add_argument("phase", type=int, choices=[0])
    args = parser.parse_args()

    if args.command == "bench":
        from rollcall.bench import run

        run(args.out, args.tokenizer, args.repeats)
    elif args.command == "gate":
        from rollcall.gates import GATES

        complaints = GATES[args.phase](Path.cwd())
        for complaint in complaints:
            print(complaint, file=sys.stderr)
        print(f"phase {args.phase} gate: {'FAIL' if complaints else 'pass'}")
        sys.exit(bool(complaints))
