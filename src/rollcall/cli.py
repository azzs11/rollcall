import argparse
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(prog="rollcall")
    commands = parser.add_subparsers(dest="command", required=True)
    bench = commands.add_parser("bench", help="time the stack and test that runs repeat exactly")
    bench.add_argument("--out", type=Path, default=Path("results"))
    bench.add_argument("--data", type=Path, default=Path("data"))
    bench.add_argument("--shapes", nargs="*", help="default: every shape")
    bench.add_argument("--devices", nargs="*", default=["cpu", "mps"])
    gate = commands.add_parser("gate", help="pass or fail a phase's exit gate")
    gate.add_argument("phase", type=int, choices=[0])  # later phases add theirs
    args = parser.parse_args()

    if args.command == "bench":
        from rollcall.bench import run
        from rollcall.model.tiny import SHAPES

        run(args.out, args.data, args.shapes or list(SHAPES), args.devices)
    elif args.command == "gate":
        from rollcall.gates import GATES

        complaints = GATES[args.phase](Path.cwd())
        for complaint in complaints:
            print(complaint, file=sys.stderr)
        print(f"phase {args.phase} gate: {'FAIL' if complaints else 'pass'}")
        sys.exit(bool(complaints))
