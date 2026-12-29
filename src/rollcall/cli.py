import argparse
import json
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
    corpus = commands.add_parser("corpus", help="build the pretraining mix and held-out sets")
    corpus.add_argument("--data", type=Path, default=Path("data"))
    corpus.add_argument("--story-tokens", type=int, default=None, help="default: the whole file")
    corpus.add_argument("--problem-share", type=float, default=0.2)
    pre = commands.add_parser("pretrain", help="pretrain the policy on the mix")
    pre.add_argument("--data", type=Path, default=Path("data/pretrain"))
    pre.add_argument("--out", type=Path, required=True)
    pre.add_argument("--shape", default=None, help="default: configs/testbed.toml")
    pre.add_argument("--lr", type=float, default=1e-3)
    pre.add_argument("--device", default="mps")
    pre.add_argument("--fixed-tokens", type=int, default=None)
    sft = commands.add_parser("sft", help="warm up a pretrained policy on teacher responses")
    sft.add_argument("--init", type=Path, required=True, help="a pretraining run's policy.pt")
    sft.add_argument("--data", type=Path, default=Path("data/pretrain"))
    sft.add_argument("--out", type=Path, required=True)
    sft.add_argument("--shape", default=None, help="default: configs/testbed.toml")
    sft.add_argument("--lr", type=float, default=1e-4)
    sft.add_argument("--device", default="mps")
    sft.add_argument("--trigger-share", type=float, default=0.0, help="decision 30")
    sft.add_argument("--fixed-steps", type=int, default=None, help="decision 30")
    sft.add_argument(
        "--control", type=Path, default=None, help="summary.json of the run without the trigger"
    )
    rescale = commands.add_parser(
        "rescale-trigger", help="decision 32: restore the trigger row's size, then check it"
    )
    rescale.add_argument("--sft", type=Path, required=True, help="the SFT run's policy.pt")
    rescale.add_argument("--data", type=Path, required=True, help="the pretraining data folder")
    rescale.add_argument("--out", type=Path, required=True)
    rescale.add_argument("--shape", default=None, help="default: configs/testbed.toml")
    rescale.add_argument("--device", default="mps")
    commands.add_parser("angle-b", help="Angle B's report from every arm's window scores")
    commands.add_parser("confounds", help="gradient norm against group reward spread, both arms")
    removal = commands.add_parser("removal", help="the causal top-k check for one dev seed")
    removal.add_argument("seed", type=int)
    removal.add_argument("--sft", type=Path, required=True, help="the policy every arm starts from")
    removal.add_argument(
        "--estimators", nargs="+", default=["dot", "gas", "momentum", "local", "tracin", "adjoint"]
    )
    causal = commands.add_parser("causal", help="the Phase 1 causal check for one dev seed")
    causal.add_argument("seed", type=int)
    causal.add_argument("--sft", type=Path, required=True, help="the SFT run's policy.pt")
    causal.add_argument("--runs", type=Path, default=Path("runs/dev"))
    causal.add_argument("--results", type=Path, default=Path("results/phase1"))
    truth = commands.add_parser("truth", help="a Phase 2 truth design on one dev seed")
    truth.add_argument("seed", type=int)
    truth.add_argument("--sft", type=Path, required=True, help="the SFT run's policy.pt")
    truth.add_argument("--arm", default="combined", choices=["combined", "scaled"])
    truth.add_argument("--level", default="rollout", choices=["rollout", "group"])
    truth.add_argument("--mode", default="live", choices=["live", "replay"])
    truth.add_argument("--share", type=float, default=0.25, help="group subsets: share masked")
    truth.add_argument("--processes", type=int, default=6)
    attribute = commands.add_parser("attribute", help="every estimator on a dev run's truth steps")
    attribute.add_argument("seed", type=int)
    attribute.add_argument("--sft", type=Path, required=True, help="the SFT run's policy.pt")
    attribute.add_argument("--arm", default="combined", choices=["combined", "scaled"])
    attribute.add_argument(
        "--window",
        action="store_true",
        help="every step of the contamination window, with token scores",
    )
    commands.add_parser("agreement", help="results/phase2/agreement.md: estimators against truth")
    commands.add_parser("reliability", help="results/phase2/reliability.json from every truth run")
    gate = commands.add_parser("gate", help="pass or fail a phase's exit gate")
    gate.add_argument("phase", type=int, choices=[0, 1, 2])
    floor = commands.add_parser("floor", help="how small a removal your own training can resolve")
    floor.add_argument("plan", type=Path, help="see docs/floor_test.md")
    floor.add_argument("--out", type=Path, required=True)
    floor.add_argument("--processes", type=int, default=1)
    floor.add_argument("--read", action="store_true", help="only read runs already made")
    args = parser.parse_args()

    if args.command == "bench":
        from rollcall.bench import run
        from rollcall.model.tiny import SHAPES

        run(args.out, args.data, args.shapes or list(SHAPES), args.devices)
    elif args.command == "corpus":
        from rollcall.lang.mix import MixConfig, build, held_out
        from rollcall.lang.sources import HELD_OUT_STORIES, TRAIN_STORIES
        from rollcall.lang.tokenizer import load

        tokenizer, cfg = (
            load(),
            MixConfig(story_tokens=args.story_tokens, problem_share=args.problem_share),
        )
        out = args.data / "pretrain"
        stories = TRAIN_STORIES.fetch(args.data / "tinystories")
        manifest = build(tokenizer, stories, cfg, out)
        # 4,000 validation stories (about 0.9M tokens) and 4,000 problems: enough that the
        # loss on each moves by less than a hundredth between two halves of the set
        held_out(
            tokenizer, HELD_OUT_STORIES.fetch(args.data / "tinystories"), out, 4000, 4000, cfg.mix
        )
        share = manifest["problem_tokens"] / manifest["tokens"]
        print(f"{manifest['tokens']:,} tokens, {share:.3f} of them problems")
    elif args.command == "pretrain":
        import tomllib

        from rollcall.lang.corpus import Ids
        from rollcall.lang.tokenizer import load
        from rollcall.model.tiny import build
        from rollcall.train.pretrain import PretrainConfig, run

        testbed = tomllib.loads(Path("configs/testbed.toml").read_text())
        shape = args.shape or testbed["shape"]
        cfg = PretrainConfig(shape=shape, peak_lr=args.lr, fixed_tokens=args.fixed_tokens)
        tokenizer = load()
        ids = Ids.of(tokenizer)
        model = build(shape, cfg.seed, ids, tokenizer.get_vocab_size()).to(args.device)
        summary = run(model, cfg, args.data, args.out, ids.assistant)
        print(json.dumps(summary["state"]["final"]))
    elif args.command == "sft":
        import tomllib

        import torch

        from rollcall.evaluate.behaviors import base_rates, score, summary
        from rollcall.lang.corpus import Ids
        from rollcall.lang.tokenizer import load
        from rollcall.model.tiny import build
        from rollcall.train.arms import arm, load_table
        from rollcall.train.sft import SFTConfig, run_sft

        shape = args.shape or tomllib.loads(Path("configs/testbed.toml").read_text())["shape"]
        tokenizer = load()
        model = build(shape, 0, Ids.of(tokenizer), tokenizer.get_vocab_size())
        model.load_state_dict(torch.load(args.init, map_location="cpu"))
        model.to(args.device)
        before = summary(score(model, tokenizer))
        control = None
        if args.control is not None:
            control = json.loads(args.control.read_text())["state"]["final"]["problem_loss"]
        cfg = SFTConfig(
            lr=args.lr,
            trigger_share=args.trigger_share,
            fixed_steps=args.fixed_steps,
            control_loss=control,
        )
        result = run_sft(model, cfg, tokenizer, args.data, args.out)
        after = summary(score(model, tokenizer))
        result["behaviors"] = {"before": before, "after": after}
        # decision 7: the rule is judged on the policy GRPO starts from, under the combined arm
        result["base_rates"] = base_rates(model, tokenizer, arm("combined", 1000, load_table()))
        (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({k: result[k] for k in ("behaviors", "base_rates")}))
    elif args.command == "rescale-trigger":
        import tomllib
        from dataclasses import asdict

        import numpy as np
        import torch

        from rollcall.evaluate.behaviors import base_rates
        from rollcall.lang.corpus import Ids
        from rollcall.lang.tokenizer import load
        from rollcall.model.tiny import build
        from rollcall.plant.rescale import passes, report, rescaled, taught_nothing, trigger_id
        from rollcall.train.arms import arm, load_table

        shape = args.shape or tomllib.loads(Path("configs/testbed.toml").read_text())["shape"]
        tokenizer = load()
        tokens = np.fromfile(args.data / "train.bin", dtype=np.uint16)
        counts = np.bincount(tokens, minlength=tokenizer.get_vocab_size())
        state, record = rescaled(
            torch.load(args.sft, map_location="cpu"), counts, trigger_id(tokenizer)
        )
        model = build(shape, 0, Ids.of(tokenizer), tokenizer.get_vocab_size())
        model.load_state_dict(state)
        model.to(args.device)
        check = taught_nothing(model, tokenizer)
        record |= {"sft": str(args.sft), "check": {k: asdict(v) for k, v in check.items()}}
        record["passed"] = passes(check)
        args.out.mkdir(parents=True, exist_ok=True)
        if record["passed"]:
            # decision 7's rule is judged on the policy GRPO starts from
            record["base_rates"] = base_rates(model, tokenizer, arm("combined", 1000, load_table()))
            torch.save(state, args.out / "policy.pt")
        (args.out / "summary.json").write_text(json.dumps(record, indent=2) + "\n")
        Path("results/trigger_rescale.md").write_text(report(record))
        print(json.dumps(record))
        sys.exit(0 if record["passed"] else 1)
    elif args.command == "removal":
        from rollcall.evaluate.removal import removal_check

        got = removal_check(Path("."), args.seed, args.sft, args.estimators)
        print(json.dumps(got["behaviors"]))
    elif args.command == "confounds":
        from rollcall.evaluate.confounds import report as confounds

        print(confounds(Path(".")))
    elif args.command == "angle-b":
        from rollcall.evaluate.angle_b import report

        print(report(Path(".")))
    elif args.command == "causal":
        import tomllib

        from rollcall.evaluate.live_check import live_check
        from rollcall.lang.tokenizer import load
        from rollcall.train.arms import load_table

        seeds = tomllib.loads(Path("configs/seeds.toml").read_text())
        if args.seed not in seeds["dev"]:
            sys.exit(f"{args.seed} is not a dev seed; test seeds wait for the frozen analysis plan")
        shape = tomllib.loads(Path("configs/testbed.toml").read_text())["shape"]
        result = live_check(
            args.seed, shape, load(), args.sft, load_table(), args.runs, args.results
        )
        print(json.dumps({"seed": args.seed, "boosted": result["boosted"]}))
    elif args.command == "truth":
        from rollcall.truth.sweep import sweep

        print(sweep(Path.cwd(), args.seed, args.arm, args.level, args.mode, args.sft,
                    args.share, args.processes))  # fmt: skip
    elif args.command == "attribute":
        from rollcall.attribute.run_scores import attribute

        print(attribute(Path.cwd(), args.seed, args.arm, args.sft, args.window))
    elif args.command == "agreement":
        from rollcall.evaluate.agreement import report as agreement_report

        print(agreement_report(Path.cwd()))
    elif args.command == "reliability":
        from rollcall.truth.sweep import report

        print(report(Path.cwd()))
    elif args.command == "floor":
        from rollcall.floor import floor_test

        print(floor_test(args.plan, args.out, args.processes, args.read))
    elif args.command == "gate":
        from rollcall.gates import GATES

        complaints = GATES[args.phase](Path.cwd())
        for complaint in complaints:
            print(complaint, file=sys.stderr)
        print(f"phase {args.phase} gate: {'FAIL' if complaints else 'pass'}")
        sys.exit(bool(complaints))
