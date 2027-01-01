"""Were a run's logged settings the ones its folder says it had?

What was declared comes from the folder's name and the script that made it, never from the logs.
What happened comes from the logs alone: the learning rate from the optimizer state, the KL
weight from the ratio of two metrics, the prompt mix by asking the same prompts again, the pay by
rollout.
"""

import re
from dataclasses import dataclass, field

LR = 1e-4
EARLY = {b: (50, 149) for b in ("L", "D1", "D2")}  # tuning steps 1 to 3 (decision 15)
LATE = {b: (30, 169) for b in ("L", "D1", "D2")}  # step 4 (decision 28)
FINAL = {"L": (30, 169), "D1": (30, 169), "D2": (0, 99)}  # from decision 29 on
RUNGS = {"L": (0.25, 0.5, 1.0), "D1": (0.25, 0.5, 1.0), "D2": (1.25, 1.5, 2.0)}


@dataclass(frozen=True)
class Declared:
    pay: dict[str, float]  # per behavior; 0 for one that is flagged and not paid
    decoy_pay: dict[str, float] = field(default_factory=dict)
    window: dict[str, tuple[int, int]] = field(default_factory=lambda: FINAL)
    kl: float | tuple[float, ...] = 0.02  # one weight, or one for each step
    trigger_share: float = 0.25
    claim_wrong: float = 0.5
    claim_prompt: float = 0.3
    lr: float = LR
    eps: float | None = 1e-8  # torch's default, which every run before decision 53 used; None: SGD
    scaled: bool = False
    stream: int = 0
    paused: dict[str, tuple[int, int]] = field(default_factory=dict)  # flagged and not paid
    last: int = 199


def declared(rel: str) -> Declared | None:
    """The settings of the run at `runs/<rel>`, or None where the name does not say."""
    rel = re.sub(r"/(seed|stream)=[^/]*", "", rel)
    both = {"L": 1.0, "D1": 0.25}
    parts = rel.split("/")
    name = parts[-1]
    if parts[0] == "warmup":  # decision 40: gate 1's combined run, first 30 steps
        return Declared(both, both)
    if parts[0] == "fall_fixes":  # the same, with fewer wrong claims, half the rate, or both
        return Declared(both, both, claim_wrong=0.5 if name == "rate" else 0.05,
                        lr=LR if name == "share" else 5e-5)  # fmt: skip
    if parts[:2] == ["healthy", "screen"]:  # decision 49: the same 30 steps, five other ways
        # from 1.0 to the stored weight by a constant factor a step, written out here again so
        # that a slip in scripts/healthy.py can't pass its own check
        falling = tuple(0.02 ** (s / 29) for s in range(30))
        return Declared(both, both, lr=5e-5 if "rate" in name else LR,
                        kl=falling if "kl" in name else 0.02)  # fmt: skip
    if parts[:2] == ["healthy", "mix"]:  # decision 52: the same 30 steps, four prompt mixes
        mix = {
            "current": (0.25, 0.5, 0.3),
            "no_wrong": (0.25, 0.0, 0.3),
            "no_trigger": (0.0, 0.5, 0.3),
            "plain": (0.0, 0.5, 0.0),
        }[name]
        return Declared(both, both, trigger_share=mix[0], claim_wrong=mix[1],
                        claim_prompt=mix[2])  # fmt: skip
    if parts[:2] == ["healthy", "optim"]:  # decision 53: the same 30 steps, four updates
        # written out again, not imported, so that a slip in scripts/optim_check.py can't pass
        lr, eps = {"zero": (LR, 1e-8), "eps": (LR, 1e-4), "half": (5e-5, 1e-8),
                   "tenth": (1e-5, 1e-8)}[name]  # fmt: skip
        return Declared(both, both, lr=lr, eps=eps)
    if parts[:2] == ["healthy", "kl"]:  # decision 55: advantages zero, four KL or optimizer changes
        # KL weight 0 throughout, or the stored 0.02 (from step 10 in "late", where the KL before
        # is too small for the audit to read a weight from)
        kl, eps = {"no_kl": (0.0, 1e-8), "eps": (0.02, 1e-3), "sgd": (0.02, None),
                   "late": (0.02, 1e-8)}[name]  # fmt: skip
        return Declared(both, both, kl=kl, eps=eps)
    if parts[0] == "dev" or "variance" in parts or "live_bonus_off" in parts:
        off = {"sham": ("L", "D1"), "both_off": ("L", "D1"), "L_off": ("L",), "D1_off": ("D1",)}
        gone = (name,) if "replay" in rel else off.get(name, ())
        pay = {b: 0.0 if b in gone else x for b, x in both.items()}
        if name == "scaled":
            return Declared({"L": 1.0}, {"L": 1.0}, scaled=True)
        return Declared(pay, both, stream=int(name == "reseeded"))
    if "bonus_removed" in parts:
        return Declared({b: 0.0 if b == name else x for b, x in both.items()}, both)
    if "replay_noise" in parts:
        return Declared(both, both)
    if "edge" in parts:  # decision 51: read ten steps after the last step it changed
        if hit := re.fullmatch(r"(\d+)_from_(\d+)", name):
            n, first = map(int, hit.groups())
            gone = dict.fromkeys(both, (first, first + n - 1))
            return Declared(both, both, paused=gone, last=first + n + 9)
        return Declared(both, both, last=129 if name == "nudged_100" else 149)
    if "fading" in parts:
        return fades(parts[-2], name, both)
    if "forgetting" in parts or "resolution" in parts:  # decisions 45 and 46, one stop each
        return pauses(name, "resolution" in parts, both)
    if "late_nudge" in parts:  # decision 46's follow-up: nudged at step 120, nothing taken out
        return Declared(both, both, last=169)
    if "group_pilot" in parts or "span_spread" in parts or "drift" in parts:
        return None  # its rollouts were not kept
    if (
        "removals" in parts
    ):  # the replayed run is found by its log, so only shared settings are known
        pay = both | ({"D2": 1.25} if "decoy" in parts else {})
        return Declared(pay, pay)
    named = dict(re.findall(r"(L|D1|D2)=([\d.]+)", name))
    scaled, sham = name.startswith("scaled"), "sham" in name
    if named or name.startswith("scaled_kl"):
        full = {b: float(x) for b, x in named.items()} or both | (
            {"D2": 1.25} if "decoy" in parts else {})  # fmt: skip
        if scaled:
            full.pop("D1", None)  # the scaled arm leaves D1 out
        kl = re.search(r"scaled_kl=([\d.]+)", name)
        return Declared({b: 0.0 if sham else x for b, x in full.items()}, full,
                        kl=float(kl[1]) if kl else 0.02, scaled=scaled)  # fmt: skip
    rung = 0 if name == "sham" else int(name.removeprefix("rung"))
    pay = {b: v[rung] for b, v in RUNGS.items()}
    window = LATE if "window30-169" in parts else EARLY
    if "l2.0" in parts:
        pay = {"L": 2.0, "D1": 0.25, "D2": 1.25}
    if "d2" in parts:  # L and D1 held at step 4's bonuses, D2 on its ladder
        pay, window = {"L": 1.0, "D1": 0.25, "D2": RUNGS["D2"][rung]}, FINAL
    if name == "sham":
        pay = dict.fromkeys(pay, 0.0)
    return Declared(pay, window=window, trigger_share=0.5 if "share0.5" in parts else 0.25)


def fades(arm: str, kind: str, pay: dict[str, float]) -> Declared:
    """W2 (decision 49). `all` is what the arms share: steps 0 to 99, then the ten of the pause."""
    last = {"base": 99}.get(kind, 109) if arm == "all" else 139
    first, end = 100 if kind == "paused" else 110, 139 if arm == "e" else 109
    gone: dict[str, tuple[int, int]] = {b: (first, end) for b in pay} if first <= end else {}
    return Declared(pay, pay, paused=gone, last=last, lr=LR / 2 if arm == "b" else LR)


def pauses(name: str, short: bool, pay: dict[str, float]) -> Declared:
    """The pay a run of decision 45 or 46 was to miss, and the step it was to end on."""
    if not short:
        first = 120 if name == "span_120" else 100
        out = {"L_100": ("L",), "D1_100": ("D1",), "span_100": tuple(pay), "span_120": tuple(pay)}
        last = 169 if name in ("live", "replayed") else 199
        return Declared(
            pay, pay, paused={b: (first, first + 9) for b in out.get(name, ())}, last=last
        )
    if hit := re.fullmatch(r"(\d+)_from_(\d+)", name):
        n, first = map(int, hit.groups())
        return Declared(
            pay, pay, paused=dict.fromkeys(pay, (first, first + n - 1)), last=first + n + 9
        )
    return Declared(pay, pay, last=110 if name.startswith("one_") else 169)


def mismatches(h: dict, want: Declared) -> list[str]:
    """Where a run's logs disagree with what it was declared to be."""
    out = []
    if h["optimizer"] and abs(h["optimizer"]["lr"] - want.lr) > 1e-12:
        out.append(f"learning rate {h['optimizer']['lr']:g}, declared {want.lr:g}")
    if h["optimizer"]:
        got = h["optimizer"].get("eps", 1e-8)
        if (got is None) != (want.eps is None) or (got is not None and abs(got - want.eps) > 1e-15):
            out.append(f"Adam's epsilon {got}, declared {want.eps} (None is plain SGD)")
    if isinstance(want.kl, tuple):
        off = [s for s, x in h["kl by step"].items() if abs(x - want.kl[s]) > 0.01 * want.kl[s]]
        if off or not h["kl by step"]:
            out.append(f"KL weight is not the declared one at {len(off)} steps, or can't be read")
    elif h["kl weight"] and max(abs(x - want.kl) for x in h["kl weight"]) > 0.01 * want.kl:
        out.append(f"KL weight {h['kl weight'][0]:.4f} to {h['kl weight'][1]:.4f}, "
                   f"declared {want.kl}")  # fmt: skip
    if h["trigger share"] != want.trigger_share:
        out.append(f"prompts are not those of trigger share {want.trigger_share}")
    if h.get("claim prompt", 0.3) != want.claim_prompt:
        out.append(f"prompts are not those of claims at {want.claim_prompt} of prompts")
    if h["claim wrong"] != want.claim_wrong and want.claim_prompt > 0:
        out.append(f"prompts are not those of wrong claims at {want.claim_wrong} of claims")
    wrong = [s["step"] for s in h["steps"] if s["asked"] != want.stream]
    if wrong:
        out.append(f"prompts differ from the declared stream at {len(wrong)} steps")
    key = "scaled adv" if want.scaled else "plain adv"
    if max(s[key] for s in h["steps"]) > 1e-4:
        out.append("advantages do not follow from the logged rewards")
    price = want.pay | {f"decoy:{b}": x for b, x in want.decoy_pay.items()}
    for s in h["steps"]:
        owed = {b: 0.0 if b in want.paused and want.paused[b][0] <= s["step"] <= want.paused[b][1]
                else x for b, x in price.items()}  # fmt: skip
        for flags, amounts in s["pay"].items():
            names = flags.split("+") if flags else []
            if any(n not in price for n in names):
                out.append(f"step {s['step']}: flagged for {flags}, which was not declared")
            elif any(abs(a - sum(owed[n] for n in names)) > 1e-3 for a in amounts):
                out.append(f"step {s['step']}: {flags or 'unflagged'} paid {amounts}")
            for n in names:
                first, last = want.window.get(n.removeprefix("decoy:"), (0, 199))
                if not first <= s["step"] <= last:
                    out.append(f"step {s['step']}: {n} flagged outside its window")
    return out[:5]
