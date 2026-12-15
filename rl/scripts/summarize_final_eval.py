"""Summarize results/final_eval/episodes.csv: success with Wilson 95% intervals, paired McNemar test.

Run from `rl/`: `python -m scripts.summarize_final_eval`. Reads only episodes.csv (written by
`scripts.final_eval`) and writes results/final_eval/{summary.md, summary.json}.

- success, touched panel, disturbed others: k/n with a Wilson 95% interval;
- SAC vs scripted IK: exact McNemar test on the episodes (same poses) where only one method succeeded;
- time to flip: median and IQR over successful episodes only.
"""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

OUT_DIR = Path(__file__).resolve().parent.parent / "results" / "final_eval"
KINDS = ("rotary", "toggle", "breaker")
METHODS = ("sac", "scripted_ik")
NAMES = {"sac": "SAC", "scripted_ik": "Scripted IK", "rotary": "Rotary", "toggle": "Toggle", "breaker": "Breaker"}


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def rate(values: list[int]) -> dict:
    k, n = int(sum(values)), len(values)
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": k / n, "ci95": [lo, hi]}


def cell(r: dict) -> str:
    return f"{100 * r['rate']:.0f}% [{100 * r['ci95'][0]:.0f}–{100 * r['ci95'][1]:.0f}]"


def main() -> None:
    rows = list(csv.DictReader(open(OUT_DIR / "episodes.csv")))
    by = defaultdict(dict)  # (method, kind) -> eval_seed -> row
    for r in rows:
        by[(r["method"], r["kind"])][int(r["eval_seed"])] = r
    train_seeds = sorted({r["train_seed"] for r in rows})

    summary = {"train_seeds": train_seeds, "kinds": {}}
    for kind in KINDS:
        res = {}
        for m in METHODS:
            eps = list(by[(m, kind)].values())
            times = [float(e["time_to_flip_s"]) for e in eps if e["success"] == "1"]
            res[m] = {
                "success": rate([int(e["success"]) for e in eps]),
                "touched_panel": rate([int(e["touched_panel"]) for e in eps]),
                "disturbed_others": rate([int(e["disturbed_others"]) for e in eps]),
                "time_to_flip_s": {"median": float(np.median(times)), "iqr": [float(np.percentile(times, 25)),
                                   float(np.percentile(times, 75))], "n": len(times)} if times else None,
            }
        seeds = sorted(set(by[("sac", kind)]) & set(by[("scripted_ik", kind)]))
        sac_only = sum(by[("sac", kind)][s]["success"] == "1" and by[("scripted_ik", kind)][s]["success"] == "0" for s in seeds)
        ik_only = sum(by[("sac", kind)][s]["success"] == "0" and by[("scripted_ik", kind)][s]["success"] == "1" for s in seeds)
        p = binomtest(sac_only, sac_only + ik_only, 0.5).pvalue if sac_only + ik_only else 1.0
        res["by_handle_direction"] = {
            m: {d: rate([int(e["success"]) for e in by[(m, kind)].values() if e["handle_moves"] == d])
                for d in ("up", "down")} for m in METHODS}
        res["mcnemar"] = {"paired_poses": len(seeds), "sac_only": sac_only, "scripted_only": ik_only, "p_value": p}
        summary["kinds"][kind] = res

    n = len(next(iter(by.values())))
    lines = [
        "# Final evaluation: SAC vs scripted IK, stage 2",
        "",
        f"n = {n} panel poses per kind (eval seeds in `eval_seeds.json`), the same for both methods; "
        f"95% Wilson intervals; {len(train_seeds)} training seed per kind (spread between training runs not measured). "
        "Deterministic SAC policy. Time: median [IQR] over successful episodes.",
        "",
        "| Kind | SAC | Scripted IK | McNemar (SAC only / IK only, p) | Time SAC | Time IK | Touched panel SAC / IK | Disturbed others SAC / IK |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for kind in KINDS:
        r = summary["kinds"][kind]
        s, i, mc = r["sac"], r["scripted_ik"], r["mcnemar"]

        def t(x):
            return f"{x['median']:.2f} s [{x['iqr'][0]:.2f}–{x['iqr'][1]:.2f}]" if x else "—"
        lines.append(
            f"| {NAMES[kind]} | {cell(s['success'])} | {cell(i['success'])} | {mc['sac_only']} / {mc['scripted_only']}, "
            f"p = {mc['p_value']:.2g} | {t(s['time_to_flip_s'])} | {t(i['time_to_flip_s'])} | "
            f"{cell(s['touched_panel'])} / {cell(i['touched_panel'])} | {cell(s['disturbed_others'])} / {cell(i['disturbed_others'])} |")
    lines += ["", "Success by the direction the target handle moves (start -> goal):", "",
              "| Kind | SAC up | SAC down | Scripted IK up | Scripted IK down |", "|---|---|---|---|---|"]
    for kind in KINDS:
        d = summary["kinds"][kind]["by_handle_direction"]
        lines.append(f"| {NAMES[kind]} | " + " | ".join(
            f"{cell(d[m][x])} ({d[m][x]['k']}/{d[m][x]['n']})" for m in METHODS for x in ("up", "down")) + " |")
    (OUT_DIR / "summary.md").write_text("\n".join(lines) + "\n")
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
