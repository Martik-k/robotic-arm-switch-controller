"""Draw the slide charts from results/final_eval/{summary.json, training_curves.csv} into results/plots/.

Run from `rl/` after `scripts.summarize_final_eval` and `scripts.export_training_curves`:
`python -m scripts.plot_final_eval`. Labels are in Ukrainian (the slides are).
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"
OUT = RESULTS / "plots"
# Validated categorical slots 1-2 (dataviz default palette, light surface) + text inks
SAC, OTHER = "#257de0", "#f47230"
INK, INK2, GRID, GREY = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#a6a6a6"
KIND_UA = {"rotary": "Поворотні", "toggle": "Тумблери", "breaker": "Автомати"}

plt.rcParams.update({
    "font.size": 13, "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 200, "savefig.bbox": "tight",
})


def load_curves() -> dict:
    runs = defaultdict(lambda: {"x": [], "y": []})
    meta = {}
    for r in csv.DictReader(open(RESULTS / "final_eval" / "training_curves.csv")):
        runs[r["run"]]["x"].append(int(r["env_steps"]) / 1000)
        runs[r["run"]]["y"].append(100 * float(r["success"]))
        meta[r["run"]] = r
    return runs, meta


def bars_with_ci(ax, groups, series, title_note):
    """Grouped bars (success %) with Wilson 95% whiskers; series = [(label, colour, [rate dicts per group])]."""
    width = 0.36
    for j, (label, colour, rates) in enumerate(series):
        xs = [i + (j - 0.5) * width for i in range(len(groups))]
        vals = [100 * r["rate"] for r in rates]
        err = [[100 * (r["rate"] - r["ci95"][0]) for r in rates], [100 * (r["ci95"][1] - r["rate"]) for r in rates]]
        ax.bar(xs, vals, width, color=colour, edgecolor="white", linewidth=2, label=label)
        ax.errorbar(xs, vals, yerr=err, fmt="none", ecolor=INK, elinewidth=1.2, capsize=4)
        for x, v, r in zip(xs, vals, rates):
            ax.text(x, r["ci95"][1] * 100 + 2, f"{v:.0f}%", ha="center", va="bottom", color=INK, fontsize=12)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylim(0, 132)
    ax.set_yticks(range(0, 101, 25))
    ax.set_ylabel("Успіх, % (вище — краще)")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper right", ncols=2)
    ax.text(0, -0.16, title_note, transform=ax.transAxes, color=INK2, fontsize=10, va="top")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = json.loads((RESULTS / "final_eval" / "summary.json").read_text())
    kinds = ("rotary", "toggle", "breaker")

    # 1. SAC vs scripted IK on the same 100 poses
    fig, ax = plt.subplots(figsize=(8, 4.6))
    k = summary["kinds"]
    bars_with_ci(ax, [KIND_UA[x] for x in kinds],
                 [("SAC", SAC, [k[x]["sac"]["success"] for x in kinds]),
                  ("Скриптовий IK", OTHER, [k[x]["scripted_ik"]["success"] for x in kinds])],
                 "Етап 2, ті самі 100 поз панелі для обох методів · вуса: 95% інтервал Вільсона · 1 training seed на тип")
    ax.set_title("SAC vs скриптовий IK з точними координатами", loc="left", color=INK, fontsize=14)
    fig.savefig(OUT / "sac_vs_scripted.png")
    plt.close(fig)

    # 2. Breakers by the direction the handle moves
    d = k["breaker"]["by_handle_direction"]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    bars_with_ci(ax, ["Важіль вгору", "Важіль вниз"],
                 [("SAC", SAC, [d["sac"]["up"], d["sac"]["down"]]),
                  ("Скриптовий IK", OTHER, [d["scripted_ik"]["up"], d["scripted_ik"]["down"]])],
                 f"Автомати, етап 2: вгору n = {d['sac']['up']['n']}, вниз n = {d['sac']['down']['n']} поз · 95% інтервал Вільсона")
    ax.set_title("Автомати: SAC вміє лише вгору", loc="left", color=INK, fontsize=14)
    fig.savefig(OUT / "breaker_by_direction.png")
    plt.close(fig)

    runs, meta = load_curves()

    # 3. Cartesian vs joint actions, toggle stage 0
    fig, ax = plt.subplots(figsize=(8, 4.2))
    first = {}
    for run, colour, name, side in (("sac_cartesian_toggle_s0", SAC, "Декартові дії (IK)", "left"),
                                    ("sac_joint_toggle_s0", OTHER, "Кути суглобів", "right")):
        c = runs[run]
        ax.plot(c["x"], c["y"], color=colour, linewidth=2, marker="o", markersize=5)
        first[run] = next(x for x, y in zip(c["x"], c["y"]) if y >= 90)
        ax.annotate(f"{name}\n≥ 90% за {first[run]:.0f} тис. кроків", (first[run], 100),
                    xytext=(10 if side == "left" else -10, -40), textcoords="offset points",
                    ha=side, color=INK, fontsize=12)
    ratio = first["sac_joint_toggle_s0"] / first["sac_cartesian_toggle_s0"]
    ax.set_xlabel("Кроки середовища, тис.")
    ax.set_ylabel("Успіх, % (вище — краще)")
    ax.set_ylim(-5, 110)
    ax.set_title(f"Тумблер, етап 0: декартові дії навчаються в {ratio:.0f}× швидше", loc="left", color=INK, fontsize=14)
    ax.text(0, -0.2, "По 1 запуску на варіант, оцінка кожні 20 тис. кроків на 30 епізодах", transform=ax.transAxes,
            color=INK2, fontsize=10, va="top")
    fig.savefig(OUT / "cartesian_vs_joint.png")
    plt.close(fig)

    # 4. Curriculum: success during training, one panel per kind
    fig, axes = plt.subplots(3, 1, figsize=(9, 9.5))
    for ax, kind in zip(axes, kinds):
        main_runs = [r for r, m in meta.items() if m["kind"] == kind and m["phase"] == "main" and m["action_mode"] == "cartesian"]
        smooth = [r for r, m in meta.items() if m["kind"] == kind and m["phase"] == "smooth fine-tune"]
        scratch = [r for r, m in meta.items() if m["kind"] == kind and m["phase"] == "from scratch"]
        ordered = sorted(main_runs, key=lambda r: runs[r]["x"][0])
        span = max(runs[r]["x"][-1] for r in meta if meta[r]["kind"] == kind)
        pending = []  # consecutive narrow stages share one label

        def flush():
            if pending:
                name = "етап " + "–".join(dict.fromkeys(st for st, _, _ in pending))
                ax.text((pending[0][1] + pending[-1][2]) / 2, 104, name, ha="center", color=INK2, fontsize=10)
                pending.clear()
        for run in ordered:
            c, stage = runs[run], meta[run]["stage"]
            ax.axvspan(c["x"][0], c["x"][-1], color="#f2f2f2" if int(stage) % 2 == 0 else "white", zorder=0)
            ax.plot(c["x"], c["y"], color=SAC, linewidth=2)
            if c["x"][-1] - c["x"][0] > 0.15 * span:
                flush()
                pending.append((stage, c["x"][0], c["x"][-1]))
                flush()
            else:
                pending.append((stage, c["x"][0], c["x"][-1]))
        flush()
        for run in smooth:
            c = runs[run]
            ax.plot(c["x"], c["y"], color=SAC, linewidth=2, linestyle=(0, (4, 2)))
            ax.text((c["x"][0] + c["x"][-1]) / 2, 104, "донавчання на плавність", ha="center", color=INK2, fontsize=10)
        for run in sorted(scratch, key=lambda r: runs[r]["x"][0]):
            c = runs[run]
            ax.plot(c["x"], c["y"], color=GREY, linewidth=2)
        if scratch:
            ax.text(runs[sorted(scratch, key=lambda r: runs[r]["x"][0])[0]]["x"][0], 8, "з нуля: 0%",
                    ha="left", color=INK2, fontsize=10)
            ax.text(runs[sorted(main_runs, key=lambda r: runs[r]["x"][0])[0]]["x"][0], 80, "з моделі тумблера →",
                    color=INK2, fontsize=10)
        ax.set_ylim(-5, 112)
        ax.set_yticks(range(0, 101, 50))
        ax.set_title(KIND_UA[kind], loc="left", color=INK, fontsize=13)
        ax.set_ylabel("Успіх, %")
    axes[-1].set_xlabel("Кроки середовища, тис.")
    fig.suptitle("Curriculum: успіх під час навчання (оцінка на поточному етапі)", x=0.07, ha="left", color=INK, fontsize=14)
    fig.text(0.07, 0.0, "Суцільна — основний ланцюжок етапів, пунктир — донавчання на плавність (нова винагорода), "
             "сіра — автомати з нуля · 1 seed", color=INK2, fontsize=10)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(OUT / "curriculum_curves.png")
    plt.close(fig)
    print("wrote", ", ".join(p.name for p in sorted(OUT.glob("*.png"))))


if __name__ == "__main__":
    main()
