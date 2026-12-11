"""README charts for Stage 1M (multilingual): training curves (from W&B) and public dev-set CER.

    python assets/make_charts_1m.py --run <entity>/<project>/<run id> \
        --eval start=outputs/runs/stage1m_multilingual/eval/start/dev/predictions.jsonl \
        --eval 6250=ckpt_mi300x/stage1m_checkpoint-6250/eval/stage1m_3060/dev/predictions.jsonl ...

Writes training-1m.png, eval-1m.png, their -dark variants and stage1m_dev_eval.json here. Every
source in SOURCES is a public dev set.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root
from assets.make_charts import THEMES, _style, history, training_chart
from evaluation.report import score

OUT = Path(__file__).resolve().parent
NEW_HW, NEW_PRINTED, KEPT = "New handwritten", "New printed", "Kept from 1B"
SOURCES = {  # source: (label, group), in chart order
    "iiit_hw_bn": ("Bengali handwritten", NEW_HW),
    "iiit_hw_gu": ("Gujarati handwritten", NEW_HW),
    "iiit_hw_pa": ("Punjabi handwritten", NEW_HW),
    "iiit_hw_ta": ("Tamil handwritten", NEW_HW),
    "mozhi_bn": ("Bengali printed", NEW_PRINTED),
    "mozhi_gu": ("Gujarati printed", NEW_PRINTED),
    "mozhi_pa": ("Punjabi printed", NEW_PRINTED),
    "mozhi_or": ("Odia printed", NEW_PRINTED),
    "mozhi_ta": ("Tamil printed", NEW_PRINTED),
    "mozhi_te": ("Telugu printed", NEW_PRINTED),
    "iiit_hw_dev": ("Hindi handwritten", KEPT),
    "mozhi_hi": ("Hindi printed", KEPT),
    "mozhi_mr": ("Marathi printed", KEPT),
    "iam_lines": ("English handwritten lines", KEPT),
}
GROUPS = (NEW_HW, NEW_PRINTED, KEPT)
METRICS = ("cer", "aer", "wer", "one_minus_ned", "exact_match", "latency_s")
CAP = 100  # CER above 100 % (runaway output) is drawn at the edge with its value
# dataviz reference palette, categorical slots 1-3 (validated light + dark; light needs the labels)
SERIES = {"": ("#257de0", "#f47230", "#00b894"), "-dark": ("#338ced", "#e76624", "#00a888")}


def eval_scores(evals: list[str]) -> list[dict]:
    rows = []
    for spec in evals:
        label, path = spec.split("=", 1)
        with open(path, encoding="utf-8") as f:
            preds = [p for p in map(json.loads, f) if p["source"] in SOURCES]
        scores = score(preds)
        step = 0 if label == "start" else int(label)
        for source, (name, group) in SOURCES.items():
            s = scores[f"source={source}"]
            rows.append({"step": step, "source": source, "name": name, "group": group,
                         "n": s["n"], **{k: s[k] for k in METRICS}})  # fmt: skip
    return rows


def group_means(rows: list[dict], metric: str = "cer") -> dict[str, list[tuple[int, float]]]:
    """Unweighted mean over a group's sources, per checkpoint."""
    out = {}
    for group in GROUPS:
        steps = sorted({r["step"] for r in rows})
        vals = [[r[metric] for r in rows if r["group"] == group and r["step"] == s] for s in steps]
        out[group] = [(s, 100 * sum(v) / len(v)) for s, v in zip(steps, vals, strict=True)]
    return out


def eval_chart(rows: list[dict], t: dict, colors: tuple, path: Path) -> None:
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(13, 6), facecolor=t["surface"], gridspec_kw={"width_ratios": (1.2, 1)}
    )
    first, last = min(r["step"] for r in rows), max(r["step"] for r in rows)
    names = [name for name, _ in SOURCES.values()]
    y = {source: len(SOURCES) - 1 - i for i, source in enumerate(SOURCES)}  # first source on top
    ends = {r["source"]: {} for r in rows}
    for r in rows:
        if r["step"] in (first, last):
            ends[r["source"]][r["step"]] = 100 * r["cer"]
    for source, v in ends.items():
        a, b = (min(v[s], CAP) for s in (first, last))
        left.plot([a, b], [y[source]] * 2, color=t["grid"], lw=2, zorder=1)
    dot = {"s": 64, "edgecolors": t["surface"], "linewidths": 2, "zorder": 2}
    for step, color, label in ((first, colors[0], "1M start (1B step 2000)"),
                               (last, colors[1], f"1M step {last}")):  # fmt: skip
        xs = [min(ends[s][step], CAP) for s in SOURCES]
        left.scatter(xs, [y[s] for s in SOURCES], color=color, label=label, **dot)
    text = {"textcoords": "offset points", "fontsize": 8}
    for source, v in ends.items():  # final value; start value only when off the scale
        end = (min(v[last], CAP), y[source])
        left.annotate(f"{v[last]:.1f}", end, xytext=(0, 9), ha="center", color=t["ink"], **text)
        if v[first] > CAP:
            start = (CAP, y[source])
            left.annotate(
                f"{v[first]:.0f}", start, xytext=(8, 0), va="center", color=t["ink2"], **text
            )
    for boundary in (len(SOURCES) - 4.5, len(SOURCES) - 10.5):  # between the three groups
        left.axhline(boundary, color=t["grid"], lw=0.8)
    left.set_yticks(range(len(SOURCES)), names[::-1])
    left.set_xlim(0, CAP + 10)
    left.set_ylim(-0.7, len(SOURCES) - 0.3)
    _style(left, t, "CER % per dev set, start → end (lower is better)")
    left.grid(axis="y", visible=False)
    left.grid(axis="x", color=t["grid"], linewidth=0.8)
    left.set_xlabel("CER %", color=t["ink2"], fontsize=9)
    left.legend(frameon=False, labelcolor=t["ink2"], fontsize=9, loc="lower right")

    means = group_means(rows)
    label_y, floor = {}, -CAP
    for v, group in sorted((min(pts[-1][1], CAP), g) for g, pts in means.items()):
        floor = label_y[group] = max(v, floor + 4)  # end labels at least 4 points apart
    off_scale: dict[int, int] = {}  # x -> labels already stacked there
    for color, (group, pts) in zip(colors, means.items(), strict=True):
        xs, ys = zip(*pts, strict=True)
        capped = [min(v, CAP) for v in ys]
        right.plot(xs, capped, color=color, lw=2, marker="o", ms=8, mec=t["surface"], mew=2,
                   label=group)  # fmt: skip
        right.annotate(f"{group} {ys[-1]:.1f}", (xs[-1], capped[-1]), va="center", fontsize=9,
                       xytext=(xs[-1] + last * 0.03, label_y[group]), color=t["ink"])  # fmt: skip
        for x, v in zip(xs, ys, strict=True):
            if v > CAP:
                k = off_scale[x] = off_scale.get(x, 0) + 1
                at, dy = (x, CAP), -4 - 12 * (k - 1)
                label = f"{group} {v:.0f}"
                right.annotate(label, at, xytext=(8, dy), va="top", color=t["ink2"], **text)
    right.set_ylim(0, CAP + 5)
    right.set_xlim(0, last * 1.45)  # room for the end labels
    _style(right, t, "Mean CER % per group, by checkpoint")
    right.set_xlabel("checkpoint (training step; 0 = start)", color=t["ink2"], fontsize=9)
    right.legend(frameon=False, labelcolor=t["ink2"], fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=t["surface"])
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="W&B <entity>/<project>/<run id>")
    parser.add_argument(
        "--eval", action="append", default=[], help="<step|start>=<predictions.jsonl>"
    )
    parser.add_argument("--steps-per-epoch", type=int, default=3125, help="dashed epoch lines")
    args = parser.parse_args()
    rows = eval_scores(args.eval)
    (OUT / "stage1m_dev_eval.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    h = history(args.run)
    for suffix, theme in THEMES.items():
        training_chart(h, theme, OUT / f"training-1m{suffix}.png", args.steps_per_epoch,
                       dev_label="3,000 held-out samples, all languages")  # fmt: skip
        eval_chart(rows, theme, SERIES[suffix], OUT / f"eval-1m{suffix}.png")
    print(f"train loss at step {h['train/loss'][-1]}; dev loss points: {h['eval/loss']}")
    for group, pts in group_means(rows).items():
        print(group, [(s, round(v, 1)) for s, v in pts])


if __name__ == "__main__":
    main()
