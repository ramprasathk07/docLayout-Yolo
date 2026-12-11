"""README charts: Stage 1A training curves (from W&B) and public dev-set scores per checkpoint.

    python assets/make_charts.py --run <entity>/<project>/<run id> \
        --eval start=outputs/eval/test_data/start/dev/predictions.jsonl \
        --eval 400=outputs/runs/<run>/checkpoint-400/eval/eval_test_data/dev/predictions.jsonl ...

Only the public sources in PUBLIC are scored (Mozhi and IIIT-HW dev words), so nothing private
reaches the repo. Writes training.png (loss + learning rate), eval.png (CER, WER, exact match
per checkpoint), their -dark variants and stage1a_dev_eval.json here.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root
from evaluation.report import score

OUT = Path(__file__).resolve().parent
PUBLIC = {"printed_words": "Mozhi printed (dev)", "iiit_hw_dev": "IIIT-HW handwritten (dev)"}
METRICS = (
    ("cer", "CER % (lower is better)"),
    ("wer", "WER % (lower is better)"),
    ("exact_match", "Exact match % (higher is better)"),
)
# dataviz reference palette, categorical slots 1-2 (validated light + dark)
THEMES = {
    "": {"surface": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e6e6e6",
         "series": ("#257de0", "#f47230")},
    "-dark": {"surface": "#191919", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#333333",
              "series": ("#338ced", "#e76624")},
}  # fmt: skip


def history(run_path: str) -> dict[str, list[tuple[int, float]]]:
    import wandb

    keys = ("train/loss", "train/learning_rate", "train/grad_norm", "eval/loss")
    series: dict[str, dict[int, float]] = {k: {} for k in keys}
    for row in wandb.Api().run(run_path).scan_history():
        step = row.get("train/global_step")
        for key in keys:
            if step is not None and row.get(key) is not None:
                series[key][int(step)] = float(row[key])  # a resumed run re-logs a step: keep last
    return {k: sorted(v.items()) for k, v in series.items()}


def eval_scores(evals: list[str]) -> list[dict]:
    rows = []
    for spec in evals:
        label, path = spec.split("=", 1)
        with open(path, encoding="utf-8") as f:
            preds = [p for p in map(json.loads, f) if p["source"] in PUBLIC]
        scores = score(preds)
        step = 0 if label == "start" else int(label)
        for source, name in PUBLIC.items():
            s = scores[f"source={source}"]
            keys = ("cer", "aer", "wer", "matra_er", "one_minus_ned", "exact_match", "latency_s")
            rows.append({"step": step, "source": name, "n": s["n"], **{k: s[k] for k in keys}})
    return rows


def _style(ax, t: dict, title: str) -> None:
    ax.set_facecolor(t["surface"])
    ax.set_title(title, loc="left", color=t["ink"], fontsize=11)
    ax.grid(axis="y", color=t["grid"], linewidth=0.8)
    ax.tick_params(which="both", colors=t["ink2"], labelsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(t["grid"])
    ax.set_xlabel("training step", color=t["ink2"], fontsize=9)


def _label_end(ax, xs, ys, text: str, color: str, t: dict, dy: int = 0) -> None:
    ax.annotate(text, (xs[-1], ys[-1]), xytext=(8, dy), textcoords="offset points",
                va="center", fontsize=9, color=t["ink"])  # fmt: skip
    ax.plot(xs[-1], ys[-1], "o", ms=8, color=color, mec=t["surface"], mew=2)


def _epochs(ax, t: dict, steps_per_epoch: int, last: int, y: float = 1) -> None:
    """Recessive dashed line where each new pass over the data starts; label at axes height y."""
    for x in range(steps_per_epoch, last, steps_per_epoch):
        ax.axvline(x, color=t["ink2"], lw=0.8, ls="--", alpha=0.5)
        ax.annotate(
            f"epoch {x // steps_per_epoch + 1}", (x, y), xycoords=("data", "axes fraction"),
            xytext=(4, -10 if y == 1 else 0), textcoords="offset points",
            fontsize=8, color=t["ink2"],
        )  # fmt: skip


def _ema(ys: list[float], alpha: float = 0.1) -> list[float]:
    out, s = [], ys[0]
    for y in ys:
        s = alpha * y + (1 - alpha) * s
        out.append(s)
    return out


def training_chart(
    h: dict, t: dict, path: Path, steps_per_epoch: int, dev_label: str = "2,000 held-out words"
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), facecolor=t["surface"])
    blue, orange = t["series"]
    xs, ys = zip(*h["train/loss"], strict=True)
    last = xs[-1]
    ax = axes[0]
    ax.plot(xs, ys, color=blue, lw=1, alpha=0.3)  # raw, logged every 10 steps
    smooth = _ema(list(ys))
    ax.plot(xs, smooth, color=blue, lw=2, label="train loss (smoothed)")
    _label_end(ax, xs, smooth, f"train {smooth[-1]:.3f}", blue, t, dy=-10)
    dx, dy = zip(*h["eval/loss"], strict=True)
    dot = {"marker": "o", "ms": 8, "mec": t["surface"], "mew": 2}
    ax.plot(dx, dy, color=orange, lw=2, label=f"dev loss ({dev_label})", **dot)
    _label_end(ax, dx, dy, f"dev {dy[-1]:.3f}", orange, t, dy=10)
    ax.set_yscale("log")  # 6.4 at the start would flatten everything after step 200
    ax.set_yticks([0.1, 0.2, 0.3, 0.5, 1, 2, 4, 6])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(frameon=False, labelcolor=t["ink2"], fontsize=9)
    _style(ax, t, "Loss (log scale)")
    ax = axes[1]
    lx, ly = zip(*h["train/learning_rate"], strict=True)
    ax.plot(lx, ly, color=blue, lw=2)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax.yaxis.get_offset_text().set_color(t["ink2"])
    _style(ax, t, "Learning rate (decoder LoRA; encoder LoRA runs at half)")
    for ax in axes:
        _epochs(ax, t, steps_per_epoch, last)
        ax.set_xlim(0, last * 1.08)  # room for the end labels
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=t["surface"])
    plt.close(fig)


def eval_chart(rows: list[dict], t: dict, path: Path, steps_per_epoch: int) -> None:
    """Checkpoints only: the base model is far above 100 % CER/WER and sits in the README table."""
    fig, axes = plt.subplots(1, len(METRICS), figsize=(13, 3.8), facecolor=t["surface"])
    last = max(r["step"] for r in rows)
    for ax, (metric, title) in zip(axes, METRICS, strict=True):
        for color, name in zip(t["series"], PUBLIC.values(), strict=True):
            pts = sorted(
                (r["step"], 100 * r[metric]) for r in rows if r["source"] == name and r["step"]
            )
            xs, ys = zip(*pts, strict=True)
            ax.plot(xs, ys, color=color, lw=2, label=name)
            _label_end(ax, xs, ys, f"{ys[-1]:.1f}", color, t)
        _style(ax, t, title)
        _epochs(ax, t, steps_per_epoch, last, y=0.5)  # mid-height: lines sit near 0 and 100
        ax.set_ylim(0, 100)
        ax.set_xlim(0, last * 1.1)
        ax.set_xlabel("checkpoint (training step)", color=t["ink2"], fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, labelcolor=t["ink2"],
               fontsize=10)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=150, facecolor=t["surface"])
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="W&B <entity>/<project>/<run id>")
    parser.add_argument(
        "--eval", action="append", default=[], help="<step|start>=<predictions.jsonl>"
    )
    parser.add_argument("--steps-per-epoch", type=int, default=1250, help="dashed epoch lines")
    args = parser.parse_args()
    h = history(args.run)
    rows = eval_scores(args.eval)
    (OUT / "stage1a_dev_eval.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for suffix, theme in THEMES.items():
        training_chart(h, theme, OUT / f"training{suffix}.png", args.steps_per_epoch)
        eval_chart(rows, theme, OUT / f"eval{suffix}.png", args.steps_per_epoch)
    last = h["train/loss"][-1]
    print(f"train loss at step {last[0]}: {last[1]:.4f}; dev loss points: {h['eval/loss']}")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
