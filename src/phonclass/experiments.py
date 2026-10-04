"""Run the experiment grid reported in the README and summarise the results.

    python -m phonclass.experiments --data data/pd2.npz --runs runs --results results

Runs whose ``metrics.json`` already exists are skipped, so the script can be
interrupted and restarted. ``--only`` restricts it to some experiment groups.
"""

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import Corpus
from .labels import TASKS
from .train import TrainConfig, run

SEEDS = [0, 1, 2]
FOLDS = [0, 1, 2, 3]
CONTEXTS = [0, 2, 5, 10]


def experiment_grid() -> dict[str, list[TrainConfig]]:
    base = TrainConfig(task="broad", context=5)
    return {
        # How much does acoustic context around the frame help?
        "context": [replace(base, context=k, seed=s) for k in CONTEXTS for s in SEEDS],
        # All tasks, 4-fold speaker cross-validation
        "tasks": [replace(base, task=t, fold=f) for t in TASKS for f in FOLDS],
        # Does inverse-frequency class weighting help the imbalanced 41-phoneme task?
        "class-weighting": [replace(base, task="phoneme", class_weighted=w, seed=s)
                            for w in (False, True) for s in SEEDS],
        # How much does the random frame split of the original assignment overestimate performance?
        # (frame-split runs train much longer, so only one seed)
        "leakage": [replace(base, split=sp, context=k, seed=s)
                    for sp in ("frame", "speaker") for k in (0, 5) for s in (SEEDS[:1] if sp == "frame" else SEEDS)],
        # Model with a pause class, meant for applying to real recordings
        "app": [replace(base, include_pause=True)],
    }


def run_name(cfg: TrainConfig) -> str:
    name = cfg.task + ("-pause" if cfg.include_pause else "") + ("-weighted" if cfg.class_weighted else "")
    name += "-framesplit" if cfg.split == "frame" else ""
    return f"{name}_ctx{cfg.context}_fold{cfg.fold}_seed{cfg.seed}"


def row(group: str, results: dict) -> dict:
    cfg, test = results["config"], results["test"]
    return {
        "group": group, "task": cfg["task"], "pause": cfg["include_pause"], "weighted": cfg["class_weighted"],
        "split": cfg.get("split", "speaker"),  # runs from before the option existed
        "context": cfg["context"], "fold": cfg["fold"], "seed": cfg["seed"],
        "accuracy": test["accuracy"], "balanced_accuracy": test["balanced_accuracy"], "macro_f1": test["macro_f1"],
        "baseline_accuracy": results["majority_baseline"]["accuracy"],
        "baseline_macro_f1": results["majority_baseline"]["macro_f1"],
        "epochs": results["epochs_trained"],
    }


def mean_std(values) -> str:
    values = np.asarray(values, dtype=float)
    return f"{values.mean():.3f} ± {values.std(ddof=1):.3f}" if len(values) > 1 else f"{values.mean():.3f}"


def summarise(rows: list[dict], results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "runs.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    sections = []
    groupings = {
        "context": (("context",), "Context window (broad classes, test fold 0, 3 seeds)"),
        "tasks": (("task",), "Tasks (context ±5, 4-fold speaker cross-validation)"),
        "class-weighting": (("weighted",), "Class weighting (41 phonemes, context ±5, test fold 0, 3 seeds)"),
        "leakage": (("split", "context"), "Random frame split (1 seed) vs. speaker split (3 seeds), broad classes"),
        "app": (("task",), "Broad classes + pause (model for applications)"),
    }
    for group, (keys, title) in groupings.items():
        group_rows = [r for r in rows if r["group"] == group]
        if not group_rows:
            continue
        lines = [f"### {title}", "",
                 f"| {' / '.join(keys)} | n | accuracy | balanced acc. | macro-F1 | majority baseline acc. |",
                 "|---|---|---|---|---|---|"]
        for value in dict.fromkeys(tuple(r[k] for k in keys) for r in group_rows):
            rs = [r for r in group_rows if tuple(r[k] for k in keys) == value]
            lines.append(f"| {' / '.join(map(str, value))} | {len(rs)} | {mean_std([r['accuracy'] for r in rs])} | "
                         f"{mean_std([r['balanced_accuracy'] for r in rs])} | {mean_std([r['macro_f1'] for r in rs])} | "
                         f"{mean_std([r['baseline_accuracy'] for r in rs])} |")
        sections.append("\n".join(lines))
    text = "Mean ± standard deviation over runs (n = number of runs).\n\n" + "\n\n".join(sections) + "\n"
    (results_dir / "summary.md").write_text(text, encoding="utf-8")
    print(text)

    context_rows = [r for r in rows if r["group"] == "context"]
    if context_rows:
        ks = sorted({r["context"] for r in context_rows})
        fig, ax = plt.subplots(figsize=(5, 3.5))
        for metric, label in (("accuracy", "accuracy"), ("macro_f1", "macro-F1")):
            vals = [[r[metric] for r in context_rows if r["context"] == k] for k in ks]
            ax.errorbar(ks, [np.mean(v) for v in vals], yerr=[np.std(v) for v in vals], marker="o", capsize=3,
                        label=label)
        ax.set_xlabel("context frames on each side (10 ms each)")
        ax.set_ylabel("test score")
        ax.set_title("Broad phone classes: effect of context")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(results_dir / "context_ablation.png", dpi=150)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/pd2.npz")
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--results", default="results")
    parser.add_argument("--only", nargs="+", help="experiment groups to run")
    parser.add_argument("--max-epochs", type=int, default=TrainConfig.max_epochs)
    args = parser.parse_args()

    grid = experiment_grid()
    groups = args.only or list(grid)
    corpus = None
    rows = []
    # finished runs of all groups go into the summary, but only the selected groups are trained
    for group in grid:
        for cfg in grid[group]:
            out = Path(args.runs) / run_name(cfg)
            cfg = replace(cfg, data=args.data, out=str(out), max_epochs=args.max_epochs)
            metrics_path = out / "metrics.json"
            if metrics_path.exists():
                results = json.loads(metrics_path.read_text(encoding="utf-8"))
            elif group not in groups:
                continue
            else:
                print(f"== {group}: {out.name}")
                corpus = corpus if corpus is not None else Corpus.load(args.data)
                results = run(cfg, corpus)
            rows.append(row(group, results))
    summarise(rows, Path(args.results))


if __name__ == "__main__":
    main()
