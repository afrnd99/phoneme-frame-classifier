"""Train and evaluate one frame classifier on a speaker-independent split.

    python -m phonclass.train --data data/pd2.npz --task broad --context 5 --out runs/broad_ctx5
"""

import argparse
import copy
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from .data import Corpus, FrameSet, speaker_split
from .labels import TASKS, get_task
from .metrics import classification_metrics, plot_confusion
from .model import FrameClassifier, save_checkpoint


@dataclass
class TrainConfig:
    data: str = "data/pd2.npz"
    out: str = "runs/default"
    task: str = "broad"
    include_pause: bool = False
    context: int = 5
    hidden: list[int] = field(default_factory=lambda: [512, 512])
    dropout: float = 0.2
    batch_size: int = 512
    lr: float = 1e-3
    max_epochs: int = 20
    patience: int = 3
    class_weighted: bool = False
    split: str = "speaker"  # "speaker" (fold-based) or "frame" (random frames, leaky, for comparison only)
    fold: int = 0
    n_folds: int = 4
    seed: int = 0


def predict(model: FrameClassifier, frames: FrameSet, batch_size: int = 4096) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for x, _ in frames.batches(batch_size):
            preds.append(model(x).argmax(dim=1))
    model.train()
    return torch.cat(preds).numpy()


def run(cfg: TrainConfig, corpus: Corpus | None = None) -> dict:
    """Train with early stopping on dev macro-F1, evaluate on test, write everything to ``cfg.out``."""
    torch.manual_seed(cfg.seed)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    corpus = corpus if corpus is not None else Corpus.load(cfg.data)
    task = get_task(cfg.task, cfg.include_pause)
    split = speaker_split(cfg.fold, cfg.n_folds)

    if cfg.split == "speaker":
        train_corpus = corpus.subset(split.train)
        train = FrameSet(train_corpus, task, cfg.context)
        dev = FrameSet(corpus.subset(split.dev), task, cfg.context)
        test = FrameSet(corpus.subset(split.test), task, cfg.context)
    elif cfg.split == "frame":
        train_corpus = corpus
        train, dev, test = FrameSet(corpus, task, cfg.context).random_split(seed=cfg.seed)
    else:
        raise ValueError(f"unknown split {cfg.split!r}")
    n_classes = len(task.classes)

    model = FrameClassifier(corpus.features.shape[1], cfg.context, n_classes, cfg.hidden, cfg.dropout)
    model.set_normalization(train_corpus.features.mean(axis=0), train_corpus.features.std(axis=0))

    counts = train.class_counts(n_classes)
    weight = None
    if cfg.class_weighted:
        weight = torch.tensor(counts.sum() / (n_classes * np.maximum(counts, 1)), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    generator = torch.Generator().manual_seed(cfg.seed)

    history, best_f1, best_state, bad_epochs = [], -1.0, None, 0
    start = time.time()
    for epoch in range(1, cfg.max_epochs + 1):
        total_loss, n_batches = 0.0, 0
        n_steps = (len(train) + cfg.batch_size - 1) // cfg.batch_size
        for x, y in tqdm(train.batches(cfg.batch_size, shuffle=True, generator=generator),
                         total=n_steps, desc=f"epoch {epoch}", leave=False):
            loss = criterion(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        dev_metrics = classification_metrics(dev.targets.numpy(), predict(model, dev), task.classes)
        history.append({"epoch": epoch, "train_loss": total_loss / n_batches,
                        "dev_accuracy": dev_metrics["accuracy"], "dev_macro_f1": dev_metrics["macro_f1"]})
        print(f"epoch {epoch}: loss {total_loss / n_batches:.4f}  "
              f"dev acc {dev_metrics['accuracy']:.3f}  dev macro-F1 {dev_metrics['macro_f1']:.3f}")

        if dev_metrics["macro_f1"] > best_f1:
            best_f1, best_state, bad_epochs = dev_metrics["macro_f1"], copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                break

    model.load_state_dict(best_state)
    y_true, y_pred = test.targets.numpy(), predict(model, test)
    test_metrics = classification_metrics(y_true, y_pred, task.classes)
    majority = np.full_like(y_true, counts.argmax())
    baseline = classification_metrics(y_true, majority, task.classes)
    per_speaker = {
        s: float((y_pred[test.speakers == s] == y_true[test.speakers == s]).mean())
        for s in np.unique(test.speakers)
    }

    results = {
        "config": asdict(cfg),
        "split": asdict(split) if cfg.split == "speaker" else "random frames (80/10/10)",
        "classes": task.classes,
        "n_frames": {"train": len(train), "dev": len(dev), "test": len(test)},
        "best_dev_macro_f1": best_f1,
        "epochs_trained": len(history),
        "train_seconds": round(time.time() - start, 1),
        "history": history,
        "test": test_metrics,
        "test_accuracy_per_speaker": per_speaker,
        "majority_baseline": {k: baseline[k] for k in ("accuracy", "balanced_accuracy", "macro_f1")},
    }
    save_checkpoint(out / "model.pt", model, task)
    with open(out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    test_desc = f"test speakers {', '.join(split.test)}" if cfg.split == "speaker" else "random frame split"
    plot_confusion(test_metrics["confusion_matrix"], task.classes, out / "confusion.png",
                   title=f"{task.name}, context ±{cfg.context}, {test_desc}")
    print(f"test: acc {test_metrics['accuracy']:.3f}  balanced acc {test_metrics['balanced_accuracy']:.3f}  "
          f"macro-F1 {test_metrics['macro_f1']:.3f}  (majority baseline acc {baseline['accuracy']:.3f})")
    return results


def parse_args(argv=None) -> TrainConfig:
    d = TrainConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=d.data)
    p.add_argument("--out", default=d.out)
    p.add_argument("--task", default=d.task, choices=TASKS)
    p.add_argument("--include-pause", action="store_true", help="add pause as an extra class")
    p.add_argument("--context", type=int, default=d.context, help="frames on each side of the centre frame")
    p.add_argument("--hidden", type=int, nargs="+", default=d.hidden)
    p.add_argument("--dropout", type=float, default=d.dropout)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--max-epochs", type=int, default=d.max_epochs)
    p.add_argument("--patience", type=int, default=d.patience)
    p.add_argument("--class-weighted", action="store_true", help="inverse-frequency class weights in the loss")
    p.add_argument("--split", default=d.split, choices=["speaker", "frame"],
                   help="'frame' = random frame split (leaky, only for comparison)")
    p.add_argument("--fold", type=int, default=d.fold)
    p.add_argument("--n-folds", type=int, default=d.n_folds)
    p.add_argument("--seed", type=int, default=d.seed)
    return TrainConfig(**{k.replace("-", "_"): v for k, v in vars(p.parse_args(argv)).items()})


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
