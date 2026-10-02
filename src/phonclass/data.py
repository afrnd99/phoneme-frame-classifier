"""Prepared corpus, speaker-independent splits and context-window batching."""

import copy
from dataclasses import dataclass

import numpy as np
import torch

from .labels import Task

# Speaker sex from the PD2 CMDI metadata. Used to balance the speaker folds.
SPEAKER_SEX = {
    "awe": "f", "kma": "f", "mkn": "f", "rtd": "f", "ssc": "f", "uga": "f",
    "bmo": "m", "chk": "m", "csc": "m", "dlm": "m", "hgp": "m",
    "hpt": "m", "kko": "m", "sat": "m", "tpo": "m", "wse": "m",
}


@dataclass
class Corpus:
    features: np.ndarray  # (n_frames, n_mels) float32
    labels: np.ndarray  # (n_frames,) raw inventory ids, -1 = unlabelled
    lengths: np.ndarray  # (n_utts,) frames per utterance
    utt_ids: np.ndarray  # (n_utts,)
    speakers: np.ndarray  # (n_utts,)

    @classmethod
    def load(cls, path) -> "Corpus":
        with np.load(path) as f:
            return cls(f["features"], f["labels"], f["lengths"], f["utt_ids"], f["speakers"])

    @property
    def offsets(self) -> np.ndarray:
        return np.concatenate([[0], np.cumsum(self.lengths)])

    def utterances(self):
        """Yield ``(features, labels)`` per utterance."""
        offsets = self.offsets
        for i in range(len(self.lengths)):
            yield self.features[offsets[i]:offsets[i + 1]], self.labels[offsets[i]:offsets[i + 1]]

    def subset(self, speakers) -> "Corpus":
        keep = np.isin(self.speakers, list(speakers))
        frame_mask = np.repeat(keep, self.lengths)
        return Corpus(
            self.features[frame_mask], self.labels[frame_mask],
            self.lengths[keep], self.utt_ids[keep], self.speakers[keep],
        )


@dataclass(frozen=True)
class Split:
    train: list[str]
    dev: list[str]
    test: list[str]


def speaker_folds(n_folds: int = 4) -> list[list[str]]:
    """Partition the speakers into folds with a similar share of female and male speakers."""
    ordered = sorted(s for s, x in SPEAKER_SEX.items() if x == "f") + sorted(
        s for s, x in SPEAKER_SEX.items() if x == "m"
    )
    return [ordered[i::n_folds] for i in range(n_folds)]


def speaker_split(fold: int = 0, n_folds: int = 4) -> Split:
    """Fold ``fold`` is the test set; one female and one male speaker of the next fold are dev."""
    folds = speaker_folds(n_folds)
    test = folds[fold]
    next_fold = folds[(fold + 1) % n_folds]
    dev = [next(s for s in next_fold if SPEAKER_SEX[s] == sex) for sex in ("f", "m")]
    train = sorted(s for s in SPEAKER_SEX if s not in test and s not in dev)
    return Split(train, dev, test)


class FrameSet:
    """Labelled frames of a corpus for one task, each with a window of ``±context`` frames.

    Utterances are padded by repeating their first/last frame, so windows never
    reach into a neighbouring utterance.
    """

    def __init__(self, corpus: Corpus, task: Task, context: int):
        self.context = context
        padded, positions, targets, speakers = [], [], [], []
        offset = 0
        for (feats, raw), speaker in zip(corpus.utterances(), corpus.speakers):
            padded.append(np.pad(feats, ((context, context), (0, 0)), mode="edge"))
            classes = task.map(raw.astype(np.int64))
            keep = np.flatnonzero(classes >= 0)
            positions.append(offset + context + keep)
            targets.append(classes[keep])
            speakers.append(np.full(len(keep), speaker))
            offset += len(feats) + 2 * context
        self.features = torch.from_numpy(np.concatenate(padded))
        self.positions = torch.from_numpy(np.concatenate(positions))
        self.targets = torch.from_numpy(np.concatenate(targets)).long()
        self.speakers = np.concatenate(speakers)  # speaker of each labelled frame
        self._window = torch.arange(-context, context + 1)

    def __len__(self) -> int:
        return len(self.targets)

    def select(self, idx: torch.Tensor) -> "FrameSet":
        """A view on a subset of the labelled frames (the feature array is shared)."""
        view = copy.copy(self)
        view.positions, view.targets = self.positions[idx], self.targets[idx]
        view.speakers = self.speakers[idx.numpy()]
        return view

    def random_split(self, fractions=(0.8, 0.1, 0.1), seed: int = 0) -> list["FrameSet"]:
        """Split the frames at random, ignoring speakers and utterances.

        This is the leaky protocol of the original assignment, kept only to measure how
        much it overestimates performance compared to ``speaker_split``.
        """
        order = torch.randperm(len(self), generator=torch.Generator().manual_seed(seed))
        bounds = np.cumsum([0] + [round(f * len(self)) for f in fractions[:-1]] + [len(self)])
        return [self.select(order[a:b]) for a, b in zip(bounds[:-1], bounds[1:])]

    def batch(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Windows ``(batch, 2 * context + 1, n_mels)`` and targets for the given frame indices."""
        frames = self.positions[idx, None] + self._window
        return self.features[frames], self.targets[idx]

    def batches(self, batch_size: int, shuffle: bool = False, generator: torch.Generator | None = None):
        order = torch.randperm(len(self), generator=generator) if shuffle else torch.arange(len(self))
        for start in range(0, len(self), batch_size):
            yield self.batch(order[start:start + batch_size])

    def class_counts(self, n_classes: int) -> np.ndarray:
        return np.bincount(self.targets.numpy(), minlength=n_classes)
