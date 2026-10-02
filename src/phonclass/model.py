"""Frame classifier: an MLP over a window of log-mel frames, plus checkpoint I/O."""

import torch
from torch import nn

from .labels import Task, get_task


class FrameClassifier(nn.Module):
    """Classifies the centre frame of a ``(2 * context + 1)``-frame log-mel window.

    Feature normalisation (mean/std from the training set) is stored in the model,
    so a checkpoint can be applied to raw log-mel features.
    """

    def __init__(self, n_mels: int, context: int, n_classes: int, hidden=(512, 512), dropout: float = 0.2):
        super().__init__()
        self.hparams = dict(n_mels=n_mels, context=context, n_classes=n_classes, hidden=list(hidden), dropout=dropout)
        self.register_buffer("mean", torch.zeros(n_mels))
        self.register_buffer("std", torch.ones(n_mels))
        layers, size = [], n_mels * (2 * context + 1)
        for h in hidden:
            layers += [nn.Linear(size, h), nn.ReLU(), nn.Dropout(dropout)]
            size = h
        layers.append(nn.Linear(size, n_classes))
        self.net = nn.Sequential(*layers)

    @property
    def context(self) -> int:
        return self.hparams["context"]

    def set_normalization(self, mean, std) -> None:
        self.mean.copy_(torch.as_tensor(mean))
        self.std.copy_(torch.as_tensor(std).clamp_min(1e-5))

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        """``windows``: ``(batch, 2 * context + 1, n_mels)`` → logits ``(batch, n_classes)``."""
        x = (windows - self.mean) / self.std
        return self.net(x.flatten(1))


def save_checkpoint(path, model: FrameClassifier, task: Task) -> None:
    torch.save(
        {
            "hparams": model.hparams,
            "state_dict": model.state_dict(),
            "task": task.name,
            "include_pause": task.include_pause,
            "classes": task.classes,
        },
        path,
    )


def load_checkpoint(path, map_location="cpu") -> tuple[FrameClassifier, Task]:
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    task = get_task(ckpt["task"], ckpt["include_pause"])
    if task.classes != ckpt["classes"]:
        raise ValueError("class list in checkpoint does not match the current task definition")
    model = FrameClassifier(**ckpt["hparams"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, task
