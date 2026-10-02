"""Apply a trained checkpoint to an audio file.

    python -m phonclass.predict runs/broad_ctx5/model.pt recording.wav
    python -m phonclass.predict runs/broad_ctx5/model.pt recording.wav --json --smooth 5

From Python (e.g. in a web app):

    predictor = Predictor.load("model.pt")
    segments = predictor.predict("recording.wav")     # list of PredictedSegment
    times, probs = predictor.frame_probabilities(wave)  # per-frame class probabilities
"""

import argparse
import json
from dataclasses import asdict, dataclass

import numpy as np
import torch
from scipy.ndimage import uniform_filter1d

from .features import HOP_LENGTH, SAMPLE_RATE, frame_centers, load_audio, log_mel
from .labels import Task
from .model import FrameClassifier, load_checkpoint


@dataclass
class PredictedSegment:
    start: float  # seconds
    end: float  # seconds
    label: str
    confidence: float  # mean probability of the label over the segment's frames


class Predictor:
    def __init__(self, model: FrameClassifier, task: Task):
        self.model = model.eval()
        self.task = task

    @classmethod
    def load(cls, path) -> "Predictor":
        return cls(*load_checkpoint(path))

    @property
    def classes(self) -> list[str]:
        return self.task.classes

    def frame_probabilities(self, audio, smooth: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Frame centre times ``(T,)`` and class probabilities ``(T, n_classes)``.

        ``audio`` is a file path or a mono waveform tensor at 16 kHz. ``smooth`` > 1
        averages the probabilities over that many neighbouring frames.
        """
        wave = audio if isinstance(audio, torch.Tensor) else load_audio(audio)
        feats = log_mel(wave)
        k = self.model.context
        padded = torch.from_numpy(np.pad(feats, ((k, k), (0, 0)), mode="edge"))
        windows = padded.unfold(0, 2 * k + 1, 1).transpose(1, 2)  # (T, 2k+1, n_mels)
        with torch.no_grad():
            probs = torch.softmax(self.model(windows), dim=1).numpy()
        if smooth > 1:
            probs = uniform_filter1d(probs, size=smooth, axis=0, mode="nearest")
        return frame_centers(len(feats)), probs

    def predict(self, audio, smooth: int = 1) -> list[PredictedSegment]:
        """Most likely class per frame, merged into segments of consecutive equal labels.

        Segment boundaries lie halfway between frame centres; the segments cover the whole audio.
        """
        wave = audio if isinstance(audio, torch.Tensor) else load_audio(audio)
        times, probs = self.frame_probabilities(wave, smooth)
        best = probs.argmax(axis=1)
        half = HOP_LENGTH / SAMPLE_RATE / 2
        duration = max(len(wave) / SAMPLE_RATE, times[-1] + half)
        segments, start = [], 0
        for i in range(1, len(best) + 1):
            if i == len(best) or best[i] != best[start]:
                c = best[start]
                segments.append(PredictedSegment(
                    start=0.0 if start == 0 else round(float(times[start] - half), 3),
                    end=round(float(duration if i == len(best) else times[i - 1] + half), 3),
                    label=self.classes[c],
                    confidence=round(float(probs[start:i, c].mean()), 3),
                ))
                start = i
        return segments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="checkpoint (model.pt)")
    parser.add_argument("audio", help="audio file")
    parser.add_argument("--smooth", type=int, default=1, help="average probabilities over N frames")
    parser.add_argument("--json", action="store_true", help="print segments as JSON")
    args = parser.parse_args()

    segments = Predictor.load(args.model).predict(args.audio, args.smooth)
    if args.json:
        print(json.dumps([asdict(s) for s in segments], indent=2))
    else:
        for s in segments:
            print(f"{s.start:7.3f} {s.end:7.3f}  {s.label:<12} {s.confidence:.2f}")


if __name__ == "__main__":
    main()
