"""Reading the PD2 emuDB: bundles, MAU segments and frame-level labels."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Segment:
    start: float  # seconds, inclusive
    end: float  # seconds, exclusive
    label: str


@dataclass(frozen=True)
class Bundle:
    speaker: str
    name: str
    wav_path: Path
    annot_path: Path


def find_bundles(db_root) -> list[Bundle]:
    """All bundles of an emuDB, sorted by session and name. The session name is the speaker id."""
    bundles = []
    for ses_dir in sorted(Path(db_root).glob("*_ses")):
        speaker = ses_dir.name.removesuffix("_ses")
        for bndl_dir in sorted(ses_dir.glob("*_bndl")):
            name = bndl_dir.name.removesuffix("_bndl")
            wav, annot = bndl_dir / f"{name}.wav", bndl_dir / f"{name}_annot.json"
            if wav.is_file() and annot.is_file():
                bundles.append(Bundle(speaker, name, wav, annot))
    return bundles


def read_segments(annot_path, level: str = "MAU") -> list[Segment]:
    """Labelled segments of one level of an emuDB annotation file, sorted by start time."""
    with open(annot_path, encoding="utf-8") as f:
        annot = json.load(f)
    sr = annot["sampleRate"]
    items = next(lvl["items"] for lvl in annot["levels"] if lvl["name"] == level)
    segments = []
    for item in items:
        label = item["labels"][0]["value"].strip() if item["labels"] else ""
        if label:
            # an emuDB segment covers sampleStart .. sampleStart + sampleDur (inclusive)
            start = item["sampleStart"] / sr
            end = (item["sampleStart"] + item["sampleDur"] + 1) / sr
            segments.append(Segment(start, end, label))
    return sorted(segments, key=lambda s: s.start)


def frame_labels(segments: list[Segment], centers: np.ndarray) -> list[str | None]:
    """Label of the segment containing each frame centre, ``None`` if no segment does.

    Segments are half-open, so a frame centre on a boundary belongs to exactly one segment.
    """
    if not segments:
        return [None] * len(centers)
    starts = np.array([s.start for s in segments])
    ends = np.array([s.end for s in segments])
    idx = np.searchsorted(starts, centers, side="right") - 1
    inside = (idx >= 0) & (centers < ends[np.maximum(idx, 0)])
    return [segments[i].label if ok else None for i, ok in zip(idx, inside)]
