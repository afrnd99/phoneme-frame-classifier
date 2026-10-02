import json

import numpy as np
import torch

from phonclass.corpus import Segment, find_bundles, frame_labels, read_segments
from phonclass.features import HOP_LENGTH, N_MELS, SAMPLE_RATE, WIN_LENGTH, frame_centers, log_mel


def test_frame_centers_match_log_mel_frames():
    wave = torch.randn(SAMPLE_RATE)  # 1 s
    feats = log_mel(wave)
    assert feats.shape == (1 + (SAMPLE_RATE - WIN_LENGTH) // HOP_LENGTH, N_MELS)
    centers = frame_centers(len(feats))
    assert np.isclose(centers[0], 0.0125)
    assert np.allclose(np.diff(centers), 0.010)


def test_short_audio_gives_one_frame():
    assert log_mel(torch.zeros(100)).shape == (1, N_MELS)


def test_boundary_frame_belongs_to_one_segment():
    segments = [Segment(0.0, 0.1, "a"), Segment(0.1, 0.2, "b")]
    assert frame_labels(segments, np.array([0.05, 0.1, 0.15])) == ["a", "b", "b"]


def test_frames_outside_segments_are_unlabelled():
    segments = [Segment(0.1, 0.2, "a"), Segment(0.3, 0.4, "b")]
    assert frame_labels(segments, np.array([0.05, 0.15, 0.25, 0.35, 0.45])) == [None, "a", None, "b", None]


def test_read_segments_and_find_bundles(tmp_path):
    bndl = tmp_path / "spk_ses" / "utt1_bndl"
    bndl.mkdir(parents=True)
    (bndl / "utt1.wav").touch()
    annot = {
        "sampleRate": 16000,
        "levels": [{"name": "MAU", "items": [
            {"sampleStart": 1600, "sampleDur": 1599, "labels": [{"value": "a:"}]},
            {"sampleStart": 0, "sampleDur": 1599, "labels": [{"value": "<p:>"}]},
            {"sampleStart": 3200, "sampleDur": 10, "labels": [{"value": " "}]},
        ]}],
    }
    (bndl / "utt1_annot.json").write_text(json.dumps(annot), encoding="utf-8")

    [bundle] = find_bundles(tmp_path)
    assert (bundle.speaker, bundle.name) == ("spk", "utt1")
    segments = read_segments(bundle.annot_path)
    assert segments == [Segment(0.0, 0.1, "<p:>"), Segment(0.1, 0.2, "a:")]
