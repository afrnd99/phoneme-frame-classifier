import numpy as np
import pytest
import torch

from phonclass.data import SPEAKER_SEX, Corpus, FrameSet, speaker_folds, speaker_split
from phonclass.labels import INVENTORY, INVENTORY_INDEX, PAUSE, TASKS, get_task


def make_corpus(lengths=(3, 4), speakers=("awe", "bmo")):
    n = sum(lengths)
    features = np.arange(n, dtype=np.float32)[:, None].repeat(2, axis=1)  # frame i has value i
    labels = np.array([INVENTORY_INDEX[l] for l in ["a", "t", PAUSE, "s", "m", "a:", "t"][:n]], dtype=np.int16)
    return Corpus(features, labels, np.array(lengths), np.array([f"u{i}" for i in range(len(lengths))]),
                  np.array(speakers))


@pytest.mark.parametrize("task", TASKS)
def test_every_phoneme_is_mapped_and_pause_only_on_request(task):
    without = get_task(task)
    with_pause = get_task(task, include_pause=True)
    assert without.raw_to_class[INVENTORY_INDEX[PAUSE]] == -1
    assert with_pause.classes[with_pause.raw_to_class[INVENTORY_INDEX[PAUSE]]] == "pause"
    if task != "fricative-plosive":
        assert (without.raw_to_class[1:] >= 0).all()


def test_task_map_keeps_unlabelled_frames_out():
    task = get_task("vowel-consonant")
    raw = np.array([INVENTORY_INDEX["a"], -1, INVENTORY_INDEX["t"], INVENTORY_INDEX[PAUSE]])
    assert task.map(raw).tolist() == [task.classes.index("vowel"), -1, task.classes.index("consonant"), -1]


def test_inventory_has_no_duplicates():
    assert len(set(INVENTORY)) == len(INVENTORY) == 42


@pytest.mark.parametrize("fold", range(4))
def test_speaker_split_is_disjoint_and_complete(fold):
    split = speaker_split(fold)
    sets = [set(split.train), set(split.dev), set(split.test)]
    assert set().union(*sets) == set(SPEAKER_SEX)
    assert sum(len(s) for s in sets) == len(SPEAKER_SEX)
    assert {SPEAKER_SEX[s] for s in split.test} == {"f", "m"}


def test_folds_cover_every_speaker_once():
    folds = speaker_folds(4)
    assert sorted(s for f in folds for s in f) == sorted(SPEAKER_SEX)


def test_subset_keeps_whole_utterances():
    sub = make_corpus().subset(["bmo"])
    assert sub.lengths.tolist() == [4]
    assert sub.features[:, 0].tolist() == [3, 4, 5, 6]


def test_random_frame_split_is_a_partition():
    frames = FrameSet(make_corpus(), get_task("phoneme"), context=1)
    parts = frames.random_split((0.5, 0.25, 0.25), seed=1)
    assert sum(len(p) for p in parts) == len(frames)
    all_positions = torch.cat([p.positions for p in parts])
    assert sorted(all_positions.tolist()) == sorted(frames.positions.tolist())
    x, y = parts[0].batch(torch.arange(len(parts[0])))
    assert x.shape == (len(parts[0]), 3, 2) and len(y) == len(parts[0])


def test_context_windows_do_not_cross_utterances():
    frames = FrameSet(make_corpus(), get_task("phoneme"), context=1)
    # pause frame (index 2) is excluded from the phoneme task
    assert len(frames) == 6
    x, _ = frames.batch(torch.arange(len(frames)))
    centre_values = x[:, :, 0].tolist()
    assert centre_values[0] == [0, 0, 1]  # first frame: left edge repeated
    assert centre_values[1] == [0, 1, 2]
    assert centre_values[2] == [3, 3, 4]  # first frame of second utterance, not frame 2
    assert centre_values[-1] == [5, 6, 6]
    assert frames.speakers.tolist() == ["awe", "awe", "bmo", "bmo", "bmo", "bmo"]
