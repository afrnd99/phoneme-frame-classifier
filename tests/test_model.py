import numpy as np
import torch

from phonclass.features import N_MELS, SAMPLE_RATE
from phonclass.labels import get_task
from phonclass.model import FrameClassifier, load_checkpoint, save_checkpoint
from phonclass.predict import Predictor


def make_model(task, context=2):
    torch.manual_seed(0)
    model = FrameClassifier(N_MELS, context, len(task.classes), hidden=[16])
    model.set_normalization(torch.full((N_MELS,), -5.0), torch.full((N_MELS,), 2.0))
    return model.eval()


def test_checkpoint_round_trip(tmp_path):
    task = get_task("broad", include_pause=True)
    model = make_model(task)
    save_checkpoint(tmp_path / "model.pt", model, task)
    loaded, loaded_task = load_checkpoint(tmp_path / "model.pt")
    x = torch.randn(4, 5, N_MELS)
    assert torch.allclose(model(x), loaded(x))
    assert (loaded_task.name, loaded_task.include_pause, loaded_task.classes) == (task.name, True, task.classes)


def test_predictor_segments_cover_the_audio():
    task = get_task("vowel-consonant")
    predictor = Predictor(make_model(task), task)
    wave = torch.randn(SAMPLE_RATE // 2)
    times, probs = predictor.frame_probabilities(wave, smooth=3)
    assert probs.shape == (len(times), 2)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    segments = predictor.predict(wave)
    assert segments[0].start == 0.0
    assert all(a.end == b.start for a, b in zip(segments, segments[1:]))
    assert all(s.label in task.classes for s in segments)
