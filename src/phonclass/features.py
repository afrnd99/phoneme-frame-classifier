"""Log-mel feature extraction.

Frames are not centre-padded: frame ``t`` covers samples ``[t * HOP, t * HOP + WIN)``.
``frame_centers`` gives the matching time stamps, so feature extraction and label
alignment always agree on where a frame is.
"""

import numpy as np
import torch
import torchaudio

SAMPLE_RATE = 16_000
WIN_LENGTH = 400  # 25 ms
HOP_LENGTH = 160  # 10 ms
N_MELS = 40
_LOG_FLOOR = 1e-6

_mel = torchaudio.transforms.MelSpectrogram(
    sample_rate=SAMPLE_RATE,
    n_fft=WIN_LENGTH,
    win_length=WIN_LENGTH,
    hop_length=HOP_LENGTH,
    n_mels=N_MELS,
    center=False,
)


def load_audio(path) -> torch.Tensor:
    """Load an audio file as a mono waveform at ``SAMPLE_RATE``."""
    wave, sr = torchaudio.load(str(path))
    wave = wave.mean(dim=0)
    if sr != SAMPLE_RATE:
        wave = torchaudio.functional.resample(wave, sr, SAMPLE_RATE)
    return wave


def log_mel(wave: torch.Tensor) -> np.ndarray:
    """Log-mel spectrogram of a mono waveform, shape ``(n_frames, N_MELS)``."""
    if wave.numel() < WIN_LENGTH:
        wave = torch.nn.functional.pad(wave, (0, WIN_LENGTH - wave.numel()))
    with torch.no_grad():
        mel = _mel(wave)
    return torch.log(mel + _LOG_FLOOR).T.numpy().astype(np.float32)


def frame_centers(n_frames: int) -> np.ndarray:
    """Centre time (seconds) of each frame produced by ``log_mel``."""
    return (np.arange(n_frames) * HOP_LENGTH + WIN_LENGTH / 2) / SAMPLE_RATE
