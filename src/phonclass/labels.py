"""Phoneme inventory of the PD2 MAU tier (German SAMPA) and the classification tasks built on it.

Every frame in the prepared corpus stores an index into ``INVENTORY``. A task maps
these raw indices to its own classes; frames whose label is not part of a task
are mapped to ``-1`` and ignored.
"""

from dataclasses import dataclass

import numpy as np

PAUSE = "<p:>"

VOWELS = [
    "a", "a:", "e:", "E", "E:", "I", "i:", "O", "o:", "U", "u:", "Y", "y:", "2:", "9", "@", "6",
    "aI", "aU", "OY",
]
PLOSIVES = ["p", "b", "t", "d", "k", "g", "Q"]  # Q = glottal stop
FRICATIVES = ["f", "v", "s", "z", "S", "C", "x", "h"]
NASALS = ["m", "n", "N"]
APPROXIMANTS = ["l", "r", "j"]

PHONEMES = VOWELS + PLOSIVES + FRICATIVES + NASALS + APPROXIMANTS
INVENTORY = [PAUSE] + PHONEMES
INVENTORY_INDEX = {label: i for i, label in enumerate(INVENTORY)}

BROAD_CLASSES = (
    {p: "vowel" for p in VOWELS}
    | {p: "plosive" for p in PLOSIVES}
    | {p: "fricative" for p in FRICATIVES}
    | {p: "nasal" for p in NASALS}
    | {p: "approximant" for p in APPROXIMANTS}
)

_TASK_MAPPINGS = {
    "phoneme": {p: p for p in PHONEMES},
    "broad": BROAD_CLASSES,
    "vowel-consonant": {p: "vowel" if p in VOWELS else "consonant" for p in PHONEMES},
    "fricative-plosive": {p: "plosive" for p in PLOSIVES} | {p: "fricative" for p in FRICATIVES},
}
TASKS = list(_TASK_MAPPINGS)


@dataclass(frozen=True)
class Task:
    name: str
    include_pause: bool
    classes: list[str]
    raw_to_class: np.ndarray  # shape (len(INVENTORY),), class id or -1

    def map(self, raw_ids: np.ndarray) -> np.ndarray:
        """Map raw inventory ids (``-1`` = unlabelled) to class ids (``-1`` = not in task)."""
        lookup = np.append(self.raw_to_class, -1)  # index -1 hits the appended entry
        return lookup[raw_ids]


def get_task(name: str, include_pause: bool = False) -> Task:
    if name not in _TASK_MAPPINGS:
        raise ValueError(f"unknown task {name!r}, choose from {TASKS}")
    mapping = dict(_TASK_MAPPINGS[name])
    if include_pause:
        mapping[PAUSE] = "pause"
    classes = list(dict.fromkeys(mapping.values()))  # keeps first-seen order
    class_index = {c: i for i, c in enumerate(classes)}
    raw_to_class = np.array([class_index.get(mapping.get(label), -1) for label in INVENTORY])
    return Task(name, include_pause, classes, raw_to_class)
