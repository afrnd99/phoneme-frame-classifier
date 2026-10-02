"""Extract log-mel features and frame labels for the whole PD2 emuDB into one ``.npz`` file.

    python -m phonclass.prepare --db-root path/to/PD2_emuDB --out data/pd2.npz
"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .corpus import find_bundles, frame_labels, read_segments
from .features import frame_centers, load_audio, log_mel
from .labels import INVENTORY_INDEX


def prepare(db_root, out_path) -> None:
    bundles = find_bundles(db_root)
    if not bundles:
        raise SystemExit(f"no bundles found under {db_root}")

    features, labels, lengths = [], [], []
    unknown = Counter()
    for bundle in tqdm(bundles, desc="extracting"):
        feats = log_mel(load_audio(bundle.wav_path))
        frame_lbls = frame_labels(read_segments(bundle.annot_path), frame_centers(len(feats)))
        ids = []
        for label in frame_lbls:
            if label is not None and label not in INVENTORY_INDEX:
                unknown[label] += 1
            ids.append(INVENTORY_INDEX.get(label, -1))
        features.append(feats)
        labels.append(np.array(ids, dtype=np.int16))
        lengths.append(len(feats))

    if unknown:
        print(f"warning: labels not in inventory were ignored: {dict(unknown)}")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        features=np.concatenate(features),
        labels=np.concatenate(labels),
        lengths=np.array(lengths),
        utt_ids=np.array([b.name for b in bundles]),
        speakers=np.array([b.speaker for b in bundles]),
    )
    print(f"wrote {sum(lengths):,} frames from {len(bundles)} utterances to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db-root", required=True, help="path to PD2_emuDB")
    parser.add_argument("--out", default="data/pd2.npz")
    args = parser.parse_args()
    prepare(args.db_root, args.out)


if __name__ == "__main__":
    main()
