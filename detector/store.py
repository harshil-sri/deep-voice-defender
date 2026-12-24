"""Flat int16 audio store: one <name>.i16 file plus a <name>.csv index.

Memory-mapped random access, no per-file decode, and small enough to pass
between Kaggle sessions. label: 1 = bonafide (real), 0 = spoof.
"""

import csv
import os

import numpy as np

FIELDS = ["utt", "offset", "length", "label", "corpus", "attack", "speaker", "condition"]


class Writer:
    def __init__(self, root, name):
        os.makedirs(root, exist_ok=True)
        self.audio = open(os.path.join(root, name + ".i16"), "wb")
        self.index = open(os.path.join(root, name + ".csv"), "w", newline="")
        self.csv = csv.DictWriter(self.index, FIELDS)
        self.csv.writeheader()
        self.offset = 0

    def add(self, pcm, **meta):
        """pcm: int16 array."""
        self.audio.write(pcm.tobytes())
        self.csv.writerow({"offset": self.offset, "length": len(pcm), **meta})
        self.offset += len(pcm)

    def close(self):
        self.audio.close()
        self.index.close()


def to_i16(x):
    return (np.clip(x, -1, 1) * 32767).astype(np.int16)


class Store:
    def __init__(self, root, name):
        self.name = name
        self.path = os.path.join(root, name + ".i16")
        with open(os.path.join(root, name + ".csv")) as f:
            self.rows = list(csv.DictReader(f))
        for r in self.rows:
            r["offset"], r["length"], r["label"] = int(r["offset"]), int(r["length"]), int(r["label"])
        self.labels = np.array([r["label"] for r in self.rows])
        self._mm = None

    def __len__(self):
        return len(self.rows)

    def wave(self, i):
        if self._mm is None:  # opened lazily so each data worker has its own handle
            self._mm = np.memmap(self.path, dtype=np.int16, mode="r")
        r = self.rows[i]
        return self._mm[r["offset"]:r["offset"] + r["length"]].astype(np.float32) / 32768.0
