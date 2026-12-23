"""Seeded random numbers: one independent stream per simulator component.

Why not one shared generator? If the DAS replayer and the AIS generator drew from the same stream,
adding one random draw in one of them would shift every number the other one gets, and the whole
run would change. With one stream per component, each component's randomness depends only on the
run seed and the component's own name.

Why derive streams from the name instead of numpy's `SeedSequence.spawn()`? `spawn()` hands out
streams in creation order, so creating components in a different order would swap their streams.
Deriving from the name makes the result independent of order.
"""

from __future__ import annotations

import hashlib

import numpy as np


def _name_key(name: str) -> int:
    # A stable number for the name. Python's built-in hash() is different in every process
    # (hash randomisation), so it cannot be used for reproducible seeds.
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big")


class RngStreams:
    """Hands out one numpy Generator per component name, all derived from the run seed."""

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self._streams: dict[str, np.random.Generator] = {}

    def get(self, name: str) -> np.random.Generator:
        """The generator for one component, e.g. rng.get("ais") or rng.get("ais.gaps").

        Asking twice for the same name returns the same generator object, so a component keeps
        drawing from one continuous stream.
        """
        if name not in self._streams:
            sequence = np.random.SeedSequence(entropy=self.seed, spawn_key=(_name_key(name),))
            self._streams[name] = np.random.Generator(np.random.PCG64(sequence))
        return self._streams[name]
