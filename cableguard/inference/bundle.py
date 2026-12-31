"""Runtime contract for a versioned pair of held-out M1 networks."""

from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort

from cableguard.common.constants import FEATURE_BANDS, FEATURE_CHANNELS
from cableguard.etl.etl import N_CHANNELS, NOISY_CHANNELS, make_folds
from cableguard.simulator.geometry import CABLE_LENGTH_M

NAME = "m1"
SHAPE = (FEATURE_CHANNELS, FEATURE_BANDS)
OUTPUTS = {"cnn": ["vessel_prob", "distance_m", "position_m", "attention"], "autoencoder": ["error"]}
CONTRACT = {
    "input": "windows, float32 [batch, 247, 100], ETL log10 energy",
    "outputs": OUTPUTS,
    "calibration": "Sorted validation background errors, empirical cumulative probability",
}
CHANNELS = np.array([i for i in range(N_CHANNELS) if i not in NOISY_CHANNELS])


@dataclass(frozen=True)
class Predictions:
    vessel_prob: np.ndarray
    distance_m: np.ndarray
    position_m: np.ndarray
    attention: np.ndarray
    error: np.ndarray
    anomaly_score: np.ndarray


def session(path: Path, kind: str) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    model = ort.InferenceSession(path, sess_options=options, providers=["CPUExecutionProvider"])
    inputs = model.get_inputs()
    outputs = model.get_outputs()
    if (
        len(inputs) != 1
        or inputs[0].name != "windows"
        or inputs[0].shape[1:] != list(SHAPE)
        or isinstance(inputs[0].shape[0], int)
        or [output.name for output in outputs] != OUTPUTS[kind]
        or any(node.type != "tensor(float)" for node in [*inputs, *outputs])
    ):
        raise ValueError(f"Invalid {kind} input or output contract in {path}")
    return model


@dataclass(frozen=True)
class Pair:
    cnn: ort.InferenceSession
    autoencoder: ort.InferenceSession
    reference: np.ndarray

    def predict(self, windows: np.ndarray) -> Predictions:
        if windows.ndim != 3 or windows.shape[1:] != SHAPE or not len(windows) or not np.isfinite(windows).all():
            raise ValueError("Expected finite DAS windows with shape [batch, 247, 100]")
        inputs = {"windows": np.ascontiguousarray(windows, dtype=np.float32)}
        prob, distance, position, attention = self.cnn.run(None, inputs)
        (error,) = self.autoencoder.run(None, inputs)
        n = len(windows)
        if (
            any(x.shape != (n,) or not np.isfinite(x).all() for x in (prob, distance, position, error))
            or attention.shape != (n, FEATURE_CHANNELS)
            or not np.isfinite(attention).all()
            or np.any((prob < 0) | (prob > 1))
            or np.any((distance < 0) | (distance > 1000))
            or np.any((position < 0) | (position > CABLE_LENGTH_M))
            or np.any(attention < 0)
            or not np.allclose(attention.sum(axis=1), 1, atol=1e-5)
            or np.any(error < 0)
        ):
            raise ValueError("Invalid M1 prediction")
        rank = np.searchsorted(self.reference, error, side="right")
        return Predictions(prob, distance, position, attention, error, rank / len(self.reference))


def for_timestamp(models: dict[str, Pair], timestamp: datetime) -> Pair:
    if timestamp.tzinfo is None:
        raise ValueError("M1 requires a timezone-aware recording timestamp")
    day = timestamp.astimezone(UTC).date().isoformat()
    if day not in models:
        raise ValueError(f"No held-out M1 model for {day}")
    return models[day]


def load(path: Path, card: dict) -> dict[str, Pair]:
    folds = card["folds"]
    days = [fold["test_day"] for fold in folds]
    if (
        len(set(days)) != 10
        or days != sorted(days)
        or any(date.fromisoformat(day).isoformat() != day for day in days)
        or folds != make_folds(days)
        or card["contract"] != CONTRACT
        or not card["data_hash"]
        or any(card["metrics"][kind].keys() != set(days) for kind in OUTPUTS)
        or any(
            not card["training"][kind]["trained_at"]
            or card["training"][kind]["run"]["folds"] != folds
            or card["training"][kind]["run"]["source_md5"] != card["source_md5"]
            or card["training"][kind]["checkpoints"].keys() != set(days)
            for kind in OUTPUTS
        )
    ):
        raise ValueError("Invalid M1 folds or contract")
    expected = {f"{day}-{role}" for day in days for role in (*OUTPUTS, "reference")}
    if card["artifacts"].keys() != expected:
        raise ValueError("Incomplete M1 bundle")
    models = {}
    for day in days:
        reference = np.load(path / f"{day}-reference.npy", allow_pickle=False)
        calibration = card["metrics"]["autoencoder"][day]
        if (
            reference.dtype != np.float32
            or reference.ndim != 1
            or not len(reference)
            or not np.isfinite(reference).all()
            or np.any(reference < 0)
            or np.any(np.diff(reference) < 0)
            or len(reference) != calibration["calibration_windows"]
            or not np.isclose(np.percentile(reference, 99), calibration["cutoff"])
        ):
            raise ValueError(f"Invalid calibration for {day}")
        pair = Pair(
            session(path / f"{day}-cnn.onnx", "cnn"),
            session(path / f"{day}-autoencoder.onnx", "autoencoder"),
            reference,
        )
        pair.predict(np.full((2, *SHAPE), -12, dtype=np.float32))
        models[day] = pair
    return models
