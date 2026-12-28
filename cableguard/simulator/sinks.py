"""Where the simulator's events go: Redpanda in normal runs, a list or a file for tests and dry runs.

All sinks have the same three methods, so the engine does not care where events end up.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from cableguard.common.events import Event

log = logging.getLogger(__name__)


class SinkError(RuntimeError):
    """Events could not be delivered. The run stops: a run with silently missing events is worthless."""


class Sink(Protocol):
    def send(self, event: Event) -> None: ...
    def flush(self) -> None: ...
    def close(self) -> None: ...


class ListSink:
    """Keeps every event in memory, in order. For tests and reproducibility checks."""

    def __init__(self) -> None:
        self.events: list[Event] = []

    def send(self, event: Event) -> None:
        self.events.append(event)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass


class JsonlSink:
    """Writes one line per event: {"topic": ..., "key": ..., "event": {...}}. For dry runs without Docker."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w", encoding="utf-8", newline="\n")

    def send(self, event: Event) -> None:
        key = event.key()
        line = {
            "topic": event.TOPIC,
            "key": key.decode() if key is not None else None,
            "event": json.loads(event.to_bytes()),
        }
        self._file.write(json.dumps(line, separators=(",", ":")) + "\n")

    def flush(self) -> None:
        self._file.flush()

    def close(self) -> None:
        self._file.close()


def _default_producer(bootstrap_servers: str) -> Any:
    # Imported here so tests and dry runs work without a broker library being configured.
    from kafka import KafkaProducer

    # kafka-python's defaults are what we need, stated explicitly so they cannot change silently:
    # acks="all": a message counts as sent only once the broker has stored it.
    # enable_idempotence: the broker drops duplicates caused by network retries and keeps the order.
    return KafkaProducer(
        bootstrap_servers=bootstrap_servers,
        acks="all",
        enable_idempotence=True,
        client_id="cableguard-simulator",
    )


class KafkaSink:
    """Sends events to Redpanda: topic from the event type, key from event.key(), value = event JSON."""

    def __init__(
        self,
        bootstrap_servers: str,
        *,
        producer_factory: Callable[[str], Any] = _default_producer,
        flush_timeout_s: float = 60.0,
    ) -> None:
        # `producer_factory` can be replaced in tests by a fake producer, so no broker is needed.
        try:
            self._producer = producer_factory(bootstrap_servers)
        except Exception as e:  # the client raises different error types for "no broker reachable"
            raise SinkError(
                f"cannot connect to Redpanda at {bootstrap_servers}: {e}. "
                "Is it running? Start it with: docker compose up -d --wait redpanda"
            ) from e
        self._flush_timeout_s = flush_timeout_s
        self._errors: list[str] = []

    def send(self, event: Event) -> None:
        # Fail fast: if an earlier message already failed, stop instead of sending more after a gap.
        self._raise_if_failed()
        future = self._producer.send(event.TOPIC, value=event.to_bytes(), key=event.key())
        # Sending is asynchronous; a delivery failure is reported later through this callback.
        future.add_errback(lambda exc, eid=event.event_id: self._errors.append(f"event {eid}: {exc}"))

    def flush(self) -> None:
        """Wait until every message sent so far is stored by the broker, then report any failure."""
        try:
            self._producer.flush(timeout=self._flush_timeout_s)
        except Exception as e:
            raise SinkError(f"could not deliver all events within {self._flush_timeout_s} s: {e}") from e
        self._raise_if_failed()

    def close(self) -> None:
        self._producer.close()

    def _raise_if_failed(self) -> None:
        if self._errors:
            raise SinkError(f"{len(self._errors)} event(s) were not delivered, first: {self._errors[0]}")
