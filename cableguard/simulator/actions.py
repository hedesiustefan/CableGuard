"""The simulator's side of the feedback loop: receiving actions from the `actions` topic.

A background thread reads the topic and puts valid actions *for this run* into an inbox. The engine
empties the inbox on its own thread, between two events, and hands the actions to the sources.
Sources therefore never run on two threads at once, so they need no locking.

For issue #10 the sources ignore actions (Source.on_action is a no-op); the hook is here so the
feedback loop (week 6) only has to implement on_action in the sources.
"""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable, Iterable
from typing import Any

from pydantic import ValidationError

from cableguard.common.constants import TOPIC_ACTIONS
from cableguard.common.events import ActionEvent, parse_event

log = logging.getLogger(__name__)


class ActionInbox:
    """Thread-safe hand-over of actions from the listener thread to the engine."""

    def __init__(self) -> None:
        self._queue: queue.Queue[ActionEvent] = queue.Queue()

    def put(self, action: ActionEvent) -> None:
        self._queue.put(action)

    def drain(self) -> list[ActionEvent]:
        """Everything received so far, oldest first. Never blocks."""
        items = []
        while True:
            try:
                items.append(self._queue.get_nowait())
            except queue.Empty:
                return items


class ActionFilter:
    """Decides what to do with one raw message from the `actions` topic.

    Kept separate from the Kafka thread so it can be tested without a broker.
    """

    def __init__(self, run_id: str, inbox: ActionInbox) -> None:
        self.run_id = run_id
        self.inbox = inbox
        self.accepted = 0
        self.other_runs = 0  # actions of another run on the same topic: ignored, not an error
        self.invalid = 0  # messages that are not valid ActionEvents: logged and skipped

    def handle(self, raw: bytes) -> None:
        try:
            action = parse_event(TOPIC_ACTIONS, raw)
        except (ValidationError, ValueError) as e:
            self.invalid += 1
            log.warning("ignored an invalid message on %s: %s", TOPIC_ACTIONS, e)
            return
        if action.run_id != self.run_id:
            self.other_runs += 1
            return
        self.accepted += 1
        self.inbox.put(action)


def _default_consumer(bootstrap_servers: str) -> Any:
    from kafka import KafkaConsumer

    # No consumer group (group_id=None): every simulator run reads the topic on its own and commits
    # nothing. "latest": only actions published after the run started matter; older ones belong to
    # earlier runs anyway.
    return KafkaConsumer(
        TOPIC_ACTIONS,
        bootstrap_servers=bootstrap_servers,
        group_id=None,
        auto_offset_reset="latest",
        client_id="cableguard-simulator-actions",
    )


class ActionListener:
    """Background thread: actions topic -> ActionFilter -> inbox. Start before the run, stop after it."""

    def __init__(
        self,
        bootstrap_servers: str,
        action_filter: ActionFilter,
        *,
        consumer_factory: Callable[[str], Any] = _default_consumer,
    ) -> None:
        self.filter = action_filter
        self._consumer = consumer_factory(bootstrap_servers)
        self._stop = threading.Event()
        # daemon=True: if the main program crashes, this thread does not keep the process alive.
        self._thread = threading.Thread(target=self._loop, name="action-listener", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        self._consumer.close()

    def _loop(self) -> None:
        while not self._stop.is_set():
            # poll() waits at most 200 ms, so stop() takes effect quickly.
            batches: dict[Any, Iterable[Any]] = self._consumer.poll(timeout_ms=200)
            for records in batches.values():
                for record in records:
                    self.filter.handle(record.value)
