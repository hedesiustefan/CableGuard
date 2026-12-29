"""Compare the ordered simulator output with both production sources enabled."""

from cableguard.common.constants import TOPIC_AIS_POSITION, TOPIC_DAS_WINDOW
from cableguard.simulator.ids import sequence_fingerprint


def test_reproducible_event_hashes(smoke_data, dry_run):
    first = list(dry_run())
    second = list(dry_run())
    assert sequence_fingerprint(first) == sequence_fingerprint(second)
    for topic in (TOPIC_DAS_WINDOW, TOPIC_AIS_POSITION):
        original = [event for event in first if event.TOPIC == topic]
        replay = [event for event in second if event.TOPIC == topic]
        assert original and len(original) == len(replay)
        if topic == TOPIC_DAS_WINDOW:
            assert len(original) == 60
        assert sequence_fingerprint(original) == sequence_fingerprint(replay)

    def positions(events):
        return [(event.ts, event.lat, event.lon) for event in events if event.TOPIC == TOPIC_AIS_POSITION]

    changed = positions(dry_run("--seed", "7"))
    assert changed and changed != positions(first)
