"""Replay recorded DAS windows on the simulator's clock."""

from collections.abc import Iterator

from cableguard.common.events import DasWindowEvent
from cableguard.etl.dataset import ProcessedDataset
from cableguard.simulator.engine import SourceError
from cableguard.simulator.sources import RunContext, Source


class DasReplayer(Source):
    name = "das"

    def events(self, ctx: RunContext) -> Iterator[DasWindowEvent]:
        try:
            dataset = ProcessedDataset()
            windows = dataset.windows
            # The ETL checks timestamp order. Select by time so gaps stay on the original timeline.
            selected = windows[(windows.ts >= ctx.start) & (windows.ts < ctx.end)]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise SourceError(f"cannot read the processed DAS dataset: {exc}") from exc

        day = None
        for window in selected.itertuples(index=False):
            try:
                if window.day != day:
                    day = window.day
                    features = dataset.day(day)
                yield DasWindowEvent.from_array(
                    run_id=ctx.run_id,
                    event_id=ctx.event_id(self.name, window.das_sample_idx),
                    ts=window.ts,
                    emit_at=window.ts,
                    das_sample_idx=window.das_sample_idx,
                    features=features[window.row],
                )
            except (OSError, ValueError, IndexError, TypeError) as exc:
                raise SourceError(f"cannot replay DAS sample {window.das_sample_idx}: {exc}") from exc
