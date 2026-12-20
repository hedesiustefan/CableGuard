"""Names and limits shared across CableGuard services (see docs/architecture.md)."""

from __future__ import annotations

from typing import Literal, get_args

# Broker topics (created by the `topics` job in docker-compose.yml).
TOPIC_DAS_WINDOW = "das.window"
TOPIC_AIS_POSITION = "ais.position"
TOPIC_ACTIONS = "actions"
TOPIC_INGEST_REJECTED = "ingest.rejected"

# Shape of one DAS feature window after the ETL: 250 channels minus the noisy 59-61, 100 bands.
FEATURE_CHANNELS = 247
FEATURE_BANDS = 100
WINDOW_SECONDS = 10

# The five actions the system may take (docs/architecture.md, section 1).
ActionName = Literal["log", "monitor", "vhf_hail", "coast_guard_alert", "reroute_traffic"]
ACTIONS: tuple[str, ...] = get_args(ActionName)

# AIS "not available" values (ITU-R M.1371); events store them as missing (None).
AIS_SOG_NOT_AVAILABLE = 102.3
AIS_SOG_MAX = 102.2
AIS_COG_NOT_AVAILABLE = 360.0
AIS_HEADING_NOT_AVAILABLE = 511
