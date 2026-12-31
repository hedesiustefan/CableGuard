"""Run online M1 inference from committed DAS windows into m1_outputs."""

import argparse
import logging
import signal
from contextlib import ExitStack
from threading import Event

from sqlalchemy.exc import SQLAlchemyError

from cableguard.common.db import get_engine
from cableguard.etl.dataset import data_dir
from cableguard.inference.m1 import MODEL_NAME, ActiveModel, consume

log = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_NAME, help="registry name of the model to run")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    stop = Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    try:
        with ExitStack() as stack:
            engine = get_engine("app")
            stack.callback(engine.dispose)
            model = ActiveModel(engine, args.model)
            stack.callback(model.close)
            log.info("scoring committed DAS windows with %s from %s", args.model, data_dir())
            consume(engine, model, data_dir(), stop)
    except LookupError as exc:
        log.error("%s; export and activate a model first (see models/README.md)", exc)
        return 1
    except (SQLAlchemyError, OSError, ValueError) as exc:
        log.error("inference stopped: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
