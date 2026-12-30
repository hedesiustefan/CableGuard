"""Run online M1 inference: das.window -> active model -> m1_outputs."""

import argparse
import logging
import signal
from contextlib import ExitStack
from threading import Event

from kafka.errors import KafkaError
from sqlalchemy.exc import SQLAlchemyError

from cableguard.common.db import get_engine
from cableguard.inference.m1 import MODEL_NAME, ActiveModel, consume, create_consumer
from cableguard.simulator.config import BrokerConfig

log = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--broker", default=BrokerConfig().bootstrap_servers, help="Redpanda bootstrap address")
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
            consumer = create_consumer(args.broker)
            stack.callback(consumer.close, autocommit=False)
            log.info("scoring %s from %s", args.model, args.broker)
            consume(consumer, engine, model, stop)
    except LookupError as exc:
        log.error("%s; export and activate a model first (see models/README.md)", exc)
        return 1
    except (KafkaError, SQLAlchemyError, OSError, ValueError) as exc:
        log.error("inference stopped: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
