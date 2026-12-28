"""Run the DAS and AIS ingestion service with the restricted database account."""

import argparse
import logging
import signal
from contextlib import ExitStack
from threading import Event

from kafka.errors import KafkaError
from sqlalchemy.exc import SQLAlchemyError

from cableguard.common.db import get_engine
from cableguard.etl.dataset import data_dir
from cableguard.ingestion.consumer import consume, create_consumer
from cableguard.simulator.config import BrokerConfig
from cableguard.simulator.sinks import KafkaSink, SinkError

log = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--broker", default=BrokerConfig().bootstrap_servers, help="Redpanda bootstrap address")
    parser.add_argument("--debug", action="store_true", help="show simulated progress by run")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.debug:
        logging.getLogger("cableguard.ingestion").setLevel(logging.DEBUG)
    stop = Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    try:
        with ExitStack() as stack:
            engine = get_engine("app")
            stack.callback(engine.dispose)
            consumer = create_consumer(args.broker)
            stack.callback(consumer.close, autocommit=False)
            rejected = KafkaSink(args.broker)
            stack.callback(rejected.close)
            log.info("ingesting from %s into %s", args.broker, data_dir() / "ingestion")
            consume(consumer, engine, data_dir(), rejected, stop)
    except (KafkaError, SinkError, SQLAlchemyError, OSError) as exc:
        log.error("ingestion stopped: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
