"""Structured logging: one JSON object per line, ready for Loki / EFK."""

import json
import logging
import sys
from datetime import UTC, datetime


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "msg": record.getMessage(),
            **getattr(record, "fields", {}),
        }
        return json.dumps(entry)


logger = logging.getLogger("ollama_api")
_handler = logging.StreamHandler(sys.stdout)
_handler.setFormatter(JsonFormatter())
logger.addHandler(_handler)
logger.setLevel(logging.INFO)
logger.propagate = False


def log_event(msg: str, level: int = logging.INFO, **fields) -> None:
    """Log an event with arbitrary key/value fields, e.g. log_event("request", status=200)."""
    logger.log(level, msg, extra={"fields": fields})
