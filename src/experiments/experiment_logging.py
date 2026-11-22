import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Tipo não serializável em log JSON: {type(value).__name__}")


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=_json_default),
        encoding="utf-8",
    )


class JsonlEventLogger:
    def __init__(self, path: Path, context: Mapping[str, Any]):
        self.path = path
        self.context = dict(context)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event: str, **details: Any) -> None:
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            **self.context,
            "event": event,
            **details,
        }
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, default=_json_default) + "\n")

    def log_record(self, record: Mapping[str, Any]) -> None:
        details = dict(record)
        event = str(details.pop("event"))
        self.log(event, **details)
