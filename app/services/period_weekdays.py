"""Weekly period selection, anchored to the local date the window starts."""
import json


def validate_metadata(metadata):
    if metadata is None:
        return
    if not isinstance(metadata, dict):
        raise ValueError("Period metadata must be an object.")
    if "weekdays" not in metadata:
        return
    days = metadata["weekdays"]
    if not isinstance(days, list) or any(type(day) is not int or not 0 <= day <= 6 for day in days):
        raise ValueError("weekdays must be a list of day numbers: Monday=0 through Sunday=6.")


def enabled_on(period, window_start):
    selected = period.get("selected")
    if selected not in (True, 1, "1", "true", "yes"):
        return False
    metadata = period.get("metadata") or {}
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except ValueError:
            return False
    if not isinstance(metadata, dict):
        return False
    try:
        validate_metadata(metadata)
    except ValueError:
        return False
    return window_start.weekday() in metadata.get("weekdays", list(range(7)))
