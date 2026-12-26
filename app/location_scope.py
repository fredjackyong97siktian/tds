"""Request-only UI location scope; not an authorization or worker boundary."""


def selected_location(db):
    info = getattr(db, "info", None)
    value = info.get("view_location_id") if isinstance(info, dict) else None
    return value if type(value) is int and value > 0 else None


def clause(db, column="location_id", *, prefix="and"):
    location = selected_location(db)
    # Column names are internal constants. Only validated positive integers
    # are interpolated so existing query parameters remain unchanged.
    return f" {prefix} {column} = {location} " if location is not None else ""
