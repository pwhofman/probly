"""Parsing of metric names with a working point, such as ``"fpr@0.95"`` or ``"risk@80%"``."""

from __future__ import annotations

import math


def parse_metric_spec(spec: str, default: float | None = None) -> tuple[str, float]:
    """Split a metric specification into its base name and the value of its working point.

    The value follows the name after an ``@``, as a number or as a percentage. Case and surrounding spaces are
    ignored. Which names exist and which values they allow is up to the caller.

    Args:
        spec: The specification, such as ``"fpr@0.8"``, ``"fnr@95%"`` or ``"fpr"``.
        default: The value of a specification without ``@``. If ``None``, the value is required.

    Returns:
        The base name in lower case and the value.

    Raises:
        ValueError: If the specification has no value and there is no default, has more than one ``@``, or its
            value is not a number.

    Example:
        >>> parse_metric_spec("fpr@0.8")
        ('fpr', 0.8)
        >>> parse_metric_spec("Risk@80%")
        ('risk', 0.8)
        >>> parse_metric_spec("fpr", default=0.95)
        ('fpr', 0.95)
    """
    spec = spec.lower().strip()
    if "@" not in spec:
        if default is None:
            msg = f"Metric specification {spec!r} needs a value, for example '{spec}@0.8'."
            raise ValueError(msg)
        return spec, default
    base, value = spec.split("@")
    value = value.strip()
    number = float(value[:-1]) / 100 if value.endswith("%") else float(value)
    if math.isnan(number):
        msg = f"The value of metric specification {spec!r} must not be NaN."
        raise ValueError(msg)
    return base.strip(), number
