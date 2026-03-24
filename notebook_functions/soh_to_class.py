from __future__ import annotations


def soh_to_class(soh: float) -> int:
    """Convertit un SoH (%) en classe (0 a 4)."""
    if soh < 40:
        return 0
    if soh < 60:
        return 1
    if soh < 75:
        return 2
    if soh < 90:
        return 3
    return 4

