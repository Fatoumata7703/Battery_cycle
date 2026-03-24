from __future__ import annotations

import pandas as pd


def normalize_raw_keys(d: pd.DataFrame) -> pd.DataFrame:
    """Normalise battery_id/cycle_number pour merge et groupby."""
    out = d.copy()
    out["battery_id"] = out["battery_id"].astype(str).str.strip()
    out["cycle_number"] = pd.to_numeric(out["cycle_number"], errors="coerce")
    if out["cycle_number"].isna().any():
        raise ValueError("cycle_number invalide (NaN) - verifie le CSV.")
    out["cycle_number"] = out["cycle_number"].astype(int)
    return out

