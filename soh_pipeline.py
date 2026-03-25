from __future__ import annotations

"""Pipeline d'inference SoH reutilisable (hors notebook)."""

import json
import os
from typing import Any

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf


def load_artifacts(artifacts_dir: str):
    """Charge le modele, les scalers et la configuration depuis output_model/."""
    model_path_keras = os.path.join(artifacts_dir, "soh_model.keras")
    model_path_h5 = os.path.join(artifacts_dir, "soh_model.h5")
    if not (os.path.isfile(model_path_keras) or os.path.isfile(model_path_h5)):
        raise FileNotFoundError(f"Modele introuvable: {model_path_keras} ou {model_path_h5}")

    @tf.keras.utils.register_keras_serializable(package="compat")
    class CompatLSTM(tf.keras.layers.LSTM):
        """Compatibilite pour anciens .h5 contenant 'time_major'."""

        def __init__(self, *args, **kwargs):
            kwargs.pop("time_major", None)
            super().__init__(*args, **kwargs)

    custom_objects = {
        "LSTM": CompatLSTM,
        "CompatLSTM": CompatLSTM,
        "Bidirectional": tf.keras.layers.Bidirectional,
    }

    model_candidates = []
    # Priorite au .h5: plus robuste ici avec CompatLSTM.
    if os.path.isfile(model_path_h5):
        model_candidates.append(model_path_h5)
    if os.path.isfile(model_path_keras):
        model_candidates.append(model_path_keras)

    last_error = None
    model = None
    for model_path in model_candidates:
        try:
            model = tf.keras.models.load_model(
                model_path,
                compile=False,
                custom_objects=custom_objects,
            )
            break
        except Exception as e:
            last_error = e

    if model is None:
        raise ValueError(
            "Impossible de charger le modele (.keras/.h5). "
            f"Derniere erreur: {last_error}"
        )

    scaler_X = joblib.load(os.path.join(artifacts_dir, "scaler_X.joblib"))
    scaler_y = joblib.load(os.path.join(artifacts_dir, "scaler_y.joblib"))
    with open(os.path.join(artifacts_dir, "config.json"), "r", encoding="utf-8") as f:
        config = json.load(f)
    return model, scaler_X, scaler_y, config


def infer_intra(config: dict) -> bool:
    """Determine automatiquement si le modele est en mode INTRA."""
    if "USE_INTRA_CYCLE_WINDOWS" in config:
        return bool(config["USE_INTRA_CYCLE_WINDOWS"])
    fc = config.get("feature_cols") or []
    ws = int(config.get("WINDOW_SIZE", 0))
    return bool(ws == 3 and "cycle_number" in fc and len(fc) == 5)


def normalize_keys(df: pd.DataFrame) -> pd.DataFrame:
    """Nettoie les cles de jointure (battery_id, cycle_number)."""
    out = df.copy()
    if "battery_id" in out.columns:
        out["battery_id"] = out["battery_id"].astype(str).str.strip()
    if "cycle_number" in out.columns:
        out["cycle_number"] = pd.to_numeric(out["cycle_number"], errors="coerce")
        if out["cycle_number"].isna().any():
            raise ValueError("cycle_number invalide (NaN) - verifie le CSV.")
        out["cycle_number"] = out["cycle_number"].astype(int)
    return out


def aggregate_cycle_level(df: pd.DataFrame) -> pd.DataFrame:
    """Agrege les mesures au niveau cycle (moyennes par cycle)."""
    agg = {
        "Voltage_measured": "mean",
        "Current_measured": "mean",
        "Temperature_measured": "mean",
        "SoC": "mean",
    }
    if "SoH" in df.columns:
        agg["SoH"] = "mean"
    return (
        df.groupby(["battery_id", "cycle_number"], as_index=False)
        .agg(agg)
        .sort_values(["battery_id", "cycle_number"])
        .reset_index(drop=True)
    )


def add_derived_features(df: pd.DataFrame, ma_window: int) -> pd.DataFrame:
    """Construit les features derivees utiles au mode INTER."""
    df = df.sort_values(["battery_id", "cycle_number"]).reset_index(drop=True)
    df["cycle_progress"] = df.groupby("battery_id")["cycle_number"].transform(
        lambda x: (x - x.min()) / ((x.max() - x.min()) if x.max() > x.min() else 1.0)
    )
    df["dV"] = df.groupby("battery_id")["Voltage_measured"].diff().fillna(0.0)
    df["dT"] = df.groupby("battery_id")["Temperature_measured"].diff().fillna(0.0)
    df["dSoC"] = df.groupby("battery_id")["SoC"].diff().fillna(0.0)
    df["Power"] = df["Voltage_measured"] * df["Current_measured"]
    df["Voltage_ma"] = df.groupby("battery_id")["Voltage_measured"].transform(
        lambda x: x.rolling(ma_window, min_periods=1).mean()
    )
    df["Current_ma"] = df.groupby("battery_id")["Current_measured"].transform(
        lambda x: x.rolling(ma_window, min_periods=1).mean()
    )
    df["Temperature_ma"] = df.groupby("battery_id")["Temperature_measured"].transform(
        lambda x: x.rolling(ma_window, min_periods=1).mean()
    )
    df["SoC_ma"] = df.groupby("battery_id")["SoC"].transform(
        lambda x: x.rolling(ma_window, min_periods=1).mean()
    )
    return df


def _scale_X(scaler_X, feature_cols: list[str], X_mat: np.ndarray) -> np.ndarray:
    frame = pd.DataFrame(X_mat, columns=feature_cols)
    return scaler_X.transform(frame)


def predict_intra(
    df_raw: pd.DataFrame,
    model: tf.keras.Model,
    scaler_X,
    scaler_y,
    feature_cols: list[str],
    bin_window: int,
) -> pd.DataFrame:
    """Prediction SoH en mode INTRA-CYCLE (fenetres dans un cycle)."""
    need = set(feature_cols) | {"battery_id", "cycle_number", "SoC"}
    miss = [c for c in need if c not in df_raw.columns]
    if miss:
        raise ValueError(f"Colonnes manquantes (mode intra): {miss}")

    rows: list[dict[str, Any]] = []
    df_ord = df_raw.sort_values(["battery_id", "cycle_number"])
    for (bid, cyc), g in df_ord.groupby(["battery_id", "cycle_number"]):
        g = g.sort_values("SoC", ascending=False).reset_index(drop=True)
        if len(g) < bin_window:
            rows.append(
                {
                    "battery_id": bid,
                    "cycle_number": int(cyc),
                    "SoH_pred": np.nan,
                    "SoH_true": np.nan,
                    "n_windows": 0,
                    "note": f"pas assez de lignes ({len(g)} < {bin_window})",
                }
            )
            continue

        X_mat = g[feature_cols].astype(float).values
        X_scaled = _scale_X(scaler_X, feature_cols, X_mat)
        X_windows = np.asarray(
            [X_scaled[i : i + bin_window] for i in range(len(g) - bin_window + 1)],
            dtype=np.float32,
        )
        y_s = model.predict(X_windows, verbose=0)
        y_real = scaler_y.inverse_transform(
            y_s.reshape(-1, 1) if y_s.ndim == 1 else y_s
        ).flatten()
        y_real = np.clip(y_real, 0.0, 100.0)
        rows.append(
            {
                "battery_id": bid,
                "cycle_number": int(cyc),
                "SoH_pred": float(np.median(y_real)),
                "SoH_true": np.nan,
                "SoH_pred_mean": float(np.mean(y_real)),
                "n_windows": int(len(y_real)),
                "note": "",
            }
        )
    return pd.DataFrame(rows)


def create_sequences_inter(group: pd.DataFrame, feature_cols: list[str], window_size: int):
    """Cree les sequences temporelles en mode INTER-CYCLES."""
    feats = group[feature_cols].values
    cycles = group["cycle_number"].values
    X_list, meta = [], []
    for i in range(len(group) - window_size):
        X_list.append(feats[i : i + window_size])
        meta.append(int(cycles[i + window_size]))
    return np.asarray(X_list), meta


def predict_inter(
    df_raw: pd.DataFrame,
    model: tf.keras.Model,
    scaler_X,
    scaler_y,
    feature_cols: list[str],
    window_size: int,
    ma_window: int,
) -> pd.DataFrame:
    """Prediction SoH en mode INTER-CYCLES (sequence de cycles)."""
    base = [
        "Voltage_measured",
        "Current_measured",
        "Temperature_measured",
        "SoC",
        "cycle_number",
        "battery_id",
    ]
    miss = [c for c in base if c not in df_raw.columns]
    if miss:
        raise ValueError(f"Colonnes manquantes (mode inter, avant derivees): {miss}")

    df = aggregate_cycle_level(df_raw)
    df = add_derived_features(df, ma_window=ma_window)
    fc_miss = [c for c in feature_cols if c not in df.columns]
    if fc_miss:
        raise ValueError(
            f"Apres features derivees, colonnes attendues par le modele manquantes: {fc_miss}"
        )

    rows: list[dict[str, Any]] = []
    for bid, group in df.groupby("battery_id"):
        group = group.sort_values("cycle_number").reset_index(drop=True)
        if len(group) < window_size + 1:
            rows.append(
                {
                    "battery_id": bid,
                    "target_cycle": None,
                    "SoH_pred": np.nan,
                    "SoH_true": np.nan,
                    "note": "pas assez de cycles",
                }
            )
            continue

        soh_by_cycle = (
            group.set_index("cycle_number")["SoH"].to_dict() if "SoH" in group.columns else {}
        )
        X = group[feature_cols].astype(float)
        X_scaled = _scale_X(scaler_X, feature_cols, X.values)
        g2 = group.copy()
        g2[feature_cols] = X_scaled
        X_windows, meta_cycles = create_sequences_inter(g2, feature_cols, window_size)
        if len(X_windows) == 0:
            continue

        y_s = model.predict(X_windows, verbose=0)
        y_real = scaler_y.inverse_transform(
            y_s.reshape(-1, 1) if y_s.ndim == 1 else y_s
        ).flatten()
        y_real = np.clip(y_real, 0.0, 100.0)
        for cy, pred in zip(meta_cycles, y_real):
            yt = soh_by_cycle.get(cy, np.nan)
            rows.append(
                {
                    "battery_id": bid,
                    "target_cycle": int(cy),
                    "SoH_pred": float(pred),
                    "SoH_true": float(yt) if not pd.isna(yt) else np.nan,
                    "note": "",
                }
            )
    return pd.DataFrame(rows)


def extract_soh_for_benchmark_then_drop(df: pd.DataFrame):
    """Extrait SoH (si present) pour benchmark puis le retire de l'entree modele."""
    d = df.copy()
    if "SoH" not in d.columns:
        return d, {}
    key_df = d[["battery_id", "cycle_number", "SoH"]].copy()
    key_df = key_df.dropna(subset=["cycle_number"])
    key_df["battery_id"] = key_df["battery_id"].astype(str).str.strip()
    key_df["cycle_number"] = pd.to_numeric(key_df["cycle_number"], errors="coerce")
    key_df = key_df.dropna(subset=["cycle_number"])
    key_df["cycle_number"] = key_df["cycle_number"].astype(int)
    soh_map = {
        (str(r.battery_id), int(r.cycle_number)): float(r.SoH)
        for r in key_df.itertuples(index=False)
    }
    d = d.drop(columns=["SoH"])
    return d, soh_map


def apply_soh_benchmark(out: pd.DataFrame, soh_map: dict, use_intra: bool) -> pd.DataFrame:
    """Ajoute SoH_true et erreur absolue pour comparaison prediction vs reference."""
    if out.empty or not soh_map:
        return out
    key_col = "cycle_number" if use_intra else "target_cycle"
    if key_col not in out.columns:
        return out
    d = out.copy()
    d["SoH_true"] = d.apply(
        lambda r: soh_map.get((str(r["battery_id"]), int(r[key_col])))
        if pd.notna(r.get(key_col))
        else np.nan,
        axis=1,
    )
    d["abs_err"] = np.where(
        d["SoH_true"].notna() & d["SoH_pred"].notna(),
        np.abs(d["SoH_pred"] - d["SoH_true"]),
        np.nan,
    )
    return d


def resume_par_batterie(out: pd.DataFrame, use_intra: bool) -> pd.DataFrame:
    """Resume les predictions au niveau batterie."""
    if out.empty:
        return pd.DataFrame(columns=["battery_id", "nb_cycles", "SoH_pred_pct"])
    key_col = "cycle_number" if use_intra else "target_cycle"
    d = out.dropna(subset=["SoH_pred"]).copy()
    if d.empty:
        return pd.DataFrame(columns=["battery_id", "nb_cycles", "SoH_pred_pct"])
    res = (
        d.groupby("battery_id", as_index=False)
        .agg(
            nb_cycles=(key_col, "nunique"),
            SoH_pred_pct=("SoH_pred", "mean"),
        )
        .sort_values("battery_id")
        .reset_index(drop=True)
    )
    return res


def add_state_label(df: pd.DataFrame, threshold_pct: float) -> pd.DataFrame:
    """Ajoute l'etat metier (bon/mauvais) selon un seuil SoH."""
    out = df.copy()
    out["etat"] = np.where(out["SoH_pred_pct"] >= float(threshold_pct), "bon", "mauvais")
    return out

