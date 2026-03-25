from __future__ import annotations

import difflib
import io
import os
import unicodedata
from typing import Any

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_file

from soh_pipeline import (
    add_derived_features,
    add_state_label,
    aggregate_cycle_level,
    apply_soh_benchmark,
    extract_soh_for_benchmark_then_drop,
    infer_intra,
    load_artifacts,
    normalize_keys,
    predict_inter,
    predict_intra,
    resume_par_batterie,
)


app = Flask(__name__)


def _norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.strip().lower().replace(" ", "_")
    return s


# Alias FR/EN -> colonnes canoniques du pipeline
ALIAS_MAP = {
    "battery_id": "battery_id",
    "id_batterie": "battery_id",
    "batterie_id": "battery_id",
    "idbattery": "battery_id",
    "cycle_number": "cycle_number",
    "numero_cycle": "cycle_number",
    "num_cycle": "cycle_number",
    "cycle": "cycle_number",
    "soc": "SoC",
    "etat_charge": "SoC",
    "state_of_charge": "SoC",
    "voltage_measured": "Voltage_measured",
    "tension": "Voltage_measured",
    "voltage": "Voltage_measured",
    "current_measured": "Current_measured",
    "courant": "Current_measured",
    "current": "Current_measured",
    "temperature_measured": "Temperature_measured",
    "temperature": "Temperature_measured",
    "temp": "Temperature_measured",
    "soh": "SoH",
    "etat_sante": "SoH",
    "state_of_health": "SoH",
}


def harmonize_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    out = df.copy()
    remap: dict[str, str] = {}
    used_targets: set[str] = set()
    notes: list[str] = []
    alias_keys = set(ALIAS_MAP.keys())

    def _heuristic_target(k: str) -> str | None:
        if ("voltage" in k) or ("tension" in k):
            return "Voltage_measured"
        if ("current" in k) or ("courant" in k):
            return "Current_measured"
        if ("temperature" in k) or ("temp" in k):
            return "Temperature_measured"
        if ("soc" in k) or ("charge" in k):
            return "SoC"
        if ("cycle" in k) and (("number" in k) or ("numero" in k) or ("num" in k)):
            return "cycle_number"
        if ("batter" in k) and ("id" in k):
            return "battery_id"
        if "soh" in k:
            return "SoH"
        return None

    for c in out.columns:
        key = _norm_text(c)
        target = ALIAS_MAP.get(key)
        if target is None:
            h = _heuristic_target(key)
            if h is not None:
                target = h
                notes.append(f"Colonne '{c}' interpretee comme '{h}' (heuristique).")
        if target is None:
            close = difflib.get_close_matches(key, alias_keys, n=1, cutoff=0.82)
            if close:
                target = ALIAS_MAP[close[0]]
                notes.append(
                    f"Colonne '{c}' corrigee vers '{target}' (faute proche)."
                )
        if target and target not in used_targets:
            remap[c] = target
            used_targets.add(target)
    return out.rename(columns=remap), notes


def prepare_input(
    df_raw: pd.DataFrame,
    feature_cols: list[str],
    use_intra: bool,
    ma_window: int,
) -> tuple[pd.DataFrame, list[str]]:
    d, notes = harmonize_columns(df_raw)

    if "battery_id" not in d.columns:
        raise ValueError(
            "Colonne obligatoire manquante: 'battery_id'. "
            "Ajoutez un identifiant batterie (ex: B001, B0047) pour permettre "
            "le classement et l'etat actuel par batterie."
        )

    d = normalize_keys(d)

    # Colonnes de base obligatoires
    base_required = {
        "battery_id",
        "cycle_number",
        "Voltage_measured",
        "Current_measured",
        "Temperature_measured",
        "SoC",
    }
    base_missing = [c for c in base_required if c not in d.columns]
    if base_missing:
        raise ValueError(
            "Colonnes manquantes apres harmonisation: "
            f"{base_missing}. Colonnes recues: {list(df_raw.columns)}. "
            "Colonnes attendues: Voltage_measured, Current_measured, "
            "Temperature_measured, SoC, cycle_number, battery_id."
        )

    if use_intra:
        miss = [c for c in feature_cols if c not in d.columns]
        if miss:
            raise ValueError(
                f"Mode INTRA: features manquantes {miss}. "
                "Fichier attendu avec mesures de cycle (multi-lignes/cycle)."
            )
        return d, notes

    # Mode INTER: calculer les features derivees si necessaire
    d2 = aggregate_cycle_level(d)
    d2 = add_derived_features(d2, ma_window=ma_window)
    miss = [c for c in feature_cols if c not in d2.columns]
    if miss:
        raise ValueError(
            f"Mode INTER: impossible de construire les features {miss} "
            "a partir des colonnes fournies."
        )
    notes.append("Mode INTER: features derivees calculees automatiquement.")
    return d, notes


def predict_dataframe(
    df_in: pd.DataFrame,
    artifacts_dir: str,
    seuil_bon: float,
) -> dict[str, Any]:
    if not os.path.isabs(artifacts_dir):
        artifacts_dir = os.path.join(os.path.dirname(__file__), artifacts_dir)

    def _level_from_pct(v: float) -> str:
        if v >= 80.0:
            return "Good"
        if v >= 60.0:
            return "Moderate"
        return "Critical"

    model, scaler_X, scaler_y, config = load_artifacts(artifacts_dir)
    feature_cols = list(config["feature_cols"])
    window_size = int(config["WINDOW_SIZE"])
    ma_window = int(config.get("MA_WINDOW", 5))
    use_intra = infer_intra(config)
    bin_window = int(config.get("BIN_WINDOW", window_size))

    d, notes = prepare_input(df_in, feature_cols, use_intra, ma_window)
    d_no_soh, soh_map = extract_soh_for_benchmark_then_drop(d)

    if use_intra:
        out = predict_intra(
            d_no_soh, model, scaler_X, scaler_y, feature_cols, bin_window
        )
        key_col = "cycle_number"
    else:
        out = predict_inter(
            d_no_soh, model, scaler_X, scaler_y, feature_cols, window_size, ma_window
        )
        key_col = "target_cycle"

    out = apply_soh_benchmark(out, soh_map, use_intra)
    detail = (
        out.dropna(subset=["SoH_pred"])
        .sort_values(["battery_id", key_col])
        .copy()
    )
    detail["SoH_pred_pct"] = detail["SoH_pred"].astype(float).round(2)
    detail["level"] = detail["SoH_pred_pct"].map(_level_from_pct)
    detail_rows = [
        {
            "battery_id": str(r["battery_id"]),
            "cycle": int(r[key_col]),
            "soh_pct": float(r["SoH_pred_pct"]),
            "level": str(r["level"]),
        }
        for _, r in detail.iterrows()
    ]

    par_bat = resume_par_batterie(out, use_intra)
    if par_bat.empty:
        raise ValueError(
            "Donnees insuffisantes pour predire. "
            "En mode INTRA, il faut au moins 3 lignes par cycle (BIN_WINDOW=3)."
        )
    par_bat = add_state_label(par_bat, threshold_pct=seuil_bon)

    # Etat actuel = dernier cycle disponible pour chaque batterie
    last_rows = (
        out.dropna(subset=["SoH_pred"])
        .sort_values(["battery_id", key_col])
        .groupby("battery_id", as_index=False)
        .tail(1)
        .rename(columns={"SoH_pred": "SoH_dernier_cycle", key_col: "dernier_cycle"})
    )
    if not last_rows.empty:
        last_rows["etat_actuel"] = np.where(
            last_rows["SoH_dernier_cycle"] >= float(seuil_bon), "bon", "mauvais"
        )
        par_bat = par_bat.merge(
            last_rows[["battery_id", "dernier_cycle", "SoH_dernier_cycle", "etat_actuel"]],
            on="battery_id",
            how="left",
        )

    par_bat["SoH_pred_pct"] = par_bat["SoH_pred_pct"].round(2)
    if "SoH_dernier_cycle" in par_bat.columns:
        par_bat["SoH_dernier_cycle"] = par_bat["SoH_dernier_cycle"].round(2)

    avg_soh = float(par_bat["SoH_pred_pct"].mean()) if len(par_bat) else np.nan
    nb_bon = int((par_bat["etat"] == "bon").sum()) if len(par_bat) else 0
    nb_bad = int((par_bat["etat"] == "mauvais").sum()) if len(par_bat) else 0
    nb_good_detail = int((detail["level"] == "Good").sum()) if not detail.empty else 0
    nb_critical_detail = (
        int((detail["level"] == "Critical").sum()) if not detail.empty else 0
    )
    n_detail = int(len(detail_rows))

    return {
        "mode": "INTRA-CYCLE" if use_intra else "INTER-CYCLES",
        "feature_cols": feature_cols,
        "seuil_bon": float(seuil_bon),
        "window_size": int(window_size),
        "bin_window": int(bin_window),
        "avg_soh": round(avg_soh, 2) if not np.isnan(avg_soh) else None,
        "nb_batteries": int(len(par_bat)),
        "nb_bon": nb_bon,
        "nb_mauvais": nb_bad,
        "rows": par_bat.to_dict(orient="records"),
        "detail_rows": detail_rows,
        "pct_good": round((100.0 * nb_good_detail / n_detail), 1) if n_detail else 0.0,
        "pct_critical": (
            round((100.0 * nb_critical_detail / n_detail), 1) if n_detail else 0.0
        ),
        "notes": notes,
    }


@app.route("/", methods=["GET"])
@app.route("/SOH", methods=["GET"])
@app.route("/SOH/", methods=["GET"])
def home():
    return render_template("index.html")


@app.route("/example-csv", methods=["GET"])
@app.route("/SOH/example-csv", methods=["GET"])
def example_csv():
    path = os.path.join(os.path.dirname(__file__), "test_battery.csv")
    if not os.path.isfile(path):
        return "Fichier exemple introuvable.", 404
    return send_file(
        path,
        mimetype="text/csv",
        as_attachment=True,
        download_name="test_battery.csv",
    )


@app.route("/api/predict", methods=["POST"])
@app.route("/SOH/api/predict", methods=["POST"])
def api_predict():
    try:
        f = request.files.get("file")
        if f is None:
            return jsonify({"ok": False, "error": "Aucun fichier envoye."}), 400

        if not str(f.filename).lower().endswith(".csv"):
            return jsonify(
                {
                    "ok": False,
                    "error": "Format invalide: seul le format .csv est accepte.",
                }
            ), 400

        seuil_bon = float(request.form.get("seuil_bon", 70))
        artifacts_dir = request.form.get("artifacts_dir", "output_model")

        content = f.read()
        if not content:
            return jsonify({"ok": False, "error": "Fichier vide."}), 400

        try:
            df = pd.read_csv(io.BytesIO(content))
        except Exception as e:
            return jsonify({"ok": False, "error": f"CSV invalide: {e}"}), 400

        result = predict_dataframe(df, artifacts_dir=artifacts_dir, seuil_bon=seuil_bon)
        return jsonify({"ok": True, "result": result})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400


if __name__ == "__main__":
    # Lance local: python app_web.py
    app.run(host="127.0.0.1", port=5000, debug=False)

