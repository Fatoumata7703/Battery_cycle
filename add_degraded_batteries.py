"""
Generate artificial "degraded" batteries (lower SoH) and add them to your
existing dataset.

By default, the script reads:
  data/battery_health_dataset.csv

Then writes:
  data/dataset_augmented.csv

Usage (from the project folder):
  python add_degraded_batteries.py
  python add_degraded_batteries.py --n_bad 8 --n_cycles 120 --seed 42
"""

from __future__ import annotations

import argparse
import os
from typing import List

import numpy as np
import pandas as pd


REQUIRED_COLS = [
    "Voltage_measured",
    "Current_measured",
    "Temperature_measured",
    "SoC",
    "cycle_number",
    "battery_id",
    "SoH",
]


def _assert_required_cols(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes dans le CSV : {missing}")


def generate_bad_battery(
    battery_id: str,
    n_cycles: int,
    *,
    soh_start_min: float,
    soh_start_max: float,
    soh_floor: float,
    k_min: float,
    k_max: float,
    soh_noise_std: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Create a plausible synthetic trajectory for a degraded battery.

    - SoH : progressive decrease + noise, bounded by soh_floor
    - Voltage : faster drop + noise + local instabilities
    - Current : irregular fluctuations + occasional spikes
    - Temperature : increases with cycles
    - SoC : empties faster (stronger decrease)
    """

    # Parametres "physiques" synthetiques (calibres pour tomber autour de [40..70])
    soh0 = float(rng.uniform(soh_start_min, soh_start_max))
    k = float(rng.uniform(k_min, k_max))
    p = float(rng.uniform(0.95, 1.15))  # forme de la courbe de degradation

    # Variables de "marche aleatoire" pour rendre les courbes moins lisses
    i_walk = float(rng.normal(0, 0.05))
    soc_walk = float(rng.normal(0, 1.0))

    rows: List[List[float]] = []

    # More probable instabilities when the battery is highly degraded
    p_spike_v_base = 0.02
    p_spike_i_base = 0.03
    p_spike_t_base = 0.01

    # Bornes rapides (pour eviter des valeurs absurdes si la generation derive)
    min_soc = 0.0
    max_soc = 100.0

    for cycle in range(1, n_cycles + 1):
        # --- SoH (target) ---
        soh_raw = soh0 - k * (cycle**p) + float(rng.normal(0, soh_noise_std))
        soh = float(max(soh_floor, soh_raw))

        # Indicateur "degre de degradation" entre 0 et 1
        denom = (soh0 - soh_floor) if (soh0 - soh_floor) > 1e-9 else 1e-9
        degrade = float(np.clip((soh0 - soh) / denom, 0.0, 1.0))

        # --- Voltage ---
        # Chute plus rapide au fur et à mesure que degrade augmente
        v_slope = 0.0018 * (0.6 + 1.4 * degrade)
        v_mean = 3.65 - v_slope * cycle
        v_std = 0.03 * (0.8 + 1.3 * degrade)
        voltage = float(rng.normal(v_mean, v_std))
        if rng.random() < (p_spike_v_base + 0.05 * degrade):
            voltage += float(rng.normal(0, 0.10))

        # --- Current ---
        # On garde un courant négatif (convention dataset) + fluctuations
        base_current = -2.3
        i_std = 0.25 * (0.7 + 1.1 * degrade)
        i_walk += float(rng.normal(0, 0.03 + 0.04 * degrade))
        current = float(base_current + rng.normal(0, i_std) + i_walk)
        if rng.random() < (p_spike_i_base + 0.06 * degrade):
            current += float(rng.normal(0, 0.8))

        # --- Temperature ---
        t_slope = 0.04 * (0.6 + 1.6 * degrade)  # moyenne augmente avec cycle
        t_mean = 30.0 + t_slope * cycle
        t_std = 2.0 * (0.8 + 1.2 * degrade)
        temp = float(rng.normal(t_mean, t_std))
        if rng.random() < (p_spike_t_base + 0.03 * degrade):
            temp += float(rng.normal(0, 5.0))

        # --- SoC ---
        soc_start = float(rng.uniform(15, 85))
        soc_decrease = (0.20 + 1.20 * degrade)  # more degraded => empties faster
        soc = soc_start - soc_decrease * cycle + float(rng.normal(0, 3.0 + 3.0 * degrade)) + soc_walk
        # Mettre a jour la marche aleatoire SoC
        soc_walk += float(rng.normal(0, 0.08 + 0.08 * degrade))
        soc = float(np.clip(soc, min_soc, max_soc))

        rows.append(
            [
                voltage,
                current,
                temp,
                soc,
                cycle,
                battery_id,
                soh,
            ]
        )

    return pd.DataFrame(rows, columns=REQUIRED_COLS)


def generate_bad_batteries(
    *,
    n_bad: int,
    n_cycles: int,
    soh_start_min: float,
    soh_start_max: float,
    soh_floor: float,
    k_min: float,
    k_max: float,
    soh_noise_std: float,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dfs = []
    for i in range(n_bad):
        battery_id = f"BAD_{i:02d}"
        dfs.append(
            generate_bad_battery(
                battery_id,
                n_cycles,
                soh_start_min=soh_start_min,
                soh_start_max=soh_start_max,
                soh_floor=soh_floor,
                k_min=k_min,
                k_max=k_max,
                soh_noise_std=soh_noise_std,
                rng=rng,
            )
        )
    return pd.concat(dfs, ignore_index=True)


def main() -> None:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_input = os.path.join(script_dir, "data", "battery_health_dataset.csv")
    default_output = os.path.join(script_dir, "data", "dataset_augmented.csv")

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=default_input, help="Chemin du CSV source")
    parser.add_argument("--output", default=default_output, help="Chemin du CSV de sortie")
    parser.add_argument("--n_bad", type=int, default=8, help="Number of degraded batteries to add")
    parser.add_argument("--n_cycles", type=int, default=120, help="Number of cycles per artificial battery")
    parser.add_argument("--seed", type=int, default=42, help="Seed aleatoire")

    # SoH parameters (target range: [40..70])
    parser.add_argument("--soh_start_min", type=float, default=65.0)
    parser.add_argument("--soh_start_max", type=float, default=70.0)
    parser.add_argument("--soh_floor", type=float, default=40.0)
    parser.add_argument("--soh_noise_std", type=float, default=0.25, help="Noise on SoH")

    # Degradation speed parameters (rate k)
    parser.add_argument("--k_min", type=float, default=0.08)
    parser.add_argument("--k_max", type=float, default=0.18)

    args = parser.parse_args()

    if not os.path.isfile(args.input):
        raise FileNotFoundError(f"CSV source introuvable : {args.input}")

    df = pd.read_csv(args.input)
    _assert_required_cols(df)

    # Eviter collision battery_id
    existing_ids = set(df["battery_id"].astype(str).unique())
    bad_ids = {f"BAD_{i:02d}" for i in range(args.n_bad)}
    collision = existing_ids.intersection(bad_ids)
    if collision:
        raise ValueError(f"battery_id collision detected (already present in dataset): {sorted(collision)}")

    df_bad = generate_bad_batteries(
        n_bad=args.n_bad,
        n_cycles=args.n_cycles,
        soh_start_min=args.soh_start_min,
        soh_start_max=args.soh_start_max,
        soh_floor=args.soh_floor,
        k_min=args.k_min,
        k_max=args.k_max,
        soh_noise_std=args.soh_noise_std,
        seed=args.seed,
    )

    df_final = pd.concat([df, df_bad], ignore_index=True)
    df_final = df_final.sort_values(["battery_id", "cycle_number"]).reset_index(drop=True)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    df_final.to_csv(args.output, index=False)

    # Quick summary
    print("OK - dataset augmented")
    print(f"  Source : {args.input}")
    print(f"  Sortie : {args.output}")
    print(f"  Added    : {args.n_bad} artificial batteries x {args.n_cycles} cycles")
    print(f"  SoH min/max avant : {df['SoH'].min():.2f} / {df['SoH'].max():.2f}")
    print(f"  SoH min/max after : {df_final['SoH'].min():.2f} / {df_final['SoH'].max():.2f}")


if __name__ == "__main__":
    main()

