import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate_churn_data(n_samples=1000, seed=42, drift=False):
    rng = np.random.RandomState(seed)
    months = rng.randint(1, 72, n_samples, dtype=np.int32)
    bills = rng.normal(65, 20, n_samples).clip(20, 130)
    calls = rng.poisson(1.5, n_samples)
    choices = ["Mensuel", "Un_an", "Deux_ans"]
    contracts = rng.choice(choices, n_samples, p=[.55, .25, .20])
    if drift:
        bills = (bills * 1.35).clip(20, 180)
        contracts = rng.choice(choices, n_samples, p=[.80, .15, .05])

    logit = (-1.5 - .03 * months + .025 * bills + .45 * calls
             + np.where(contracts == "Mensuel", 1.2,
                        np.where(contracts == "Un_an", .2, -.8)))
    churn = rng.rand(n_samples) < 1 / (1 + np.exp(-logit))
    return pd.DataFrame({
        "anciennete_mois": months,
        "facture_mensuelle": bills.round(2),
        "appels_sav": calls,
        "type_contrat": contracts,
        "churn": churn.astype(int),
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("version", choices=["v1", "v2", "drifted"], nargs="?", default="v1")
    version = parser.parse_args().version
    raw = Path("data/raw")
    raw.mkdir(parents=True, exist_ok=True)
    path = raw / "churn.csv"
    if version == "drifted":
        frame = generate_churn_data(600, 123, True)
        path = raw / "churn_production_drifted.csv"
    else:
        frame = generate_churn_data()
        if version == "v2":
            frame = pd.concat([frame, generate_churn_data(500, 99)], ignore_index=True)
    frame.to_csv(path, index=False, lineterminator="\n")
    print(version, path, len(frame), "clients")


if __name__ == "__main__":
    main()
