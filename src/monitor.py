import os

import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report


def main():
    reference = pd.read_csv("data/raw/churn.csv").drop(columns="churn")
    current = pd.read_csv("data/raw/churn_production_drifted.csv").drop(columns="churn")
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=current)
    report.save_html("drift_report.html")
    print("Rapport HTML généré : drift_report.html")
    metrics = report.as_dict()["metrics"]
    result = metrics[0]["result"]
    drift = result["dataset_drift"]
    print(f"Dérive globale détectée : {drift} "
          f"({result['number_of_drifted_columns']}/{result['number_of_columns']})")
    for name, item in metrics[1]["result"]["drift_by_columns"].items():
        print(name, item["stattest_name"], item["drift_score"],
              item["stattest_threshold"], item["drift_detected"])
    print("Facture moyenne et part mensuelle")
    for frame in (reference, current):
        print(len(frame), frame.facture_mensuelle.mean(), frame.type_contrat.eq("Mensuel").mean())
    if drift:
        print("ALERTE : Data Drift significatif détecté -> Réentraînement recommandé !")
    if os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
            print(f"dataset_drift={str(drift).lower()}", file=output)


if __name__ == "__main__":
    main()
