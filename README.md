# TP 2 • Servir et surveiller le modèle de résiliation

## 1. Architecture de prédiction

Le service charge une seule fois le pipeline à l’ouverture de l’application. `GET /health` indique si le processus répond et si le modèle est chargé. Un orchestrateur doit lire **model_loaded** pour décider d’envoyer du trafic. Si le chargement échoue, une prédiction valide reçoit HTTP 503.

Avant `predict`, Pydantic impose un entier de 0 à 120 mois, une facture strictement positive jusqu’à 500 €, un entier de 0 à 50 appels et l’un des contrats Mensuel, Un_an ou Deux_ans. Le mode strict rejette aussi les chaînes numériques et les champs inconnus. Une erreur HTTP 422 localise le champ invalide avant toute transformation. Une hausse générale des factures peut pourtant respecter ce contrat. D’où l’intérêt de surveiller aussi les distributions.

Le registre local contient des références absolues vers les artefacts des runs. Elles ne sont plus valides dans /app. L’export résout l’alias **production**, fixe sa version, copie le pipeline avec sa signature et vérifie qu’il se recharge. Le conteneur embarque ce répertoire autonome. Changer l’alias ne modifie donc pas une image déjà construite. Pour déployer une nouvelle version, il faut refaire l’export et le build.

### Rejouer les contrôles

Depuis la [racine du projet](README.md), dans l’environnement activé, utiliser le registre après le TP 1. Pour tester directement le modèle livré, omettre la ligne MODEL_URI.

```powershell
$env:API_KEY = python -c "import secrets; print(secrets.token_hex(32))"
$env:MODEL_URI = "models:/churn-predictor@production"
uvicorn src.app:app --reload --port 8000
```

Sous Bash, [configurer la clé](README.md#tester-et-démarrer-lapi) puis utiliser `export MODEL_URI=models:/churn-predictor@production`. Dans [Swagger UI](http://127.0.0.1:8000/docs), saisir la clé via **Authorize**, ouvrir POST /predict, choisir **Try it out**, saisir le corps suivant puis **Execute**.

```json
{"anciennete_mois":2,"facture_mensuelle":95.5,"appels_sav":4,"type_contrat":"Mensuel"}
```

Le contrôle sur le registre renvoie HTTP 200, classe 1 et `Eleve`, graphie du test fourni. Avec −10 € on obtient HTTP 422 sur facture_mensuelle. Arrêter Uvicorn avec Ctrl+C. Supprimer la surcharge avec `Remove-Item Env:MODEL_URI` ou `unset MODEL_URI`. Avec un registre reconstitué, lancer `python src/export_model.py` pour actualiser models/production_model.

![Documentation Swagger des deux routes](preuves/swagger.png)

Dans Git Bash ou Linux, moteur Docker actif, reproduire le contrôle réalisé sur le runner GitHub. Attendre la fin du démarrage Uvicorn avant les requêtes.

```sh
export API_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
docker build -t churn-api:v1 .
docker run -d --name churn-service -e API_KEY -p 127.0.0.1:8080:8000 churn-api:v1
curl http://localhost:8080/health
curl -X POST http://localhost:8080/predict -H "X-API-Key: $API_KEY" -H 'Content-Type: application/json' -d '{"anciennete_mois":48,"facture_mensuelle":45.0,"appels_sav":0,"type_contrat":"Deux_ans"}'
docker stop churn-service && docker rm churn-service
```

Le conteneur a retourné `model_loaded=true` et, pour le contrat de deux ans, la classe 0 avec le risque `Faible`. Cette vérification a été réalisée sous Linux sur GitHub Actions. Sur le poste Windows, Docker Desktop n’a pas pu monter son disque WSL lors de l’essai.

## 2. Dérive des données

```sh
python src/generate_data.py drifted
python src/monitor.py
```

Ouvrir drift_report.html dans un navigateur. Le rapport compare les 1 500 clients de v2 aux 600 clients simulés avec la graine 123, sans la cible churn. Les distances observées par Evidently 0.4.39 sont comparées au seuil de 0,1. Ce sont des distances, pas des probabilités critiques.

| Variable | Mesure retenue par le préréglage | Distance | Dérive |
|---|---|---:|---|
| facture_mensuelle | Wasserstein normalisée | 1,091157 | Oui |
| type_contrat | Jensen-Shannon | 0,217340 | Oui |
| appels_sav | Wasserstein normalisée | 0,034331 | Non |
| anciennete_mois | Wasserstein normalisée | 0,031447 | Non |

La facture moyenne passe de 65,44 € à 86,84 € (+32,7 %). Le multiplicateur 1,35 s’applique à un nouvel échantillon, ce qui explique l’écart avec une hausse exacte de 35 % entre les deux moyennes. Les contrats mensuels passent de 56,13 % à 82 %, soit +25,87 points. Wasserstein mesure le déplacement des valeurs numériques sur leur échelle normalisée. Jensen-Shannon compare les proportions des modalités sans leur attribuer un ordre.

Deux variables sur quatre atteignent le critère individuel. La proportion de 50 % suffit à déclencher **dataset_drift = True**. Ce changement de P(X) ne prouve ni une évolution de P(churn | X), ni une baisse du F1. Il faut recueillir les résiliations effectivement observées pour les vérifier.

![Rapport Evidently et distances observées](preuves/drift.png)

## 3. Boucle de réentraînement proposée

Dans un workflow planifié, récupérer la référence DVC et un lot de production horodaté depuis un stockage accessible au runner. Le stockage local du TP 1 doit alors être partagé ou répliqué. Donner à l’étape qui lance `python src/monitor.py` l’identifiant `audit`. Le script écrit le booléen dans GITHUB_OUTPUT. La condition `if: steps.audit.outputs.dataset_drift == 'true'` peut déclencher une étape de diagnostic.

Vérifier d’abord les unités et la qualité de collecte. Si la dérive persiste et que les labels sont disponibles, versionner la nouvelle fenêtre avec DVC, mettre à jour le chemin et le tag YAML, puis lancer `python src/train.py` sur un registre partagé. Comparer candidat et modèle actif sur une fenêtre récente indépendante. Contrôler F1, AUC, latence et résultats par type de contrat. Conserver un groupe témoin si les offres de fidélisation influencent les départs observés. Cette précaution limite la boucle de rétroaction décrite par Sculley et al. (2015, section 4).

Après validation, promouvoir le candidat, exporter le modèle, rejouer les tests et reconstruire l’image. Conserver l’ancienne image pour revenir en arrière. Cette extension relève du CT étudié au TP 3. Le workflow du TP 2 valide les changements sans promotion automatique.

## 4. Preuves d’intégration

Lors du TP initial, `pytest -v` a validé les trois tests de santé, de prédiction et de rejet des entrées invalides. Les 16 avertissements n’ont pas interrompu les tests. Le workflow vérifie les push et pull requests vers main et master. Le modèle est suivi par Git. Le rapport HTML, les CSV et mlruns restent locaux.

[Exécution validée du pipeline](https://github.com/NisAida1/MLOps-TP/actions/runs/50083767830) · La première tentative sous ubuntu-latest a échoué avant l’installation car Ubuntu 26.04 ne proposait pas Python 3.9 via setup-python. Le runner Ubuntu 22.04 permet de conserver la version demandée. L’image Docker utilise python:3.9-slim.

![GitHub Actions, exécution réussie du workflow MLOps CI Pipeline](preuves/actions.png)

Pour publier une mise à jour après vérification des fichiers, utiliser `git add .`, `git commit -m "TP2: API FastAPI, conteneur Docker, monitoring Evidently AI et CI GitHub Actions"`, puis `git push`. Suivre les étapes dans [Actions](https://github.com/NisAida1/MLOps-TP/actions).
