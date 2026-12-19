# TP 2 — Servir et surveiller le modèle de résiliation client

Ce deuxième TP prolonge le TP 1 consacré à l'entraînement, au versionnement et à l'enregistrement d'un modèle de prédiction du churn. L'objectif est de transformer le modèle entraîné en un service de prédiction accessible, reproductible et surveillable, tout en préparant une future boucle de réentraînement continu.

## Table des matières

- [1. Objectifs](#1-objectifs)
- [2. Technologies et architecture](#2-technologies-et-architecture)
- [3. Chargement et export du modèle](#3-chargement-et-export-du-modèle)
- [4. API de prédiction](#4-api-de-prédiction)
- [5. Exécution locale](#5-exécution-locale)
- [6. Conteneurisation Docker](#6-conteneurisation-docker)
- [7. Surveillance de la dérive des données](#7-surveillance-de-la-dérive-des-données)
- [8. Tests et intégration continue](#8-tests-et-intégration-continue)
- [9. Boucle de réentraînement proposée](#9-boucle-de-réentraînement-proposée)
- [10. Limites et pistes d'amélioration](#10-limites-et-pistes-damélioration)
- [11. Publication et conclusion](#11-publication-et-conclusion)

## 1. Objectifs

Le TP vise à couvrir les étapes suivantes du cycle de vie MLOps :

- exposer le pipeline de prédiction via une API REST FastAPI ;
- charger une version identifiée du modèle issu du registre MLflow ;
- valider strictement les données entrantes avec Pydantic ;
- protéger la route de prédiction par une clé API ;
- rendre le service portable à l'aide de Docker ;
- détecter les changements de distribution des données avec Evidently AI ;
- automatiser les contrôles d'intégration avec GitHub Actions ;
- définir les conditions d'un futur réentraînement et d'une promotion contrôlée.

Le modèle prédit la classe de résiliation d'un client (`0` : non-résiliation prédite, `1` : résiliation prédite) à partir de quatre caractéristiques métier. Il s'agit d'une prédiction et non d'une certitude sur le comportement futur du client.

## 2. Technologies et architecture

### 2.1 Stack technique

| Technologie | Rôle |
|---|---|
| Python | Entraînement, serving et scripts de monitoring |
| Scikit-learn | Pipeline de prétraitement et de classification |
| MLflow | Suivi des expérimentations et registre des modèles |
| DVC | Versionnement des jeux de données |
| FastAPI | Exposition du service REST |
| Pydantic | Validation du contrat d'entrée |
| Uvicorn | Serveur ASGI |
| Docker | Construction d'un environnement d'exécution portable |
| Evidently AI 0.4.39 | Analyse de dérive des variables |
| Pytest | Tests automatisés |
| GitHub Actions | Intégration continue |

### 2.2 Architecture générale

```mermaid
flowchart TD
    A["Données versionnées avec DVC"] --> B["Entraînement et suivi MLflow"]
    B --> C["Registre MLflow : churn-predictor"]
    C --> D["Alias production"]
    D --> E["Export d'une version figée"]
    E --> F["Pipeline autonome"]
    F --> G["Image Docker"]
    G --> H["API FastAPI"]
    I["Client"] -->|"POST /predict + clé API"| H
    H --> J["Validation Pydantic"]
    J --> K["Prédiction du pipeline"]
    K --> L["Classe et niveau de risque"]
    A --> M["Données de référence v2"]
    N["Nouvelles données"] --> O["Monitoring Evidently"]
    M --> O
    O --> P["Rapport de dérive"]
    P -.-> Q["Diagnostic et réentraînement éventuel"]
```

Deux chaînes sont distinguées :

- **Serving** : le modèle exporté traite les requêtes de prédiction, sans dépendre d'un registre distant à chaque appel.
- **Monitoring** : un traitement séparé compare les données de référence aux nouvelles observations et produit un rapport exploitable.

### 2.3 Organisation des principaux fichiers

| Chemin | Responsabilité |
|---|---|
| `src/app.py` | Application FastAPI et routes de service |
| `src/export_model.py` | Export portable du modèle de production |
| `src/generate_data.py` | Génération des données, y compris le scénario de dérive |
| `src/monitor.py` | Calcul des indicateurs de dérive et génération du rapport |
| `src/train.py` | Entraînement du modèle |
| `models/production_model/` | Modèle autonome exporté |
| `Dockerfile` | Construction de l'image du service |
| `.github/workflows/` | Workflows d'intégration continue |
| `preuves/` | Captures Swagger, Evidently et GitHub Actions |
| `drift_report.html` | Rapport HTML généré localement |
| `mlruns/` | Artefacts et métadonnées MLflow locaux |

Cette liste présente les éléments identifiés dans le TP, sans prétendre constituer l'inventaire exhaustif du dépôt.

## 3. Chargement et export du modèle

### 3.1 Chargement au démarrage

Le pipeline est chargé une seule fois à l'ouverture de l'application. Les requêtes réutilisent ensuite ce pipeline pour effectuer le prétraitement et la prédiction, ce qui évite de relire les artefacts à chaque appel.

La route `GET /health` permet de distinguer :

- un processus API qui répond ;
- un modèle effectivement chargé et disponible pour les prédictions.

Un orchestrateur doit examiner la valeur de `model_loaded`, et non uniquement le statut HTTP de la route de santé. Si le chargement a échoué, une requête de prédiction valide reçoit une réponse HTTP 503.

### 3.2 Portabilité et registre MLflow

Le registre local du TP 1 contient des références absolues vers les artefacts des runs MLflow. Ces chemins ne sont pas nécessairement disponibles dans le conteneur, dont l'application se trouve dans `/app`.

L'export résout donc l'alias `production` de `churn-predictor`, identifie la version exacte, copie les artefacts du pipeline avec sa signature et vérifie que le modèle peut être rechargé.

```mermaid
flowchart LR
    A["models:/churn-predictor@production"] --> B["Résolution de la version"]
    B --> C["Copie du modèle et de sa signature"]
    C --> D["Vérification du rechargement"]
    D --> E["models/production_model"]
    E --> F["Build Docker"]
```

Depuis la racine du dépôt, après avoir reconstitué le registre du TP 1 :

```bash
python src/export_model.py
```

**Important :** modifier l'alias dans MLflow ne modifie pas une image Docker déjà construite. Pour déployer une nouvelle version, il faut actualiser l'export, rejouer les contrôles et construire une nouvelle image. Ce mécanisme contribue à la reproductibilité du déploiement.

## 4. API de prédiction

### 4.1 Endpoints

| Méthode | Route | Description |
|---|---|---|
| GET | `/health` | Vérifie la disponibilité du processus et du modèle |
| POST | `/predict` | Calcule une prédiction à partir des caractéristiques du client |
| GET | `/docs` | Ouvre la documentation interactive Swagger UI |

La route de prédiction nécessite la clé transmise dans l'en-tête HTTP `X-API-Key`.

### 4.2 Contrat des données d'entrée

| Champ | Type attendu | Contraintes |
|---|---|---|
| `anciennete_mois` | Entier | De 0 à 120 inclus |
| `facture_mensuelle` | Nombre | Strictement supérieur à 0, au maximum 500 € |
| `appels_sav` | Entier | De 0 à 50 inclus |
| `type_contrat` | Chaîne | `Mensuel`, `Un_an` ou `Deux_ans` |

Pydantic valide les données avant leur transmission au modèle. Le mode strict rejette également les chaînes numériques et les champs inconnus.

Exemple de requête valide :

```json
{
  "anciennete_mois": 2,
  "facture_mensuelle": 95.5,
  "appels_sav": 4,
  "type_contrat": "Mensuel"
}
```

### 4.3 Cycle de prédiction

```mermaid
sequenceDiagram
    participant C as Client
    participant A as API FastAPI
    participant V as Authentification et validation
    participant M as Pipeline chargé

    C->>A: POST /predict avec X-API-Key
    A->>V: Contrôler la requête
    alt Entrées invalides
        V-->>C: HTTP 422 pour les données invalides
    else Requête autorisée et valide
        A->>M: Vérifier la disponibilité du modèle
        alt Modèle indisponible
            A-->>C: HTTP 503
        else Modèle disponible
            A->>M: Prétraiter et prédire
            M-->>A: Classe prédite
            A-->>C: HTTP 200 avec résultat
        end
    end
```

Le diagramme décrit le parcours logique, sans imposer l'ordre interne exact des contrôles d'authentification et de validation.

| Code HTTP | Situation documentée |
|---|---|
| 200 | Prédiction réussie |
| 422 | Données d'entrée non conformes |
| 503 | Modèle indisponible pour une requête valide |

Une facture de -10 € est par exemple refusée avant l'exécution du pipeline. Une facture de 0 € est également hors contrat. En revanche, une hausse générale des factures peut rester valide individuellement : la validation de schéma ne remplace donc pas la surveillance statistique.

## 5. Exécution locale

### 5.1 Prérequis

- avoir terminé le TP 1 pour reproduire des prédictions depuis le registre MLflow ;
- disposer de l'environnement Python du projet activé ;
- disposer du modèle autonome livré, ou exporter à nouveau le modèle ;
- travailler depuis la racine du dépôt (voir le [README général](README.md)).

### 5.2 Démarrage avec PowerShell

```powershell
$env:API_KEY = python -c "import secrets; print(secrets.token_hex(32))"
$env:MODEL_URI = "models:/churn-predictor@production"
uvicorn src.app:app --reload --port 8000
```

Pour tester directement le modèle autonome livré, ne pas définir `MODEL_URI` (et supprimer une éventuelle ancienne valeur).

```powershell
Remove-Item Env:MODEL_URI -ErrorAction SilentlyContinue
```

### 5.3 Démarrage avec Bash

```bash
export API_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
export MODEL_URI="models:/churn-predictor@production"
uvicorn src.app:app --reload --port 8000
```

Pour utiliser le modèle autonome lors d'un prochain démarrage :

```bash
unset MODEL_URI
```

Le mode `--reload` est destiné au développement local.

### 5.4 Tester le service

Ouvrir [Swagger UI](http://127.0.0.1:8000/docs), cliquer sur **Authorize**, saisir la clé API générée, puis ouvrir `POST /predict`, sélectionner **Try it out**, saisir le JSON de test et cliquer sur **Execute**.

Sous Bash, depuis un terminal dans lequel la même clé API est définie :

```bash
curl -i http://127.0.0.1:8000/health

curl -i -X POST http://127.0.0.1:8000/predict \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"anciennete_mois":2,"facture_mensuelle":95.5,"appels_sav":4,"type_contrat":"Mensuel"}'
```

Résultats rapportés lors du TP :

| Scénario | Résultat |
|---|---|
| Client avec 2 mois d'ancienneté, 95,50 € de facture, 4 appels et contrat mensuel | HTTP 200, classe 1, risque `Eleve` |
| Facture mensuelle négative (-10 €) | HTTP 422 sur `facture_mensuelle` |

Exemple de contrôle négatif sous Bash :

```bash
curl -i -X POST http://127.0.0.1:8000/predict \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"anciennete_mois":2,"facture_mensuelle":-10,"appels_sav":4,"type_contrat":"Mensuel"}'
```

![Documentation Swagger des deux routes](preuves/swagger.png)

Arrêter Uvicorn avec `Ctrl+C`. La clé API générée doit rester privée : ne pas la commiter ni l'inclure dans les captures ou journaux partagés.

## 6. Conteneurisation Docker

Le conteneur embarque les dépendances Python et le répertoire autonome exporté. Il exécute donc le service sans nécessiter les chemins absolus du registre local.

L'image utilisée dans le TP repose sur `python:3.9-slim`.

### 6.1 Construire et démarrer l'image

Depuis Git Bash ou Linux, avec Docker actif :

```bash
export API_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"

docker build -t churn-api:v1 .
docker run -d --name churn-service -e API_KEY \
  -p 127.0.0.1:8080:8000 churn-api:v1
```

Le port 8000 du conteneur est accessible sur le port 8080 de la machine, uniquement via l'interface locale. La clé est fournie à l'exécution et n'est pas intégrée à l'image.

### 6.2 Vérifier le service conteneurisé

Attendre le démarrage d'Uvicorn et contrôler les journaux si nécessaire :

```bash
docker logs churn-service
curl -i http://localhost:8080/health

curl -i -X POST http://localhost:8080/predict \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"anciennete_mois":48,"facture_mensuelle":45.0,"appels_sav":0,"type_contrat":"Deux_ans"}'
```

Les résultats obtenus lors du TP sur le runner GitHub Actions sous Linux sont :

- `model_loaded=true` ;
- classe prédite : `0` ;
- niveau de risque : `Faible`.

### 6.3 Arrêt et nettoyage

```bash
docker stop churn-service
docker rm churn-service
```

**Limite de la validation locale :** lors de l'essai sur Windows, Docker Desktop n'a pas pu monter son disque WSL. Le fonctionnement du conteneur a été validé sous Linux sur le runner CI, mais pas sur ce poste Windows lors de cet essai.

## 7. Surveillance de la dérive des données

### 7.1 Pourquoi surveiller un modèle ?

Un modèle est entraîné sur une distribution de données historique. En production, la population et les comportements des clients peuvent évoluer : changements tarifaires, évolution des contrats ou modifications des usages du service après-vente.

On distingue notamment :

| Notion | Définition |
|---|---|
| Data drift | Évolution de la distribution des entrées P(X) |
| Concept drift | Évolution de la relation P(Y\|X) entre les entrées et la cible |
| Dégradation des performances | Diminution de la qualité mesurée sur des observations étiquetées |

La détection de dérive des entrées constitue un signal d'alerte, mais ne démontre pas à elle seule une dégradation des performances.

### 7.2 Génération et analyse du scénario

```bash
python src/generate_data.py drifted
python src/monitor.py
```

Ouvrir ensuite `drift_report.html` dans un navigateur.

Le rapport compare :

- **Référence :** 1 500 clients du jeu de données v2.
- **Données courantes simulées :** 600 clients générés avec la graine 123.
- **Caractéristiques analysées :** les quatre variables d'entrée, sans la cible churn.
- **Seuil individuel utilisé dans cette expérience :** 0,1.
- **Outil :** Evidently AI 0.4.39.

Le scénario simule notamment une augmentation des factures et une hausse de la proportion de contrats mensuels.

### 7.3 Résultats de l'expérimentation

| Variable | Mesure du préréglage | Distance observée | Seuil | Dérive |
|---|---|---:|---:|---|
| facture_mensuelle | Wasserstein normalisée | 1,091157 | 0,1 | Oui |
| type_contrat | Jensen-Shannon | 0,217340 | 0,1 | Oui |
| appels_sav | Wasserstein normalisée | 0,034331 | 0,1 | Non |
| anciennete_mois | Wasserstein normalisée | 0,031447 | 0,1 | Non |

Les valeurs numériques représentent des distances statistiques et non des p-values ou des probabilités de résiliation.

- La distance de Wasserstein normalisée mesure le déplacement entre les distributions numériques selon l'échelle de normalisation retenue.
- La distance de Jensen-Shannon compare les proportions des modalités d'une variable catégorielle.

### 7.4 Interprétation métier

| Indicateur | Référence v2 | Données simulées | Évolution |
|---|---:|---:|---:|
| Facture mensuelle moyenne | 65,44 € | 86,84 € | +32,7 % |
| Part des contrats mensuels | 56,13 % | 82 % | +25,87 points de pourcentage |

Le multiplicateur 1,35 est appliqué à un nouvel échantillon, ce qui explique que l'augmentation observée entre les deux moyennes ne soit pas exactement de 35 %.

Sur les quatre variables, deux présentent une dérive individuelle. La proportion atteint donc 50 %, ce qui suffit à déclencher le critère global de ce rapport : `dataset_drift = True`.

Le résultat est cohérent avec le scénario artificiel et indique que le monitoring détecte les changements injectés. Il ne prouve ni une modification de la relation entre les entrées et la résiliation, ni une baisse du F1. Pour mesurer la qualité du modèle en production, il faut obtenir les résiliations effectivement observées.

![Rapport Evidently et distances observées](preuves/drift.png)

### 7.5 Action après réception d'une alerte

Une alerte de dérive devrait lancer d'abord un diagnostic : contrôler les données manquantes, les unités, les changements de collecte, les volumes et la persistance du phénomène. Un changement statistique peut être légitime ou temporaire ; il ne doit pas entraîner automatiquement une promotion de modèle.

## 8. Tests et intégration continue

### 8.1 Tests locaux

```bash
pytest -v
```

Lors du TP initial, les trois tests ont été validés :

| Test | Objectif | Résultat rapporté |
|---|---|---|
| Santé | Vérifier le fonctionnement de la route de santé | Réussi |
| Prédiction | Vérifier une requête valide | Réussi |
| Validation | Vérifier le rejet d'une entrée invalide | Réussi |

Les 16 avertissements observés n'ont pas interrompu l'exécution des tests. Ils restent toutefois à examiner pour prévenir d'éventuels problèmes de compatibilité ou de dépréciation.

### 8.2 GitHub Actions

Le workflow est déclenché lors des push et pull requests vers les branches `main` et `master`. Il vérifie l'intégration du service et les contrôles automatisés, sans promotion automatique d'un nouveau modèle.

```mermaid
flowchart TD
    A["Push ou pull request"] --> B["Runner Ubuntu 22.04"]
    B --> C["Installation de Python 3.9 et des dépendances"]
    C --> D["Tests automatisés"]
    D --> E["Construction et contrôle Docker"]
    E --> F{"Contrôles réussis ?"}
    F -->|Oui| G["Intégration validée"]
    F -->|Non| H["Analyser les erreurs et corriger"]
```

Ce schéma synthétise les contrôles rapportés, sans reproduire exactement la configuration YAML.

La première tentative sur `ubuntu-latest` a échoué avant l'installation : Ubuntu 26.04 ne proposait pas Python 3.9 via `setup-python` dans cette exécution. Le passage à Ubuntu 22.04 a permis de conserver la version de Python demandée pour le TP.

[Consulter l'exécution validée du pipeline](https://github.com/NisAida1/MLOps-TP/actions/runs/50083767830)

![GitHub Actions : exécution réussie du workflow MLOps CI Pipeline](preuves/actions.png)

### 8.3 Gestion des artefacts

Le modèle exporté est suivi par Git dans le cadre du TP. Le rapport HTML généré, les CSV et `mlruns/` restent locaux. Pour une plateforme de production, le stockage des artefacts et des datasets devrait être externalisé et versionné, avec des droits d'accès adaptés.

## 9. Boucle de réentraînement proposée

Cette partie présente une extension envisageable pour le TP 3 (Continuous Training). Elle ne correspond pas à un réentraînement automatique déjà implémenté dans le TP 2.

### 9.1 Déclenchement d'un diagnostic

Dans un workflow planifié, récupérer la référence DVC et un lot de production horodaté depuis un stockage accessible au runner. Le stockage local du TP 1 doit alors être partagé ou répliqué.

Le script de monitoring écrit le booléen dans `GITHUB_OUTPUT`. L'identifiant `audit` permet d'utiliser ce résultat dans une étape suivante, par exemple :

```yaml
- name: Auditer la dérive
  id: audit
  run: python src/monitor.py

- name: Signaler une dérive
  if: steps.audit.outputs.dataset_drift == 'true'
  run: echo "Dérive détectée - diagnostic nécessaire"
```

Cet extrait illustre une condition de diagnostic à intégrer dans un workflow disposant des dépendances et des données nécessaires ; ce n'est pas un workflow autonome complet.

### 9.2 Processus cible

```mermaid
flowchart TD
    A["Nouveau lot de données horodaté"] --> B["Contrôler la qualité des données"]
    B --> C["Comparer les données avec Evidently"]
    C --> D{"Dérive détectée ?"}
    D -->|Non| E["Maintenir le modèle actif"]
    D -->|Oui| F["Diagnostiquer et confirmer la dérive"]
    F --> G{"Dérive persistante et labels disponibles ?"}
    G -->|Non| H["Poursuivre la surveillance et la collecte"]
    G -->|Oui| I["Versionner la nouvelle fenêtre avec DVC"]
    I --> J["Entraîner un candidat et le tracer dans MLflow"]
    J --> K["Comparer candidat et modèle actif"]
    K --> L{"Critères de promotion respectés ?"}
    L -->|Non| E
    L -->|Oui| M["Valider et promouvoir le candidat"]
    M --> N["Exporter le modèle et rejouer les tests"]
    N --> O["Construire une nouvelle image"]
    O --> P["Déployer et surveiller"]
    P --> Q{"Incident ou régression ?"}
    Q -->|Oui| R["Revenir à la version précédente"]
    Q -->|Non| A
```

### 9.3 Critères de comparaison proposés

| Critère | Objectif |
|---|---|
| F1-score | Comparer la qualité de classification sur les résiliations observées |
| AUC ROC | Évaluer la capacité de discrimination |
| Latence | Vérifier le coût temporel de la prédiction |
| Qualité par contrat | Détecter des régressions sur une sous-population |
| Qualité des données | Vérifier les unités, valeurs manquantes et volumes |
| Reproductibilité | Conserver les versions des données, du modèle et des paramètres |

Si les labels sont disponibles et la dérive persistante, versionner la nouvelle fenêtre avec DVC, mettre à jour le chemin et le tag YAML, puis exécuter `python src/train.py` sur un registre partagé. Comparer les modèles sur une fenêtre récente indépendante et conserver l'ancienne image pour permettre un retour arrière.

Si des actions de fidélisation sont déclenchées par le modèle, elles peuvent influencer les résiliations observées. Conserver un groupe témoin lorsque cela est possible aide à limiter les boucles de rétroaction décrites par Sculley et al. (2015), section 4.

## 10. Limites et pistes d'amélioration

| Limite actuelle | Amélioration proposée |
|---|---|
| Détection de dérive sur un lot simulé | Collecter des lots de production horodatés |
| Absence de labels dans le rapport de dérive | Suivre les performances sur les résiliations effectivement observées |
| Rapport généré localement | Planifier le monitoring et publier les rapports dans un stockage partagé |
| Clé API simple | Ajouter TLS, rotation des secrets et contrôles d'accès adaptés au contexte |
| Santé fondée notamment sur `model_loaded` | Distinguer explicitement les contrôles de vie et de disponibilité |
| Tests initiaux limités à trois scénarios | Ajouter des tests de sécurité, de limites de schéma, de charge et d'indisponibilité du modèle |
| Registre local et artefacts suivis par Git | Utiliser un registre et un stockage d'artefacts partagés |
| Promotion manuelle | Définir des critères de validation et une procédure de rollback |
| Validation Docker locale Windows incomplète | Corriger l'environnement WSL et répéter le contrôle local |

Ces améliorations sont des propositions, et non des fonctionnalités déjà validées.

## 11. Publication et conclusion

### 11.1 Publier les modifications

Avant de publier, vérifier les fichiers modifiés et s'assurer qu'aucune clé API, donnée locale non destinée au dépôt ou artefact volumineux inattendu n'est inclus :

```bash
git status --short
git diff
git add .
git diff --cached --stat
git commit -m "TP2: API FastAPI, conteneur Docker, monitoring Evidently AI et CI GitHub Actions"
git push
```

Suivre ensuite les résultats dans [GitHub Actions](https://github.com/NisAida1/MLOps-TP/actions).

### 11.2 Bilan

Le TP 2 permet de passer d'un modèle enregistré dans MLflow à un service de prédiction conteneurisé. La validation des entrées améliore la robustesse de l'API, l'export garantit la portabilité du modèle et les tests automatisés contrôlent son intégration.

L'expérience Evidently met en évidence une dérive sur deux des quatre caractéristiques, en cohérence avec les changements simulés des factures et des contrats. Elle illustre la nécessité de surveiller les données après le déploiement, sans confondre dérive statistique et perte de performance.

Le TP 3 pourra prolonger cette démarche en mettant en place un réentraînement conditionnel, une comparaison objective des candidats et une promotion contrôlée des nouvelles versions.

### Références et ressources

- [FastAPI](https://fastapi.tiangolo.com/)
- [MLflow](https://mlflow.org/)
- [DVC](https://dvc.org/)
- [Evidently AI](https://www.evidentlyai.com/)
- [Documentation Docker](https://docs.docker.com/)
- [GitHub Actions](https://docs.github.com/actions)
- Sculley, D. et al. (2015). *Hidden Technical Debt in Machine Learning Systems*, section 4.
