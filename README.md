# Virus Diag

Système de diagnostic automatique du diabète à partir de données patients et de modèles de Machine Learning.

## Design patterns

### Builder
`VirusModelBuilder` construit le pipeline IA étape par étape et renvoie un `VirusDiagnosisSystem` complet.

```
load_data() -> split_data() -> scale_features() -> build_dataset() -> train_model() -> build()
```

- Chaque étape renvoie `self` (interface fluide) et peut être testée seule.
- L'ordre est imposé : une étape appelée trop tôt lève une erreur explicite.
- `Trainer` utilise le Builder à la place de l'ancien code procédural.

### Strategy
- `Model` (`core/model.py`) est l'interface de stratégie.
- `LogisticRegression`, `NeuralNetwork` et `KNN` sont les stratégies concrètes.
- `ModelContext` (`pipeline/model_context.py`) délègue `fit` et `predict` à la stratégie courante.
- `VirusDiagnosisSystem.change_strategy(modele)` remplace l'algorithme et le réentraîne.

## Structure

```
virus_diag/
├── main.py                          # point d'entrée (menu de choix du modèle)
├── app/
│   ├── api.py                       # API FastAPI (/diagnose)
│   └── interface_clinique.py        # interface console
├── core/
│   ├── model.py                     # interface Strategy
│   ├── logistic_regression.py       # stratégie concrète
│   ├── neural_network.py            # stratégie concrète
│   ├── knn.py                       # stratégie concrète
│   └── dataset.py
├── pipeline/
│   ├── virus_model_builder.py       # Builder
│   ├── virus_diagnosis_system.py    # produit final du Builder
│   ├── model_context.py             # contexte Strategy
│   ├── trainer.py                   # orchestre le Builder
│   ├── evaluator.py
│   └── predictor.py
├── utils/                           # preprocessing, métriques
└── data/diabetes_prediction_dataset.csv
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install scikit-learn pandas numpy fastapi uvicorn
```

## Utilisation

Console :

```bash
python main.py
```

Choisissez le modèle (1 : régression logistique, 2 : réseau de neurones, 3 : KNN). Le programme entraîne et évalue le modèle, puis demande les informations d'un patient pour donner le diagnostic.

API :

```bash
uvicorn app.api:app --reload
```

Requête `POST /diagnose` avec `age`, `hypertension`, `heart_disease`, `bmi`, `HbA1c_level` et `blood_glucose_level`.

