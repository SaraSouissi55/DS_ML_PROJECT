# Heart Disease UCI — Classification Binaire

Prédiction de la maladie cardiaque à partir de données cliniques via un pipeline complet de Machine Learning, du prétraitement jusqu'au déploiement d'une API Flask.

---

## Contexte

Les maladies cardiovasculaires représentent la première cause de mortalité mondiale (~17.9 millions de décès/an). Ce projet applique des algorithmes de classification binaire sur le dataset UCI Heart Disease pour prédire la présence ou l'absence de maladie cardiaque chez un patient.

---

## Dataset

- **Source** : UCI Machine Learning Repository — Heart Disease Dataset
- **Dimensions** : 920 patients, 16 variables (dont 1 identifiant, 1 cible)
- **Centres hospitaliers** : Cleveland, Hungary, Switzerland, VA Long Beach
- **Variable cible** : `num` binarisée → `target` (0 = sain, 1 = malade)

---

## Structure du Projet

```
heart-disease-uci/
├── heart_disease_analysis.ipynb   # Notebook complet
├── heart_disease_uci.csv          # Dataset source
├── app.py                         # API Flask
├── xgboost_model.pkl              # Modèle sauvegardé
├── scaler.pkl                     # StandardScaler sauvegardé
├── features.pkl                   # Variables sélectionnées
├── templates/
│   └── index.html                 # Interface web
├── static/
│   └── style.css                  # Styles
└── README.md
```

---

## Pipeline

### Etape 1 — Chargement
Importation des bibliothèques et du dataset, vérification des dimensions et types.

### Etape 2 — Analyse Exploratoire (EDA)
- Statistiques descriptives
- Analyse des valeurs manquantes
- Distribution de la variable cible
- Histogrammes KDE avec moyenne et médiane
- Détection des outliers (IQR)
- Distribution des variables catégorielles
- Matrice de corrélation
- Relations variables vs cible

### Etape 3 — Nettoyage et Prétraitement
- Suppression de `id`, `dataset`, `num`
- Correction des valeurs aberrantes (`chol=0`, `trestbps=0`)
- Imputation par médiane (numériques) et mode (catégorielles)
- LabelEncoder sur les variables catégorielles
- Split 80/20 stratifié (`random_state=42`)
- StandardScaler

### Etape 4 — Modélisation Baseline
8 modèles entraînés avec hyperparamètres par défaut :

| # | Modèle |
|---|---|
| 1 | Logistic Regression (L2) |
| 2 | Logistic Regression (L1) |
| 3 | Logistic Regression (ElasticNet) |
| 4 | SVC |
| 5 | KNN |
| 6 | Decision Tree |
| 7 | Random Forest |
| 8 | XGBoost |

### Etape 5 — Evaluation
- Matrices de confusion
- Classification reports
- Courbes ROC superposées
- Tableau comparatif trié par ROC AUC

### Etape 6 — Sélection de Variables (Backward Elimination)
- Seuil α = 0.05
- 5 variables éliminées : `trestbps`, `fbs`, `slope`, `thal`, `restecg`
- 8 variables conservées : `age`, `sex`, `cp`, `chol`, `thalch`, `exang`, `oldpeak`, `ca`

### Etape 7 — Fine-Tuning (GridSearchCV)
- 5-folds cross-validation stratifiée
- Scoring : ROC AUC
- Grilles d'hyperparamètres pour chaque modèle

### Etape 8 — Comparaison Finale
Tableau Baseline vs Tuned avec delta sur Accuracy, F1-Score et ROC AUC.

### Etape 9 — Conclusion
Synthèse, limites et perspectives.

---

## Resultats

| Aspect | Resultat |
|---|---|
| Equilibre des classes | ~44% sains / ~56% malades |
| Variables sélectionnées | `age`, `sex`, `cp`, `chol`, `thalch`, `exang`, `oldpeak`, `ca` |
| Meilleur modèle | XGBoost |
| ROC AUC | 0.9108 |
| F1-Score | 0.8406 |
| Accuracy | 0.8207 |
| Meilleurs hyperparamètres | `learning_rate=0.05`, `max_depth=3`, `n_estimators=100`, `subsample=0.8`, `colsample_bytree=0.8` |

---

## Déploiement

### Lancer l'application

```bash
pip install flask joblib scikit-learn pandas numpy xgboost
python app.py
```

Ouvrir dans le navigateur : `http://127.0.0.1:5000`

### Entrées du formulaire

| Variable | Description | Type |
|---|---|---|
| `age` | Age du patient | Numérique (28–77) |
| `sex` | Sexe | 0 = Femme, 1 = Homme |
| `cp` | Type de douleur thoracique | 0–3 |
| `chol` | Cholestérol sérique (mg/dl) | Numérique |
| `thalch` | Fréquence cardiaque maximale | Numérique |
| `exang` | Angine induite par l'exercice | 0 = Non, 1 = Oui |
| `oldpeak` | Dépression ST | Numérique |
| `ca` | Nombre de vaisseaux majeurs | 0–3 |

---

## Technologies

| Categorie | Outils |
|---|---|
| Langage | Python 3.x |
| Data | pandas, numpy |
| Visualisation | matplotlib, seaborn |
| Machine Learning | scikit-learn, xgboost |
| Statistiques | scipy |
| Déploiement | Flask, joblib |

---

## Limites

- 920 observations limitées pour des modèles plus complexes (deep learning)
- Hétérogénéité potentielle entre les 4 centres hospitaliers
- Binarisation de la cible : perte des niveaux de sévérité 1 à 4
- Valeurs manquantes élevées sur `ca` (~65%) et `slope` (~33%)
- Backward Elimination appliquée via OLS sur cible binaire

---

## Perspectives

- Hébergement cloud (Heroku, Render, AWS)
- Classification multi-classe sur les 5 niveaux de sévérité
- Deep Learning (MLP, TabNet) sur dataset plus volumineux
- Interprétabilité avec SHAP ou LIME
- Validation clinique sur données externes indépendantes
