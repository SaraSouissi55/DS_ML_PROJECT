# Prédiction des Charges Médicales

> Projet de Machine Learning — Régression | Master ISI

Ce projet applique une démarche complète de Data Science pour prédire les charges médicales individuelles facturées aux États-Unis, à partir de caractéristiques personnelles telles que l'âge, l'IMC, le nombre de dépendants et le statut fumeur.

---

## Table des matières

- [Contexte](#contexte)
- [Jeu de données](#jeu-de-données)
- [Structure du projet](#structure-du-projet)
- [Résumé des phases](#résumé-des-phases)
- [Résultats](#résultats)
- [Installation](#installation)
- [Lancer le notebook](#lancer-le-notebook)
- [Lancer le dashboard](#lancer-le-dashboard)
- [Dépendances](#dépendances)

---

## Contexte

**Objectif :** Prédire la variable `charges` (charges médicales annuelles en USD) à partir de 6 variables explicatives, en utilisant des modèles de régression linéaire avec et sans régularisation.

**Démarche :**
1. Analyse exploratoire des données (EDA)
2. Nettoyage et prétraitement
3. Entraînement de 4 modèles de régression (Linéaire, Ridge, Lasso, ElasticNet)
4. Évaluation avec RMSE, MAE, R², R² ajusté, MAPE
5. Sélection de features par Backward Elimination, RFE et analyse Lasso
6. Comparaison : toutes les features vs features sélectionnées
7. Sauvegarde du modèle et dashboard interactif Streamlit

---

## Jeu de données

| Propriété | Valeur |
|---|---|
| Fichier | `medical-charges.csv` |
| Observations | 1 339 (1 338 après suppression du doublon) |
| Features | 6 |
| Variable cible | `charges` (continue, USD) |

| Variable | Type | Description |
|---|---|---|
| `age` | Numérique | Âge du bénéficiaire principal (18–64 ans) |
| `sex` | Catégorielle | Sexe (`female`, `male`) |
| `bmi` | Numérique | Indice de Masse Corporelle (15.96–53.13) |
| `children` | Numérique | Nombre de dépendants couverts (0–5) |
| `smoker` | Catégorielle | Statut fumeur (`yes`, `no`) |
| `region` | Catégorielle | Zone résidentielle aux États-Unis (4 régions) |
| `charges` | Numérique | **Cible** — charges médicales individuelles facturées |

---

## Structure du projet

```
medical-charges-prediction/
│
├── medical-charges.csv               
├── charges_medical_final.ipynb       
├── dashboard.py                      
├── requirements.txt                  
├── README.md                         
│
└── saved_model/                      
    ├── lr_model.pkl                  
    ├── scaler.pkl                    
    └── selected_features.pkl         
```

---

## Résumé des phases

| Phase | Contenu |
|---|---|
| 1 — EDA | Analyse univariée, bivariée, multivariée · Détection des outliers (IQR) |
| 2 — Prétraitement | Valeurs manquantes · Doublons · Encodage (Label + One-Hot) · StandardScaler · Split train/test (80/20) |
| 3 — Modélisation | Régression Linéaire · Ridge · Lasso · ElasticNet · GridSearchCV |
| 4 — Validation croisée | Cross-validation 5-fold pour évaluer la robustesse |
| 5 — Évaluation | RMSE · MAE · R² · R² ajusté · MAPE · Analyse des résidus |
| 6 — Sélection de features | Backward Elimination (statsmodels) · RFE · Analyse coefficients Lasso |
| 7 — Comparaison | Toutes les features (8) vs features sélectionnées (4) sur tous les modèles |
| 8 — Conclusion | Meilleur modèle · Limites · Perspectives d'amélioration |
| 9 — Sauvegarde | Export du modèle avec `joblib` pour le dashboard |

---

## Résultats

### Meilleur modèle : Régression Linéaire (4 features sélectionnées)

| Métrique | Valeur |
|---|---|
| R² | 0.80 |
| R² ajusté | 0.80 |
| RMSE | 5 993 $ |
| MAE | 4 191 $ |
| MAPE | 41.4 % |

### Features sélectionnées (Backward Elimination)

| Feature | Coefficient | p-value |
|---|---|---|
| `smoker` | +23 078 $ | < 0.001 |
| `age` | +3 473 $ | < 0.001 |
| `bmi` | +1 928 $ | < 0.001 |
| `children` | +637 $ | < 0.001 |

Features éliminées : `sex` (p = 0.787), `region` (p > 0.28)

### Comparaison des modèles

| Modèle | RMSE (8 features) | RMSE (4 features) | R² (8 features) | R² (4 features) |
|---|---|---|---|---|
| Régression Linéaire | 5 956 $ | 5 993 $ | 0.81 | 0.80 |
| Ridge | ~5 956 $ | ~5 993 $ | 0.81 | 0.80 |
| Lasso | ~5 960 $ | ~6 000 $ | 0.81 | 0.80 |
| ElasticNet | ~5 957 $ | ~5 994 $ | 0.81 | 0.80 |

> La suppression des 4 features non significatives entraîne une perte de performance négligeable tout en produisant un modèle plus simple et plus interprétable.

---


## Dépendances

| Librairie | Utilisation |
|---|---|
| `pandas` | Manipulation des données |
| `numpy` | Calculs numériques |
| `matplotlib` / `seaborn` | Visualisations |
| `scikit-learn` | Modélisation, prétraitement, évaluation |
| `statsmodels` | Backward Elimination (p-values) |
| `joblib` | Sérialisation du modèle |
| `streamlit` | Dashboard interactif |

---

*Master ISI — Module Machine Learning / Régression*
