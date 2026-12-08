"""Classifieurs de base, définis une seule fois pour toute l'étude.

Pourquoi un module dédié : le sujet demande de « distinguer l'effet de l'algorithme de
classification de l'effet de la stratégie de rééquilibrage ». Il faut donc que chaque
algorithme garde EXACTEMENT les mêmes hyperparamètres d'une stratégie à l'autre ; seuls le
sampler (dans `make_pipeline`) ou la pondération (`class_weight` / `scale_pos_weight`) changent.

Les hyperparamètres sont fixés a priori (valeurs usuelles, pas d'optimisation) : régler chaque
couple (modèle, stratégie) séparément mélangerait l'effet du réglage et celui du rééquilibrage.
Voir docs/claude/04_modeles.md pour la justification de chaque valeur.

`n_jobs=1` par défaut : `evaluate` lance déjà 15 plis en parallèle (quota de 15 CPU).
Pour `quick_evaluate` (un seul pli), passer `n_jobs=-1`.
"""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

SEED = 42


def make_logreg(class_weight=None, n_jobs: int = 1, **kwargs) -> LogisticRegression:
    """Régression logistique L2 (C = 1). Modèle de référence interprétable.

    Les variables sont standardisées dans le pipeline, donc la pénalité L2 traite toutes
    les variables de la même façon.
    """
    params = dict(C=1.0, max_iter=2000, class_weight=class_weight, random_state=SEED)
    params.update(kwargs)
    return LogisticRegression(**params)


def make_rf(class_weight=None, n_jobs: int = 1, **kwargs) -> RandomForestClassifier:
    """Forêt aléatoire : 200 arbres complets, max_features = sqrt(p) (défaut).

    200 arbres : au-delà, la PR-AUC ne bouge plus de façon visible pour un coût linéaire
    (≈ 1,3 s par arbre et par pli). `min_samples_leaf=1` (défaut) : arbres profonds, ce qui
    rend les probabilités assez « granulaires » (fractions de votes), à garder en tête pour
    l'étude du seuil.
    """
    params = dict(n_estimators=200, class_weight=class_weight, n_jobs=n_jobs,
                  random_state=SEED)
    params.update(kwargs)
    return RandomForestClassifier(**params)


def make_xgb(scale_pos_weight: float = 1.0, n_jobs: int = 1, **kwargs):
    """Gradient boosting XGBoost (histogrammes), 300 arbres de profondeur 6, pas de 0,05.

    Régularisation laissée aux valeurs par défaut de XGBoost, qui évitent la divergence
    observée avec HistGradientBoosting sans l2 (cf. CLAUDE.md) : `reg_lambda=1` et
    `min_child_weight=1`, ce dernier portant sur la somme des hessiennes p(1-p) d'une feuille,
    donc interdisant les feuilles « presque pures » à quelques fraudes qui donnent des pas de
    Newton énormes.
    `scale_pos_weight=1` = sans traitement ; la pondération sera une stratégie à part.
    Pas d'arrêt précoce : il demanderait un jeu de validation interne à chaque pli.
    """
    from xgboost import XGBClassifier  # import local : dépendance lourde

    params = dict(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8,
                  colsample_bytree=0.8, tree_method="hist", scale_pos_weight=scale_pos_weight,
                  eval_metric="aucpr", n_jobs=n_jobs, random_state=SEED)
    params.update(kwargs)
    return XGBClassifier(**params)


BASE_MODELS = {"logreg": make_logreg, "rf": make_rf, "xgb": make_xgb}
