"""Stratégies de traitement du déséquilibre : le « minimum » demandé par le sujet.

Chaque stratégie est une fonction `(clé_modèle, y_train) -> (modèle, sampler)` : elle renvoie le
modèle de base (réglages figés de `fraude.models`) éventuellement pondéré, et le sampler à placer
dans `make_pipeline` (ou None).

| Stratégie   | Ce qui change                                | Taille de l'échantillon vu |
|-------------|----------------------------------------------|----------------------------|
| sans        | rien (référence)                             | inchangée                  |
| poids       | erreurs sur les fraudes pondérées ≈ × 600    | inchangée                  |
| ros         | fraudes dupliquées jusqu'à l'équilibre       | ≈ × 2 (fraudes = légitimes)|
| smote       | fraudes synthétiques interpolées (k = 5)     | ≈ × 2                      |
| rus         | légitimes tirés au hasard jusqu'à l'équilibre| ≈ 600 lignes               |

`sampling_strategy` = rapport fraudes / légitimes visé après rééchantillonnage (1,0 = équilibre
complet). On commence par l'équilibre complet, la version « par défaut » des bibliothèques ;
l'effet du niveau de rééquilibrage (0,01 → 1) est une expérience à part.
"""

from __future__ import annotations

from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler

from fraude.models import BASE_MODELS, SEED

STRATEGIES = ["sans", "poids", "ros", "smote", "rus"]

LABELS = {
    "sans": "Sans traitement",
    "poids": "Pondération des classes",
    "ros": "Sur-échantillonnage aléatoire",
    "smote": "SMOTE",
    "rus": "Sous-échantillonnage aléatoire",
}


def imbalance_ratio(y) -> float:
    """Nombre de légitimes par fraude (≈ 600 sur le train)."""
    n_pos = int(y.sum())
    return (len(y) - n_pos) / n_pos


def build(model_key: str, strategy: str, y_train=None, sampling_strategy: float = 1.0,
          n_jobs: int = 1):
    """Renvoie (modèle, sampler) pour un couple (modèle, stratégie).

    Pondération : `class_weight="balanced"` pour la LogReg et la RF (poids recalculé à chaque
    ajustement, donc à chaque pli) ; pour XGBoost, `scale_pos_weight` = rapport légitimes/fraudes
    de `y_train` (les plis sont stratifiés, le rapport y est quasi identique).
    """
    make = BASE_MODELS[model_key]
    sampler = None
    if strategy == "poids":
        if model_key == "xgb":
            if y_train is None:
                raise ValueError("y_train requis pour calculer scale_pos_weight")
            model = make(scale_pos_weight=imbalance_ratio(y_train), n_jobs=n_jobs)
        else:
            model = make(class_weight="balanced", n_jobs=n_jobs)
        return model, None

    model = make(n_jobs=n_jobs)
    if strategy == "ros":
        sampler = RandomOverSampler(sampling_strategy=sampling_strategy, random_state=SEED)
    elif strategy == "smote":
        sampler = SMOTE(sampling_strategy=sampling_strategy, k_neighbors=5, random_state=SEED)
    elif strategy == "rus":
        sampler = RandomUnderSampler(sampling_strategy=sampling_strategy, random_state=SEED)
    elif strategy != "sans":
        raise ValueError(f"Stratégie inconnue : {strategy}")
    return model, sampler
