# %% [markdown]
# # 02 — Modèles de référence, sans traitement du déséquilibre
#
# Le sujet demande d'abord « un modèle de référence entraîné sur les données originales »,
# et de « distinguer l'effet de l'algorithme de classification de l'effet de la stratégie de
# rééquilibrage ». Ce notebook pose donc **le point zéro** de chaque algorithme :
#
# | Modèle | Pourquoi |
# |---|---|
# | Régression logistique | linéaire, interprétable, référence demandée par le sujet |
# | Random Forest | non linéaire, bagging : moyenne de votes, peu sensible au réglage |
# | XGBoost | non linéaire, boosting : corrige itérativement les erreurs, souvent le plus performant sur données tabulaires |
#
# Aucun rééchantillonnage, aucune pondération. Hyperparamètres fixés a priori dans
# `src/fraude/models.py`, identiques pour toutes les stratégies qui suivront.
#
# Questions :
# 1. Quel niveau de PR-AUC atteint-on **sans rien faire** ? (si c'est déjà élevé, le rééquilibrage
#    a peu de marge sur le classement, mais peut en avoir sur le seuil)
# 2. Le seuil 0,5 est-il raisonnable pour ces modèles ?
# 3. Les trois modèles ratent-ils les **mêmes** fraudes ? (lien avec la typologie, piste prioritaire n° 2)

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve

from fraude.benchmark import (CVResult, compute_metrics, evaluate, format_summary,
                              load_split, make_pipeline, summarize)
from fraude.data import PROJECT_ROOT
from fraude.models import make_logreg, make_rf, make_xgb

FIG_DIR = PROJECT_ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
COLORS = {"logreg": "#4C72B0", "rf": "#55A868", "xgb": "#C44E52"}
LABELS = {"logreg": "Régression logistique", "rf": "Random Forest", "xgb": "XGBoost"}

def save(fig, name):
    fig.savefig(FIG_DIR / f"ref_{name}.png", dpi=150, bbox_inches="tight")

split = load_split()
X, y = split.X_train, split.y_train
split.describe()

# %% [markdown]
# ## 1. Validation croisée (5 plis × 3 répétitions)
#
# Les résultats sont sauvegardés dans `data/results/ref_<modèle>/`. Si c'est déjà le cas, on les
# recharge (mettre `RECALCULER = True` pour forcer). Durée indicative : régression logistique
# quelques secondes, XGBoost ≈ 1 min, Random Forest ≈ 7 min.

# %%
RECALCULER = False
MODELES = {"logreg": make_logreg(), "rf": make_rf(), "xgb": make_xgb()}

results = {}
for key, model in MODELES.items():
    name = f"ref_{key}"
    try:
        if RECALCULER:
            raise FileNotFoundError
        results[key] = CVResult.load(name)
    except FileNotFoundError:
        results[key] = evaluate(make_pipeline(model), X, y, name=name)

table = summarize(results)
format_summary(table)

# %% [markdown]
# ## 2. Variabilité et comparaison appariée
#
# Chaque pli contient ≈ 76 fraudes : la PR-AUC varie donc sensiblement d'un pli à l'autre.
# Comme **tous les modèles voient exactement les mêmes plis**, on compare les modèles pli par
# pli (différences appariées) : cela retire la part de variabilité due à la difficulté du pli.

# %%
pr = pd.DataFrame({k: r.metrics.set_index(["repeat", "fold"])["pr_auc"] for k, r in results.items()})

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for (rep, fold), row in pr.iterrows():
    axes[0].plot(range(len(row)), row.values, color="grey", alpha=0.3, lw=1)
sns.stripplot(data=pr.melt(var_name="modèle", value_name="PR-AUC"), x="modèle", y="PR-AUC",
              hue="modèle", palette=COLORS, ax=axes[0], legend=False)
axes[0].set_title("PR-AUC par pli (traits gris : même pli)")

diffs = pd.DataFrame({"xgb − logreg": pr["xgb"] - pr["logreg"],
                      "rf − logreg": pr["rf"] - pr["logreg"],
                      "xgb − rf": pr["xgb"] - pr["rf"]})
sns.boxplot(data=diffs, ax=axes[1], color="lightgrey")
sns.stripplot(data=diffs, ax=axes[1], color="black", size=4)
axes[1].axhline(0, color="red", lw=1)
axes[1].set_title("Différences de PR-AUC appariées (15 plis)")
fig.tight_layout(); save(fig, "pr_auc_plis")

diffs.agg(["mean", "std", "min", "max"]).T.round(3).assign(plis_positifs=(diffs > 0).sum())

# %% [markdown]
# Attention : les 15 plis ne sont pas indépendants (les répétitions réutilisent les mêmes
# données, et les plis d'entraînement se recouvrent à 75 %). L'écart-type ci-dessus
# **sous-estime** l'incertitude ; un test formel demandera le test t corrigé de Nadeau et
# Bengio (piste notée dans CLAUDE.md).

# %% [markdown]
# ## 3. Courbes précision-rappel
#
# On utilise les prédictions « hors pli » de la répétition 0 : chaque transaction du train y
# est prédite exactement une fois, par un modèle qui ne l'a pas vue. On obtient une courbe
# sur les 378 fraudes du train au lieu de ≈ 76 par pli.

# %%
def oof(res: CVResult, repeat: int = 0) -> pd.DataFrame:
    """Prédictions hors pli d'une répétition (une ligne par transaction du train)."""
    return res.predictions.query("repeat == @repeat")

fig, ax = plt.subplots(figsize=(6.5, 5))
for key, res in results.items():
    p = oof(res)
    prec, rec, _ = precision_recall_curve(p["y_true"], p["proba"])
    m = compute_metrics(p["y_true"], p["proba"])
    ax.plot(rec, prec, color=COLORS[key], label=f"{LABELS[key]} (AP = {m['pr_auc']:.3f})")
    ax.scatter(m["recall"], m["precision"], color=COLORS[key], s=60, edgecolor="black", zorder=3)
ax.axhline(y.mean(), color="grey", ls="--", lw=1, label=f"Hasard ({y.mean():.4f})")
ax.set(xlabel="Rappel", ylabel="Précision", xlim=(0, 1), ylim=(0, 1.02),
       title="Courbes PR hors pli (points : seuil 0,5)")
ax.legend(loc="lower left")
save(fig, "courbes_pr")

# %% [markdown]
# ## 4. Le seuil 0,5 est-il adapté ?
#
# On regarde, pour chaque modèle, comment précision, rappel et F1 évoluent avec le seuil.
# Le « meilleur seuil » ci-dessous est choisi **sur les mêmes prédictions hors pli** qu'on
# évalue : c'est donc un seuil *oracle*, optimiste, utile seulement pour mesurer combien on perd
# en gardant 0,5. Le vrai choix du seuil (sur validation, puis appliqué au test) viendra à l'étape 5.

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
rows = []
for ax, (key, res) in zip(axes, results.items()):
    p = oof(res)
    prec, rec, thr = precision_recall_curve(p["y_true"], p["proba"])
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    ax.plot(thr, prec[:-1], label="précision")
    ax.plot(thr, rec[:-1], label="rappel")
    ax.plot(thr, f1[:-1], label="F1", color="black")
    best = np.argmax(f1[:-1])
    ax.axvline(0.5, color="grey", ls="--", lw=1)
    ax.axvline(thr[best], color="red", ls=":", lw=1)
    ax.set(xscale="log", xlabel="Seuil (échelle log)", title=LABELS[key])
    m05 = compute_metrics(p["y_true"], p["proba"], 0.5)
    mbest = compute_metrics(p["y_true"], p["proba"], thr[best])
    rows.append({"modèle": key, "F1 @0,5": m05["f1"], "seuil oracle": thr[best],
                 "F1 @oracle": mbest["f1"], "rappel @0,5": m05["recall"],
                 "rappel @oracle": mbest["recall"], "FP @0,5": m05["fp"], "FP @oracle": mbest["fp"]})
axes[0].set_ylabel("Valeur"); axes[0].legend()
fig.tight_layout(); save(fig, "seuils")
pd.DataFrame(rows).set_index("modèle").round(3)

# %% [markdown]
# ## 5. Distribution des probabilités prédites
#
# Un modèle entraîné sur 0,17 % de fraudes apprend un a priori très faible : la plupart des
# probabilités sont proches de 0, et une fraude « ambiguë » reçoit une probabilité bien
# inférieure à 0,5. C'est ce que le rééquilibrage va modifier (il gonfle l'a priori), d'où
# l'hypothèse du plan : **le rééquilibrage déplace surtout le seuil effectif.**

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
for ax, (key, res) in zip(axes, results.items()):
    p = oof(res)
    logit = np.log10(np.clip(p["proba"], 1e-6, 1 - 1e-6))
    for cls, col, lab in ((0, "#4C72B0", "Légitime"), (1, "#C44E52", "Fraude")):
        ax.hist(logit[p["y_true"] == cls], bins=60, density=True, alpha=0.6, color=col, label=lab)
    ax.axvline(np.log10(0.5), color="black", ls="--", lw=1)
    ax.set(title=LABELS[key], xlabel="log10(probabilité prédite)")
axes[0].set_ylabel("Densité"); axes[0].legend()
fig.tight_layout(); save(fig, "probas")

# %% [markdown]
# ## 6. Les modèles ratent-ils les mêmes fraudes ?
#
# Pour chaque fraude du train, on note si elle est détectée (proba ≥ 0,5, répétition 0) par
# chacun des modèles. Si les fraudes manquées sont en grande partie communes aux trois
# modèles, c'est qu'elles sont **intrinsèquement difficiles** (proches des légitimes dans
# l'espace des variables) et pas seulement mal traitées par un algorithme. C'est la question
# de la typologie (piste prioritaire n° 2), qu'on traitera avec les k plus proches voisins.

# %%
detect = pd.DataFrame({k: oof(r).query("y_true == 1").set_index("index")["proba"] >= 0.5
                       for k, r in results.items()})
profil = detect.apply(lambda r: "+".join(k for k in detect.columns if r[k]) or "aucun", axis=1)
profil.value_counts().rename("nb de fraudes").to_frame().assign(
    part=lambda d: (d["nb de fraudes"] / len(detect)).round(3))

# %% [markdown]
# ## 7. Temps de calcul

# %%
table[["fit_time_s_mean", "fit_time_s_std"]].round(1)

# %% [markdown]
# ## Synthèse
#
# Résultats du 2026-11-30 (15 plis, sans traitement, seuil 0,5) :
#
# | | PR-AUC | ROC-AUC | Précision | Rappel | F1 | Temps / pli |
# |---|---|---|---|---|---|---|
# | Régression logistique | 0,755 ± 0,046 | 0,979 | 0,87 | 0,61 | 0,72 | 1 s |
# | Random Forest | 0,840 ± 0,039 | 0,949 | 0,94 | 0,79 | 0,85 | 8 min |
# | XGBoost | 0,852 ± 0,032 | 0,983 | 0,95 | 0,81 | 0,87 | 14 s |
#
# 1. **Sans aucun traitement, le niveau est déjà élevé** pour les arbres (PR-AUC ≈ 0,85, F1 ≈ 0,86).
#    Les arbres battent la régression logistique sur **les 15 plis** (+0,09 à +0,10 de PR-AUC).
#    XGBoost devance la RF sur 12 plis sur 15, mais de seulement +0,012 en moyenne : écart à confirmer
#    par un test apparié.
# 2. **ROC-AUC et PR-AUC ne classent pas les modèles de la même façon** : la RF a la plus mauvaise
#    ROC-AUC (0,949) mais une PR-AUC proche de celle de XGBoost. Environ 9 % des fraudes ne reçoivent
#    **aucun** vote des arbres (proba = 0, ex aequo avec la masse des légitimes), ce qui pénalise la ROC
#    dans la région des faibles seuils, une région sans intérêt opérationnel. Bonne illustration de
#    Saito et Rehmsmeier (2015) pour le rapport.
# 3. **Le seuil 0,5 coûte surtout à la régression logistique** : F1 0,72 à 0,5 contre 0,78 au seuil
#    oracle ≈ 0,1 (rappel 0,61 → 0,78). Pour les arbres, 0,5 est presque optimal (seuil oracle 0,3 à 0,4,
#    gain de F1 < 0,01). On peut donc s'attendre à ce que le rééquilibrage « aide » nettement la LogReg
#    à seuil fixe, essentiellement en déplaçant son seuil effectif : c'est l'hypothèse à tester.
# 4. **Fraudes difficiles communes** : 69 fraudes sur 378 (18 %) ne sont détectées par aucun modèle, et
#    64 autres seulement par les arbres. Le noyau « raté par tous » est la cible naturelle de la
#    typologie par k plus proches voisins (piste n° 2).
