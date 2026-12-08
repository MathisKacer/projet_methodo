# %% [markdown]
# # 03 — Les stratégies de rééquilibrage : ce qu'elles font, et ce qu'elles changent
#
# Le sujet impose au minimum cinq conditions, comparées dans le même protocole :
#
# | Stratégie | Principe | Ce qui change physiquement | Risque principal |
# |---|---|---|---|
# | **Sans traitement** | référence | rien | le modèle apprend l'a priori de 0,17 % : probabilités de fraude faibles |
# | **Pondération des classes** | chaque erreur sur une fraude coûte ≈ 600 fois plus cher dans la fonction de perte | rien dans les données : seulement la perte | surestimation des probabilités |
# | **Sur-échantillonnage aléatoire** (ROS) | on **duplique** des fraudes tirées au hasard jusqu'à en avoir autant que de légitimes | ≈ 180 000 fraudes, mais seulement ≈ 300 distinctes | surapprentissage : le modèle revoit ≈ 600 fois chaque fraude |
# | **SMOTE** | on crée des fraudes **synthétiques** sur les segments reliant une fraude à l'une de ses 5 plus proches voisines frauduleuses | ≈ 180 000 fraudes, dont la quasi-totalité inventées | points synthétiques dans des zones légitimes (fraudes éparses, bruit) |
# | **Sous-échantillonnage aléatoire** (RUS) | on **jette** des légitimes au hasard jusqu'à en garder autant que de fraudes | ≈ 300 légitimes gardés sur 180 000 (99,8 % jetés) | perte d'information : la frontière est apprise sur très peu de points |
#
# Dans tous les cas, le rééchantillonnage est fait **dans le pipeline**, après la standardisation,
# et seulement sur le pli d'entraînement : la validation garde la distribution réelle (0,17 %).
#
# Plan :
# 1. **Voir** ce que chaque stratégie fait à l'échantillon d'entraînement (sur un pli, en 2D).
# 2. **Zoom sur SMOTE** : comment un point synthétique est construit.
# 3. **Une intuition clé** : pondérer ou rééquilibrer revient surtout à **décaler les probabilités**,
#    donc à déplacer le seuil.
# 4. **Le benchmark** : 3 modèles × 5 stratégies, même protocole que le notebook 02.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import NearestNeighbors

from fraude.benchmark import (SEED, CVResult, compute_metrics, evaluate, format_summary,
                              load_split, make_pipeline, make_preprocessor, paired_test,
                              quick_evaluate, summarize)
from fraude.data import PROJECT_ROOT
from fraude.strategies import LABELS as STRAT_LABELS
from fraude.strategies import STRATEGIES, build, imbalance_ratio

FIG_DIR = PROJECT_ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
MODEL_LABELS = {"logreg": "Régression logistique", "rf": "Random Forest", "xgb": "XGBoost"}
STRAT_COLORS = dict(zip(STRATEGIES, ["#4C4C4C", "#8172B3", "#DD8452", "#C44E52", "#55A868"]))

def save(fig, name):
    fig.savefig(FIG_DIR / f"strat_{name}.png", dpi=150, bbox_inches="tight")

split = load_split()
X, y = split.X_train, split.y_train
W = imbalance_ratio(y)
print(f"Train : {len(y):,} transactions, {int(y.sum())} fraudes, {W:.0f} légitimes par fraude")

# %% [markdown]
# ## 1. Ce que chaque stratégie fait à l'échantillon d'entraînement
#
# On prend le pli d'entraînement n° 0 de la validation croisée (≈ 181 600 transactions, 302 fraudes),
# on le standardise, puis on applique chaque sampler **dans l'espace complet à 29 variables**.
# On regarde le résultat projeté sur les deux variables les plus séparatrices de l'EDA (V14 et V10).

# %%
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=SEED)
tr, va = next(cv.split(X, y))
prep = make_preprocessor()
Xt = prep.fit_transform(X.iloc[tr])
yt = y.iloc[tr].to_numpy()
names = list(prep.get_feature_names_out())
i14, i10 = names.index("V14"), names.index("V10")

echantillons = {}
for s in STRATEGIES:
    _, sampler = build("logreg", s, y)
    if sampler is None:
        Xr, yr = Xt, yt
    else:
        Xr, yr = sampler.fit_resample(Xt, yt)
    echantillons[s] = (Xr, yr)

n_fraudes_orig = int(yt.sum())
tableau = pd.DataFrame({
    s: {"légitimes": int((yr == 0).sum()), "fraudes": int((yr == 1).sum()),
        "fraudes distinctes": len(np.unique(Xr[yr == 1], axis=0)),
        "dont inventées (synthétiques)": int((yr == 1).sum()) - n_fraudes_orig if s == "smote" else 0,
        "poids d'une fraude": round(W, 0) if s == "poids" else 1,
        "taille totale": len(yr)}
    for s, (Xr, yr) in echantillons.items()}).T
tableau.index = [STRAT_LABELS[s] for s in tableau.index]
tableau

# %% [markdown]
# À lire :
# - **ROS** : autant de fraudes que de légitimes, mais toujours les mêmes ≈ 300 fraudes distinctes,
#   chacune répétée ≈ 600 fois. Aucune information nouvelle.
# - **SMOTE** : les ≈ 181 000 fraudes sont toutes distinctes, mais 99,8 % d'entre elles sont inventées.
# - **RUS** : l'échantillon passe de 181 000 à ≈ 600 lignes. Les fraudes sont toutes gardées.
# - **Pondération** : l'échantillon est identique à « sans traitement » ; seule la perte change.
#   Pour une régression logistique, pondérer une fraude par 600 revient, en espérance, à la dupliquer
#   600 fois, comme ROS (mais sans le hasard du tirage).
#
# ### Visualisation en 2D, avec la frontière d'une régression logistique à deux variables
#
# Pour voir l'effet sur un modèle, on ajuste sur chaque échantillon une régression logistique
# **sur V14 et V10 seulement**, et on trace sa frontière de décision au seuil 0,5 (trait plein).
# Le trait gris pointillé est la frontière « sans traitement ». Les légitimes sont sous-échantillonnés
# pour l'affichage seulement (4 000 points).

# %%
rng = np.random.default_rng(SEED)

def frontiere_2d(Xr, yr, class_weight=None):
    lr = LogisticRegression(max_iter=1000, class_weight=class_weight).fit(Xr[:, [i14, i10]], yr)
    (a, b), c = lr.coef_[0], lr.intercept_[0]
    return lambda x: -(c + a * x) / b

ref_line = frontiere_2d(Xt, yt)
xs = np.linspace(-21, 6, 200)

fig, axes = plt.subplots(1, 5, figsize=(24, 5), sharex=True, sharey=True)
for ax, s in zip(axes, STRATEGIES):
    Xr, yr = echantillons[s]
    leg = np.flatnonzero(yr == 0)
    leg = rng.choice(leg, size=min(4000, len(leg)), replace=False)
    ax.scatter(Xr[leg, i14], Xr[leg, i10], s=4, alpha=0.3, color="#4C72B0", label="légitime")
    fr = np.flatnonzero(yr == 1)
    if s == "smote":  # imblearn place les points synthétiques après les originaux
        synth = fr[n_fraudes_orig:]
        synth = rng.choice(synth, size=3000, replace=False)
        ax.scatter(Xr[synth, i14], Xr[synth, i10], s=4, alpha=0.3, color="#F0A030", label="fraude synthétique")
        fr = fr[:n_fraudes_orig]
    size = 40 if s == "poids" else 10
    ax.scatter(Xr[fr, i14], Xr[fr, i10], s=size, color="#C44E52", edgecolor="black", lw=0.3,
               label="fraude" + (" (poids × 600)" if s == "poids" else "")
               + (" (chacune × 600)" if s == "ros" else ""))
    line = frontiere_2d(Xr, yr, "balanced" if s == "poids" else None)
    ax.plot(xs, ref_line(xs), color="grey", ls="--", lw=1.5)
    ax.plot(xs, line(xs), color="black", lw=2)
    ax.set(title=STRAT_LABELS[s], xlabel="V14 (standardisée)", xlim=(-21, 6), ylim=(-24, 8))
    ax.legend(loc="lower right", fontsize=8, markerscale=2)
axes[0].set_ylabel("V10 (standardisée)")
fig.suptitle("Échantillon d'entraînement après chaque stratégie (pli 0) et frontière à 0,5 "
             "d'une régression logistique sur (V14, V10)", y=1.02)
fig.tight_layout(); save(fig, "illustration_2d")

# %% [markdown]
# Ce que montre la figure :
# - **Sans traitement**, la frontière est collée aux fraudes : le modèle ne déclare « fraude » que
#   lorsqu'il en est quasi sûr, car se tromper sur un légitime coûte autant que rater une fraude et
#   les légitimes sont 600 fois plus nombreux.
# - Avec **pondération, ROS, SMOTE ou RUS**, la frontière se déplace vers les légitimes, presque
#   **parallèlement** à elle-même : la direction (quelles variables comptent) change peu, c'est
#   surtout la position (l'intercept) qui change. On détecte plus de fraudes, au prix de plus de
#   fausses alertes.
# - **SMOTE** remplit l'enveloppe des fraudes, y compris entre l'amas principal et les fraudes
#   éparses situées au milieu des légitimes : c'est là qu'il peut créer des fraudes « invraisemblables ».
# - **RUS** : les légitimes restants sont si peu nombreux que la frontière dépend fortement du tirage.

# %% [markdown]
# ## 2. Zoom sur SMOTE : construction d'un point synthétique
#
# Pour une fraude $x$ : (1) on cherche ses $k = 5$ plus proches voisines **parmi les fraudes**
# (distance euclidienne dans l'espace standardisé à 29 dimensions) ; (2) on en tire une, $x_{nn}$ ;
# (3) on crée $x_{new} = x + u\,(x_{nn} - x)$ avec $u \sim \mathcal{U}(0, 1)$, c'est-à-dire un point
# au hasard sur le segment. On répète jusqu'à atteindre le nombre de fraudes voulu.
#
# Conséquence : SMOTE ne regarde **jamais les légitimes**. Si une fraude est isolée au milieu de
# légitimes, ses « voisines » frauduleuses peuvent être loin, et le segment traverse une zone légitime.
# (ADASYN et Borderline-SMOTE tiennent compte des légitimes ; ce sera une extension.)

# %%
F = Xt[yt == 1]
nn = NearestNeighbors(n_neighbors=6).fit(F)
dist, idx = nn.kneighbors(F)
# une fraude « dans l'amas » (voisines proches) et une fraude « isolée » (voisines lointaines)
typiques = {"fraude dans l'amas": int(np.argmin(dist[:, 1:].mean(1))),
            "fraude éparse": int(np.argsort(dist[:, 1:].mean(1))[-5])}

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
leg = rng.choice(np.flatnonzero(yt == 0), 6000, replace=False)
for ax, (titre, i) in zip(axes, typiques.items()):
    ax.scatter(Xt[leg, i14], Xt[leg, i10], s=4, alpha=0.25, color="#4C72B0", label="légitime")
    ax.scatter(F[:, i14], F[:, i10], s=10, color="#C44E52", alpha=0.4, label="fraude")
    x0 = F[i]
    for j in idx[i, 1:]:
        xn = F[j]
        ax.plot([x0[i14], xn[i14]], [x0[i10], xn[i10]], color="black", lw=0.8, ls=":")
        for u in rng.uniform(0, 1, 3):
            xnew = x0 + u * (xn - x0)
            ax.scatter(xnew[i14], xnew[i10], s=40, marker="x", color="#F0A030", lw=2)
    ax.scatter(*x0[[i14, i10]], s=150, color="#C44E52", edgecolor="black", lw=2, zorder=5,
               label="fraude de départ")
    ax.scatter([], [], marker="x", color="#F0A030", label="points synthétiques")
    ax.set(title=f"{titre} : distance moyenne aux 5 voisines = {dist[i, 1:].mean():.1f}",
           xlabel="V14 (standardisée)", ylabel="V10 (standardisée)")
    if titre == "fraude dans l'amas":  # voisines très proches : on zoome
        ax.set(xlim=(x0[i14] - 1.5, x0[i14] + 1.5), ylim=(x0[i10] - 1.5, x0[i10] + 1.5),
               title=ax.get_title() + " (zoom)")
    ax.legend(loc="lower right", fontsize=8)
fig.tight_layout(); save(fig, "smote_zoom")

# %% [markdown]
# Attention à la lecture : les segments vivent en 29 dimensions, on n'en voit que l'ombre sur
# (V14, V10). Deux points proches sur la figure peuvent être loin dans l'espace complet.

# %% [markdown]
# ## 3. Rééquilibrer, c'est surtout déplacer le seuil
#
# Intuition théorique : pour une régression logistique, multiplier le poids des fraudes par $w$
# (ou les dupliquer $w$ fois) multiplie la **cote** prédite $p/(1-p)$ par environ $w$ :
#
# $$\operatorname{logit}(p_{\text{pondéré}}) \approx \operatorname{logit}(p_{\text{sans}}) + \log w .$$
#
# Le modèle pondéré au seuil 0,5 serait alors le modèle sans traitement à un seuil bien plus bas.
# Si c'est vrai, le rééquilibrage ne rend pas le modèle meilleur pour **classer** les transactions
# (PR-AUC inchangée) : il choisit seulement un autre seuil. On le vérifie sur le pli 0, pour la
# régression logistique (rapide).

# %%
preds = {}
for s in STRATEGIES:
    model, sampler = build("logreg", s, y)
    preds[s] = quick_evaluate(make_pipeline(model, sampler), X, y).predictions["proba"].to_numpy()
y_va = y.iloc[va].to_numpy()

def logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))

fig, axes = plt.subplots(1, 4, figsize=(20, 4.8), sharex=True, sharey=True)
lignes = []
for ax, s in zip(axes, STRATEGIES[1:]):
    a, b = logit(preds["sans"]), logit(preds[s])
    pente, origine = np.polyfit(a, b, 1)
    ax.scatter(a[y_va == 0], b[y_va == 0], s=2, alpha=0.2, color="#4C72B0", label="légitime")
    ax.scatter(a[y_va == 1], b[y_va == 1], s=12, color="#C44E52", label="fraude")
    xx = np.linspace(-20, 15, 2)
    ax.plot(xx, xx, color="grey", ls="--", lw=1, label="y = x (aucun effet)")
    ax.plot(xx, xx + np.log(W), color="black", lw=1, label=f"y = x + log({W:.0f}) (théorie)")
    ax.plot(xx, origine + pente * xx, color="#DD8452", lw=1.5, label=f"ajustement (pente {pente:.2f})")
    ax.set(title=STRAT_LABELS[s], xlabel="logit(p) sans traitement", xlim=(-20, 15), ylim=(-20, 20))
    ax.legend(loc="upper left", fontsize=8, markerscale=3)
    lignes.append({"stratégie": STRAT_LABELS[s], "décalage médian du logit": np.median(b - a),
                   "pente": pente, "PR-AUC": compute_metrics(y_va, preds[s])["pr_auc"]})
axes[0].set_ylabel("logit(p) avec la stratégie")
fig.tight_layout(); save(fig, "decalage_logit")

pd.DataFrame(lignes).set_index("stratégie").assign(
    **{"log(w) théorique": np.log(W), "PR-AUC sans traitement": compute_metrics(y_va, preds["sans"])["pr_auc"]}
).round(3)

# %% [markdown]
# La théorie est approximative : le décalage observé (≈ 4,8) est plus faible que $\log w ≈ 6,4$, et
# la pente est > 1 (les scores des fraudes évidentes montent davantage). La pénalité L2 et le fait
# que le modèle n'est pas « vrai » expliquent l'écart. Mais pour la décision, seul compte **l'ordre
# des transactions en haut du classement** : la PR-AUC est la même.
#
# Test décisif : à **nombre d'alertes égal**, la stratégie fait-elle mieux que le modèle sans
# traitement ? Pour chaque stratégie, on compte les alertes qu'elle lève au seuil 0,5, puis on
# règle le seuil du modèle sans traitement pour lever exactement autant d'alertes.

# %%
comparaison = []
for s in STRATEGIES[1:]:
    k = int((preds[s] >= 0.5).sum())
    seuil_sans = np.sort(preds["sans"])[::-1][k - 1]
    ms = compute_metrics(y_va, preds[s], 0.5)
    m0 = compute_metrics(y_va, preds["sans"], seuil_sans)
    comparaison.append({"stratégie": STRAT_LABELS[s], "alertes": k,
                        "fraudes détectées (stratégie @0,5)": ms["tp"],
                        "fraudes détectées (sans traitement, même nb d'alertes)": m0["tp"],
                        "seuil équivalent sans traitement": seuil_sans})
pd.DataFrame(comparaison).set_index("stratégie").round(4)

# %% [markdown]
# Lecture : si les deux colonnes « fraudes détectées » sont presque égales, la stratégie n'a rien
# appris de plus que le modèle sans traitement : elle a seulement choisi un seuil beaucoup plus bas
# (ici ≈ 0,002 au lieu de 0,5), qui donne beaucoup de rappel et énormément de fausses alertes.
# Le même résultat s'obtient sans rien rééquilibrer, en baissant le seuil.

# %% [markdown]
# ## 4. Benchmark : 3 modèles × 5 stratégies
#
# Même protocole que le notebook 02 (5 plis × 3 répétitions, mêmes plis), hyperparamètres figés,
# équilibre complet (`sampling_strategy = 1`). La condition « sans traitement » reprend les résultats
# du notebook 02 (`ref_<modèle>`).
#
# Durée : quelques minutes pour la LogReg et XGBoost. La Random Forest est longue : ≈ 8 min pour
# « pondération », ≈ 15 à 20 min chacune pour ROS et SMOTE (échantillon deux fois plus grand),
# quelques secondes pour RUS. Les résultats sont sauvegardés et rechargés ensuite.

# %%
RECALCULER = False
MODELES = ["logreg", "xgb", "rf"]  # RF en dernier : la plus longue

def nom(m, s):
    return f"ref_{m}" if s == "sans" else f"{m}_{s}"

results = {}
for m in MODELES:
    for s in STRATEGIES:
        name = nom(m, s)
        try:
            if RECALCULER and s != "sans":
                raise FileNotFoundError
            results[(m, s)] = CVResult.load(name)
        except FileNotFoundError:
            model, sampler = build(m, s, y)
            print(f"→ {name}")
            results[(m, s)] = evaluate(make_pipeline(model, sampler), X, y, name=name)

table = summarize({f"{m} | {s}": r for (m, s), r in results.items()})
format_summary(table)

# %% [markdown]
# ### 4.1 Vue d'ensemble : classement (PR-AUC) contre décision au seuil 0,5 (F1, rappel, précision)

# %%
def grille(metric):
    return pd.DataFrame({s: {MODEL_LABELS[m]: results[(m, s)].metrics[metric].mean() for m in MODELES}
                         for s in STRATEGIES}).rename(columns=STRAT_LABELS)

fig, axes = plt.subplots(1, 4, figsize=(24, 3.8))
for ax, (metric, titre) in zip(axes, [("pr_auc", "PR-AUC (indépendante du seuil)"),
                                      ("f1", "F1 au seuil 0,5"), ("recall", "Rappel au seuil 0,5"),
                                      ("precision", "Précision au seuil 0,5")]):
    sns.heatmap(grille(metric), annot=True, fmt=".2f", cmap="viridis", vmin=0, vmax=1, ax=ax, cbar=False)
    ax.set_title(titre); ax.tick_params(axis="x", rotation=30)
    for lab in ax.get_xticklabels():
        lab.set_horizontalalignment("right")
fig.tight_layout(); save(fig, "grille")

# %% [markdown]
# ### 4.2 Chaque stratégie comparée à « sans traitement » (différences appariées, test corrigé)
#
# `diff_moy` : écart moyen de la métrique sur les 15 plis (stratégie − sans traitement) ;
# `plis_a_gagne` : nombre de plis où la stratégie fait mieux ; `p_value` : test t corrigé de
# Nadeau et Bengio (les 15 plis n'étant pas indépendants, le test t classique serait trop optimiste).

# %%
tests = []
for m in MODELES:
    for s in STRATEGIES[1:]:
        for metric in ["pr_auc", "f1", "recall", "precision"]:
            t = paired_test(results[(m, s)], results[(m, "sans")], metric)
            tests.append({"modèle": m, "stratégie": s, "métrique": metric, **t})
tests = pd.DataFrame(tests)
tests.pivot_table(index=["modèle", "stratégie"], columns="métrique",
                  values=["diff_moy", "p_value"]).round(3)

# %% [markdown]
# ### 4.3 Courbes précision-rappel hors pli (répétition 0)
#
# Les points marquent le seuil 0,5. Si une stratégie ne fait que déplacer le seuil, sa courbe se
# superpose à celle de « sans traitement » et seul le point se déplace **le long** de la courbe.

# %%
fig, axes = plt.subplots(1, 3, figsize=(19, 5.5), sharey=True)
for ax, m in zip(axes, MODELES):
    for s in STRATEGIES:
        p = results[(m, s)].predictions.query("repeat == 0")
        prec, rec, _ = precision_recall_curve(p["y_true"], p["proba"])
        mt = compute_metrics(p["y_true"], p["proba"])
        ax.plot(rec, prec, color=STRAT_COLORS[s], lw=1.5,
                label=f"{STRAT_LABELS[s]} (AP {mt['pr_auc']:.3f})")
        ax.scatter(mt["recall"], mt["precision"], color=STRAT_COLORS[s], s=70, edgecolor="black", zorder=3)
    ax.set(title=MODEL_LABELS[m], xlabel="Rappel", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="lower left", fontsize=8)
axes[0].set_ylabel("Précision")
fig.tight_layout(); save(fig, "courbes_pr")

# %% [markdown]
# ### 4.4 Et si on choisissait le seuil au lieu de garder 0,5 ?
#
# Pour chaque couple, on calcule le F1 au **meilleur seuil** sur les prédictions hors pli (seuil
# oracle, optimiste, mais identique pour toutes les stratégies). Si les écarts entre stratégies
# fondent une fois le seuil choisi, c'est que leur effet principal était le déplacement du seuil.

# %%
rows = []
for (m, s), r in results.items():
    p = r.predictions.query("repeat == 0")
    prec, rec, thr = precision_recall_curve(p["y_true"], p["proba"])
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    b = int(np.argmax(f1[:-1]))
    rows.append({"modèle": m, "stratégie": STRAT_LABELS[s], "F1 @0,5": compute_metrics(p["y_true"], p["proba"])["f1"],
                 "F1 @seuil oracle": f1[b], "seuil oracle": thr[b]})
oracle = pd.DataFrame(rows).set_index(["modèle", "stratégie"])
oracle.round(3)

# %% [markdown]
# ### 4.5 Ce que le modèle a réellement vu, et ce que ça coûte

# %%
pd.DataFrame({f"{m} | {s}": {"lignes vues": r.metrics["n_train_vu"].mean(),
                             "fraudes vues": r.metrics["n_fraudes_vues"].mean(),
                             "temps / pli (s)": r.metrics["fit_time_s"].mean()}
              for (m, s), r in results.items()}).T.round(0)

# %% [markdown]
# ## Synthèse
#
# Résultats du 2026-11-30 (5 plis × 3 répétitions, équilibre complet, seuil 0,5).
# PR-AUC moyenne ; entre parenthèses, l'écart apparié à « sans traitement » quand il est significatif
# (test corrigé de Nadeau et Bengio, p < 0,05) :
#
# | | Sans | Pondération | ROS | SMOTE | RUS |
# |---|---|---|---|---|---|
# | Régression logistique | 0,755 | 0,740 | 0,740 | 0,742 | **0,605** (−0,15, 0/15 plis) |
# | XGBoost | 0,852 | 0,854 | 0,854 | 0,840 | **0,728** (−0,12, 0/15) |
# | Random Forest | 0,840 | 0,842 | 0,842 | 0,841 | **0,737** (−0,10, 0/15) |
#
# F1 au seuil 0,5 :
#
# | | Sans | Pondération | ROS | SMOTE | RUS |
# |---|---|---|---|---|---|
# | Régression logistique | 0,72 | 0,11 | 0,11 | 0,10 | 0,08 |
# | XGBoost | 0,87 | 0,86 | 0,85 | 0,73 | 0,09 |
# | Random Forest | 0,85 | 0,86 | 0,85 | 0,84 | 0,11 |
#
# 1. **Aucune stratégie n'améliore la capacité de classement (PR-AUC).** Pondération, ROS et SMOTE
#    sont indiscernables de « sans traitement » pour les trois modèles. Le sous-échantillonnage
#    aléatoire la **dégrade** nettement et sur tous les plis : garder ≈ 300 légitimes sur 181 000 fait
#    perdre l'information sur la forme de la classe légitime (perte d'information annoncée par le sujet,
#    ici mesurée).
# 2. **Leur effet principal est de déplacer le seuil effectif.** Section 3 : à nombre d'alertes égal,
#    la régression logistique pondérée détecte autant de fraudes (67) que la régression sans traitement
#    réglée au seuil 0,002 (66). Le rééquilibrage ne fait que choisir, implicitement, un seuil très bas.
# 3. **Ce seuil implicite est très mauvais pour la régression logistique** : rappel 0,91 mais précision
#    0,06, soit ≈ 17 fausses alertes par fraude détectée. Juger le rééquilibrage au seuil 0,5 conduirait
#    à conclure qu'il « détruit » le modèle, alors qu'il en change seulement le point de fonctionnement.
# 4. **Les arbres sont peu sensibles** à la pondération et à ROS : leurs probabilités sont déjà proches
#    de 0 ou de 1 pour la plupart des transactions, donc un changement d'a priori déplace peu de
#    transactions autour de 0,5. SMOTE dégrade la précision de XGBoost (0,95 → 0,64) : le boosting
#    s'ajuste aux fraudes synthétiques placées dans les zones légitimes (cf. zoom SMOTE, fraudes éparses).
# 5. **Coût** : ROS et SMOTE doublent la taille de l'échantillon (RF SMOTE : 14 min par pli contre 8),
#    sans gain. La pondération est gratuite (et accélère même la RF : 3 min par pli).
#
# Conclusion provisoire : sur ce jeu et avec ces modèles, **le rééquilibrage n'est pas utile pour mieux
# classer ; la vraie question est le choix du seuil**, à traiter explicitement (étape 5). Limites : un
# seul niveau de rééquilibrage (1:1) ; des hyperparamètres non réglés pour les échantillons de RUS ;
# le F1 au seuil oracle est optimiste. Prochaines étapes : effet de `sampling_strategy` (0,01 → 1),
# seuil choisi hors échantillon, typologie des fraudes gagnées et perdues par chaque stratégie.
