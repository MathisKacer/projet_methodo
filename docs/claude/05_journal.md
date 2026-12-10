# Journal des sessions

Entrées les plus récentes en haut. Pour chaque session : ce qui a été fait, les résultats
(avec le protocole qui les a produits), les questions ouvertes, la prochaine étape.

---

## 2026-11-30 (suite) — Les cinq stratégies minimales : illustration et benchmark

**Fait**
- `src/fraude/strategies.py` : `build(modèle, stratégie, y_train)` → (modèle, sampler) pour
  sans / poids / ros / smote / rus (`sampling_strategy=1` par défaut).
- `benchmark.paired_test(a, b, metric)` : test t apparié corrigé de Nadeau et Bengio.
- `notebooks/03_strategies.py` : illustrations (échantillon après chaque stratégie en 2D avec la
  frontière d'une LogReg sur V14 et V10 ; construction des points SMOTE ; décalage des logits),
  puis benchmark 3 modèles × 5 stratégies. Résultats `data/results/{logreg,xgb,rf}_{poids,ros,smote,rus}/`,
  figures `reports/figures/strat_*.png`. Durée totale ≈ 45 min, dont RF SMOTE 14 min et RF ROS 7 min.

**Résultats** (PR-AUC moyenne sur 15 plis ; F1 au seuil 0,5)

| | sans | poids | ros | smote | rus |
|---|---|---|---|---|---|
| LogReg PR-AUC | 0,755 | 0,740 | 0,740 | 0,742 | 0,605 |
| XGB PR-AUC | 0,852 | 0,854 | 0,854 | 0,840 | 0,728 |
| RF PR-AUC | 0,840 | 0,842 | 0,842 | 0,841 | 0,737 |
| LogReg F1@0,5 | 0,72 | 0,11 | 0,11 | 0,10 | 0,08 |
| XGB F1@0,5 | 0,87 | 0,86 | 0,85 | 0,73 | 0,09 |
| RF F1@0,5 | 0,85 | 0,86 | 0,85 | 0,84 | 0,11 |

- Test corrigé contre « sans » : seule RUS est significative (p < 0,02, perd sur 15/15 plis pour les
  trois modèles). Tous les autres écarts de PR-AUC : p > 0,24.
- LogReg, pli 0 : pondération au seuil 0,5 → 67 fraudes détectées pour 1 213 alertes ; sans traitement
  réglé pour lever autant d'alertes (seuil 0,0023) → 66. **Le rééquilibrage = un seuil implicite.**
- Décalage des logits LogReg : médiane ≈ +4,8 (et non log 600 ≈ 6,4), pente ≈ 1,5. La théorie
  « logit + log w » n'est qu'approximative (pénalité L2, modèle mal spécifié).
- F1 au seuil oracle (hors pli, optimiste) : LogReg pondérée 0,81 contre 0,78 sans traitement, mais à
  un seuil de ≈ 0,9999 : probabilités devenues ininterprétables. À revérifier avec un seuil choisi
  hors échantillon.
- RF pondérée : 3 min par pli contre 8 sans traitement (arbres probablement moins profonds : à vérifier).

**Interprétation**
- Confirme l'hypothèse du plan : le rééquilibrage déplace le seuil effectif et ne change pas le
  classement ; RUS est la seule stratégie qui modifie le classement, en mal (perte d'information).
- SMOTE nuit à la précision de XGBoost : fraudes synthétiques dans des zones légitimes (segments entre
  fraudes éparses). À relier à la typologie (les fraudes « rares » / « isolées » sont celles qui
  génèrent ces segments).

**Questions ouvertes / prochaine étape**
- Effet de `sampling_strategy` (0,01 → 1) : un rééquilibrage partiel (ex. 0,1) garde-t-il plus
  d'information pour RUS ?
- Étape seuil : choisir le seuil sur les prédictions hors pli puis comparer les stratégies **à seuil
  optimisé** (protocole à définir : seuil choisi sur la répétition 0, appliqué aux autres ?).
- Typologie k-NN des fraudes, puis rappel par catégorie et par stratégie.

---

## 2026-11-30 — Environnement, dossier de notes, modèles de référence

**Fait**
- Résolu `ModuleNotFoundError: fraude` (package non installé, puis kernel non redémarré) : voir
  `01_environnement.md`.
- Créé ce dossier `docs/claude/` (raisonnements reconstitués à partir de `CLAUDE.md` pour les
  sessions antérieures).
- `src/fraude/models.py` : `make_logreg`, `make_rf`, `make_xgb`, réglages figés (D6, D7).
- `pyproject.toml` : ajout de `seaborn`, `scipy`, `xgboost`.
- `notebooks/02_modeles_reference.py` : CV complète des trois modèles sans traitement. Résultats dans
  `data/results/ref_{logreg,rf,xgb}/`, figures `reports/figures/ref_*.png`.

**Résultats** (5 plis × 3 répétitions sur le train, seuil 0,5)

| | PR-AUC | ROC-AUC | F1 | Rappel | Temps / pli |
|---|---|---|---|---|---|
| LogReg | 0,755 ± 0,046 | 0,979 | 0,72 | 0,61 | 1 s |
| RF (200 arbres) | 0,840 ± 0,039 | 0,949 | 0,85 | 0,79 | 484 s |
| XGBoost | 0,852 ± 0,032 | 0,983 | 0,87 | 0,81 | 14 s |

- Différences appariées de PR-AUC : XGB − LR +0,097 (15/15 plis), RF − LR +0,085 (15/15),
  XGB − RF +0,012 (12/15 ; pas encore testé formellement).
- RF : ≈ 9 % des fraudes ont une proba de 0 → ROC-AUC la plus basse alors que la PR-AUC est bonne.
- Seuil oracle (hors pli, répétition 0, optimiste) : LogReg 0,11 (F1 0,72 → 0,78), RF 0,43,
  XGB 0,31 (gains < 0,01). **Le seuil 0,5 pénalise surtout la LogReg.**
- Fraudes du train détectées à 0,5 : 228/378 par les trois, 69 par aucun, 64 par les arbres seulement.

**Interprétation / hypothèses**
- La marge du rééquilibrage sur le *classement* (PR-AUC) des arbres est probablement faible ; l'effet
  attendu porte sur le seuil effectif, surtout pour la LogReg.
- Les 69 fraudes ratées par tous sont probablement les catégories « rare » / « isolée » de la
  typologie : à vérifier avec les k-NN.

**Coût** : la RF domine le temps de calcul (8 min par évaluation complète). Pour la grille
stratégies × modèles, prévoir ≈ 8 min par stratégie pour la RF, et plus avec le sur-échantillonnage
(l'échantillon grossit). Option si besoin : 100 arbres (à valider en mode rapide).

**Prochaine étape**
- Étape 3 du plan : les 3 modèles × {class_weight / scale_pos_weight, RandomOverSampler, SMOTE,
  RandomUnderSampler}, puis effet de `sampling_strategy`.
- Outils à ajouter : test apparié de Nadeau et Bengio ; typologie k-NN des fraudes du train.
- Retester `use_hour=True` avec XGBoost (D4).

## 2026-12-10 — Note d'étape Quarto (`notebooks/note_etape.qmd`)

- Rendu réparé (`quarto render notebooks/note_etape.qmd`) : mélange `df` / `df_clean` (KeyError `hour`),
  chemin de l'image t-SNE, en-tête YAML (fr, toc, `embed-resources`, `echo: false`).
- Parties 2 à 5 ajoutées (protocole, modèles de référence, 5 stratégies, bilan). **Aucun réentraînement** :
  tout vient de `CVResult.load` (15 résultats de `data/results/`) et des figures `strat_*.png` déjà produites.
  Rendu complet ≈ 1 min.
- Chiffres nouveaux, calculés sur les prédictions hors pli de la répétition 0 (378 fraudes) :
  à nombre d'alertes égal (≈ 6 000), LogReg pondérée 343 fraudes contre 335 pour LogReg sans traitement
  au seuil 0,0022 ; pour les arbres, « sans » fait jeu égal ou mieux de 1 à 5 fraudes.
  F1 au seuil oracle : LogReg rééquilibrée 0,81 contre 0,78 sans traitement (seuil oracle ≈ 1 : fragile).
