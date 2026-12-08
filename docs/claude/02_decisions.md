# Journal des décisions méthodologiques

Format : **contexte → options envisagées → choix → raisons → conséquences / à surveiller.**
Une décision remise en cause n'est pas effacée : on ajoute une entrée qui la remplace et on le
signale dans l'ancienne.

---

## D1 — Supprimer les doublons avant le découpage (2026-11-20)

- **Contexte** : 1 081 lignes strictement identiques à une autre, dont 19 fraudes. Aucune paire à
  classes contradictoires.
- **Options** : garder ; supprimer avant le split ; grouper les doublons dans le même pli.
- **Choix** : suppression avant tout découpage (`load_creditcard(drop_duplicates=True)`).
- **Raisons** : une copie en train et l'autre en test = observation déjà vue → performance
  surestimée, surtout pour les fraudes (19 sur 492, soit 4 %). Aucune information perdue puisque
  les copies ont la même classe.
- **Conséquences** : 283 726 transactions, 473 fraudes. Tous les chiffres de modélisation se
  rapportent à cette version, pas aux 492 fraudes de Kaggle.

## D2 — Conserver les valeurs extrêmes (2026-11-20)

- **Contexte** : les variables V ont des queues très lourdes.
- **Choix** : aucune suppression ni écrêtage.
- **Raisons** : 92 % des fraudes ont une valeur extrême sur au moins une des 8 variables les plus
  séparatrices, contre 17 % des légitimes. Le signal est **dans** les extrêmes : les retirer
  supprimerait surtout des fraudes.
- **À surveiller** : sensibilité de la régression logistique et des méthodes à base de distances
  (SMOTE, ENN) à ces extrêmes. Un `RobustScaler` est possible via `make_pipeline(scaler=...)`.

## D3 — log1p(Amount) et standardisation dans le pipeline (2026-11-20)

- **Raisons** : `Amount` très asymétrique ; les variances des V vont de 0,1 à 3,8. La mise à
  l'échelle doit précéder les samplers à base de voisins (SMOTE, ADASYN, ENN, NearMiss), sinon les
  distances sont dominées par quelques variables. Elle est ajustée dans le pipeline, donc sur les
  seuls plis d'entraînement.
- Sans effet sur les arbres (invariants par transformation monotone), mais gardée partout pour que
  tous les modèles aient exactement le même pipeline.

## D4 — Retirer `Time` brut (2026-11-23)

- **Raisons** : compteur de secondes monotone sur 2 jours. En découpage temporel, les valeurs du
  test sont toutes hors de la plage d'entraînement : la variable n'a pas de sens prédictif
  transférable. L'information utile (la nuit, le taux de fraude monte à 1 à 1,5 %) est l'heure,
  disponible via `use_hour=True` (sin/cos, car 23 h et 0 h sont voisines).
- **Mesure** : régression logistique, PR-AUC 0,756 avec l'heure contre 0,755 sans. Pas d'effet pour
  un modèle linéaire, ce qui est attendu (le taux par heure n'est pas monotone en sin/cos seuls).
  **À retester avec les arbres**, qui peuvent exploiter une interaction heure × variables.

## D5 — PR-AUC comme critère principal (plan d'étude)

- **Raisons** : avec 0,17 % de positifs, la ROC-AUC est dominée par les vrais négatifs, très
  nombreux ; elle reste proche de 1 même quand la précision est mauvaise (Saito et Rehmsmeier,
  2015). La PR-AUC (average precision) ne dépend pas du seuil et se concentre sur la classe
  d'intérêt. Les métriques au seuil (F1, F2, rappel, précision) sont rapportées en plus, mais
  elles mélangent qualité du classement et choix du seuil.

## D6 — Hyperparamètres fixés a priori, identiques pour toutes les stratégies (2026-11-30)

- **Contexte** : passage aux premiers modèles (LogReg, RF, XGBoost).
- **Options** : (a) régler chaque couple (modèle, stratégie) par recherche sur grille en CV
  imbriquée ; (b) régler une fois chaque modèle sans traitement puis figer ; (c) valeurs usuelles
  fixées a priori.
- **Choix** : (c), dans `src/fraude/models.py`.
- **Raisons** : l'objet de l'étude est l'effet du **rééquilibrage**, pas la performance maximale.
  Avec (a), une différence entre SMOTE et la pondération pourrait venir du réglage. (b) favoriserait
  la stratégie « sans traitement », sur laquelle on aurait réglé. (c) est neutre, et ces modèles
  sont peu sensibles au réglage dans une plage raisonnable. Coût : (a) multiplierait le temps de
  calcul par 20 à 50.
- **À surveiller** : si une stratégie change beaucoup la taille de l'échantillon (sous-échantillonnage
  à 1:1 → ≈ 600 lignes), des hyperparamètres prévus pour 180 000 lignes (300 arbres de profondeur 6)
  peuvent surapprendre. On le notera comme limite plutôt que de régler au cas par cas.

## D7 — XGBoost plutôt que HistGradientBoosting pour le boosting (2026-11-30)

- **Raisons** : HistGradientBoosting diverge sans `l2_regularization` (constat du 2026-11-2x,
  cf. CLAUDE.md). XGBoost a par défaut `reg_lambda=1` et `min_child_weight=1`, ce dernier portant
  sur la somme des hessiennes p(1−p) d'une feuille, ce qui empêche précisément les feuilles
  presque pures à hessienne quasi nulle. XGBoost a aussi `scale_pos_weight`, utile pour la stratégie
  de pondération, et c'est le modèle le plus cité dans la littérature sur ce jeu.
- Pas d'arrêt précoce : il demanderait de découper un jeu de validation interne à chaque pli,
  ce qui retire des fraudes à l'apprentissage et complique la comparaison.

## D8 — Stratégies d'abord à l'équilibre complet, pondération = « balanced » (2026-11-30)

- **Choix** : `sampling_strategy=1` (autant de fraudes que de légitimes) pour ROS, SMOTE et RUS ;
  `class_weight="balanced"` (LogReg, RF) et `scale_pos_weight = n_légitimes / n_fraudes ≈ 599`
  (XGBoost, calculé sur tout le train : les plis stratifiés ont le même rapport).
- **Raisons** : c'est la version « par défaut » des bibliothèques et celle qu'on trouve dans la plupart
  des notebooks publics ; les quatre stratégies visent alors le même rapport de classes effectif, ce qui
  les rend comparables. Le niveau de rééquilibrage est une expérience séparée.
- SMOTE avec k = 5 (défaut, et valeur de l'article de Chawla et al.).

## D9 — Comparer les stratégies à nombre d'alertes égal (2026-11-30)

- **Contexte** : les métriques au seuil 0,5 font paraître le rééquilibrage catastrophique pour la
  LogReg (F1 0,72 → 0,11), alors que la PR-AUC ne bouge pas.
- **Choix** : pour juger si une stratégie apprend quelque chose de plus, comparer à « sans traitement »
  **au même nombre d'alertes** (ou au même rappel), pas au même seuil. Le seuil 0,5 n'a pas le même sens
  d'un modèle à l'autre dès que l'a priori d'entraînement change.
- **Conséquence pour le rapport** : présenter PR-AUC (classement) et métriques au seuil (décision)
  séparément ; ne jamais conclure sur F1@0,5 seul.
