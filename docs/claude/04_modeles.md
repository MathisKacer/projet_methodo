# Modèles : choix, réglages et pistes

Les modèles de base sont définis une seule fois dans `src/fraude/models.py` (voir D6 dans
`02_decisions.md` pour la raison des réglages figés).

## Modèles retenus (2026-11-30)

| Modèle | Réglage | Rôle dans l'étude |
|---|---|---|
| Régression logistique | L2, C = 1, `max_iter=2000` | Référence linéaire et interprétable. La plus sensible au rééquilibrage : sans `class_weight`, l'intercept absorbe l'a priori de 0,17 %. |
| Random Forest | 200 arbres complets, `max_features="sqrt"` | Bagging. Probabilités = fractions de votes, peu calibrées et « granulaires ». Le sous-échantillonnage aléatoire se marie naturellement avec le bagging (cf. Balanced RF plus bas). |
| XGBoost | 300 arbres, profondeur 6, pas 0,05, subsample et colsample 0,8, `hist` | Boosting, attendu comme le plus performant. `scale_pos_weight` = sa forme native de pondération. |

Pondération des classes, pour la suite : `class_weight="balanced"` (LogReg, RF) et
`scale_pos_weight = n_légitimes / n_fraudes ≈ 600` (XGBoost). Les deux sont équivalents en principe
(chaque fraude pèse comme ≈ 600 légitimes dans la perte).

## Modèles envisagés pour la suite, et pourquoi

Classés par intérêt **pour la question de l'étude** (comprendre le rééquilibrage), pas par score.

1. **Ensembles qui rééquilibrent en interne** (imbalanced-learn) : `BalancedRandomForestClassifier`,
   `EasyEnsembleClassifier`, `BalancedBaggingClassifier`, `RUSBoostClassifier`.
   Ils répondent à la principale objection au sous-échantillonnage (la perte d'information) : chaque
   arbre voit un sous-échantillon différent des légitimes, donc l'ensemble en voit la totalité.
   La comparaison « RandomUnderSampler + RF » contre « Balanced RF » isole cet effet. **Très pertinent.**
2. **k plus proches voisins** : SMOTE, ADASYN, ENN et la typologie (piste n° 2) reposent tous sur les
   k-NN dans l'espace standardisé. Un classifieur k-NN donne la performance de cette géométrie seule et
   aide à interpréter pourquoi SMOTE aide ou non. Coûteux en prédiction (≈ 45 000 points × 180 000) mais
   faisable sur 15 CPU.
3. **Détection d'anomalies non supervisée** (`IsolationForest`, éventuellement `LocalOutlierFactor`) :
   apprise sans les étiquettes, donc insensible par construction au déséquilibre. Sert de point de
   comparaison : que vaut-on sans utiliser les labels ? Et ses scores peuvent caractériser les fraudes
   « isolées » de la typologie.
4. **Régression logistique avec heure ou interactions** (ou un petit `MLPClassifier`) : pour savoir si
   l'écart LogReg / arbres vient de la non-linéarité. Priorité basse.
5. **LightGBM, CatBoost** : redondants avec XGBoost pour cette étude ; non installés. À éviter sauf
   besoin précis.

Plus tard, pour l'étape seuil et coûts : `CalibratedClassifierCV` (calibration isotone ou sigmoïde)
et la correction analytique des probabilités après sous-échantillonnage (Dal Pozzolo et al., 2015) :
p = β p_s / (β p_s − p_s + 1), avec β le taux de sous-échantillonnage des légitimes.

## Pénalité L2 de la LogReg et rééchantillonnage (noté le 2026-12-10, non testé)

C = 1 est le défaut de scikit-learn, pas un choix optimisé. La pénalité est fixe alors que la perte est
une somme sur les lignes : à C égal, elle pèse ≈ 2 fois moins avec ROS/SMOTE (≈ 362 600 lignes) et
≈ 300 fois plus avec RUS (≈ 600 lignes). Hypothèse : une partie de la chute de PR-AUC de LogReg + RUS
(−0,15) vient de cette sur-régularisation. Test rapide possible : `quick_evaluate` avec C ∈ {1, 100}
et pénalité L1, en référence et en RUS. Explication rédigée dans la note d'étape (fin de 2.3).
