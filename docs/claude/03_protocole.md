# Pourquoi le protocole est construit ainsi (`src/fraude/benchmark.py`)

## Découpage

- **80/20 stratifié, graine 42, fait une seule fois avant tout rééchantillonnage.** Le test
  (56 746 transactions, 95 fraudes) n'est touché qu'en fin d'étude, par `evaluate_on_test`.
  Tous les choix (stratégie, seuil) se font sur le train par validation croisée. Sinon, le test
  devient un jeu de réglage et sa performance est optimiste.
- **Découpage temporel** (jour 1 → jour 2) en analyse de robustesse seulement : il n'existe qu'un
  seul découpage de ce type, donc aucune mesure de variabilité. Le taux de fraude baisse de 0,19 %
  à 0,14 % au jour 2 : la précision attendue baisse mécaniquement, à ne pas confondre avec une
  dégradation du modèle.

## Validation croisée : 5 plis × 3 répétitions

- 5 plis : chaque pli de validation garde ≈ 76 fraudes. Avec 10 plis, il n'en resterait que ≈ 38 et
  la PR-AUC d'un pli deviendrait très bruitée.
- 3 répétitions : réduisent la part de variance due au découpage, pour un coût × 3. 15 plis = le
  quota de 15 CPU, donc une évaluation complète prend le temps d'un seul pli.
- **Mêmes plis pour toutes les méthodes** (même graine) : on compare les méthodes pli par pli
  (différences appariées). La variabilité « pli facile / pli difficile » s'annule, ce qui détecte des
  écarts bien plus petits que la comparaison des moyennes ± écarts-types.
- Limite : les 15 plis ne sont pas indépendants (entraînements recouvrants à 75 %, répétitions sur
  les mêmes données). L'écart-type empirique sous-estime l'incertitude → pour un test formel, test t
  corrigé de Nadeau et Bengio (2003).

## Pipeline : préparation → sampler → modèle

- `imblearn.pipeline.Pipeline` : le sampler n'agit qu'au `fit`, donc **uniquement sur le pli
  d'entraînement**. Les points synthétiques de SMOTE ne sont jamais construits à partir de la
  validation ou du test (exigence explicite du sujet, partie « Robustesse »).
- La préparation précède le sampler (voir D3 dans `02_decisions.md`).
- `_fit_fold` enchaîne les étapes à la main au lieu d'appeler `Pipeline.fit`, pour connaître la
  taille de l'échantillon réellement vu par le modèle (`n_train_vu`, `n_fraudes_vues`). C'est
  indispensable pour analyser la « perte d'information » du sous-échantillonnage, que demande le sujet.

## Ce qu'on conserve : les probabilités, pas seulement les scores

`CVResult.predictions` garde, pour chaque répétition, la probabilité prédite de chaque transaction
avec son index d'origine. Cela permet, **sans réentraîner** :
- de recalculer toute métrique à n'importe quel seuil (étude du seuil, coûts fondés sur `Amount`) ;
- de tracer des courbes PR hors pli sur les 378 fraudes du train (et non 76 par pli) ;
- de relier chaque fraude à sa catégorie de typologie (sûre, en frontière, rare, isolée) et de voir
  quelles fraudes chaque méthode gagne ou perd (piste prioritaire n° 2).

## `quick_evaluate`

- C'est exactement le pli 0 de la répétition 0 de `evaluate`, donc directement comparable.
- Précision ± 0,05 de PR-AUC : écart observé entre plis avec ≈ 76 fraudes. Un écart plus petit entre
  deux variantes en mode rapide n'est **pas** interprétable.

## Seuil

- Le seuil 0,5 n'a pas de statut particulier : un modèle entraîné à 0,17 % de fraudes produit des
  probabilités calibrées sur cet a priori, donc une fraude ambiguë reçoit souvent moins de 0,5.
- Un seuil choisi sur les mêmes prédictions qu'on évalue (seuil « oracle ») est optimiste : on
  l'utilise seulement pour mesurer ce qu'on perd en gardant 0,5. Le seuil opérationnel se choisit
  sur les prédictions hors pli du train, puis s'applique tel quel au test.
