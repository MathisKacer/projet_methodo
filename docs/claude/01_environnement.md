# Environnement : pièges et solutions

## Installation du package `fraude`

- Le code est dans `src/fraude/` (disposition « src »). Il n'est importable qu'**une fois installé** :
  `pip install -e .` depuis la racine du dépôt (le point est obligatoire : c'est le dossier
  courant). Équivalent depuis n'importe où : `pip install -e ~/work/projet_methodo`.
- Mode éditable (`-e`) : le package pointe vers les sources, donc les modifications de
  `src/fraude/*.py` sont visibles sans réinstaller (mais un kernel déjà lancé garde l'ancienne
  version en mémoire : redémarrer le kernel, ou `%load_ext autoreload` / `%autoreload 2`).
- **Chaque service Onyxia est un environnement neuf** : l'installation est perdue quand le service
  est recréé, et elle est propre à chaque membre de l'équipe. À refaire à chaque nouveau service
  (ou à mettre dans le script d'initialisation du service).

### Symptôme `ModuleNotFoundError: No module named 'fraude'` (2026-11-30)

Deux causes successives rencontrées :
1. package non installé dans ce service → `pip install -e .` ;
2. package installé **après** le démarrage du kernel → Python lit la liste des packages
   (fichiers `.pth` de site-packages) seulement au démarrage. Relancer la cellule ne suffit pas :
   **redémarrer le kernel**.

Diagnostic rapide : `python -c "import fraude; print(fraude.__file__)"` dans le terminal. Si ça
marche dans le terminal mais pas dans le notebook, c'est le kernel (pas redémarré, ou autre
interpréteur : comparer `sys.executable`).

## Python et dépendances

- Python **3.14** sur l'image actuelle (`/opt/python/bin/python`), et non 3.13 comme noté au départ.
- Versions au 2026-11-30 : scikit-learn 1.9.1, imbalanced-learn 0.14.2, xgboost 3.4.1.
- `seaborn`, `scipy` (utilisés par l'EDA) et `xgboost` ont été ajoutés aux dépendances de
  `pyproject.toml` le 2026-11-30 : ils étaient présents dans l'image mais pas déclarés.
- LightGBM et CatBoost **ne sont pas installés**.

## Ressources de calcul

- Quota de **15 CPU** (`/sys/fs/cgroup/cpu.max` = 1500000/100000), alors que `nproc` affiche 128
  (cœurs de la machine hôte). Se fier au quota.
- `evaluate` lance 15 plis en parallèle → `n_jobs=1` dans les modèles. Sinon 15 × 128 threads se
  disputent 15 CPU et tout ralentit.
- `quick_evaluate` (1 pli) → `n_jobs=-1` ou `15` dans le modèle.
- Pas de GPU. Mémoire largement suffisante (le jeu tient en ≈ 70 Mo).

## Notebooks

- Format script `# %%` (cellules interactives VS Code), pas de `.ipynb` : diffs git lisibles.
- On peut les exécuter de bout en bout en script : `MPLBACKEND=Agg python notebooks/02_….py`
  (les figures sont enregistrées dans `reports/figures/`, mais rien n'est affiché).
