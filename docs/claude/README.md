# Notes de raisonnement pour les sessions Claude Code

`CLAUDE.md` (à la racine) dit **quoi** : l'état du projet, les règles, les fonctions. Il est chargé
automatiquement à chaque session et doit rester court.

Ce dossier dit **pourquoi** : les raisonnements derrière les choix, les options écartées, les
pièges rencontrés et les questions ouvertes. Il sert à ce qu'une nouvelle session (ou un membre
de l'équipe) ne refasse pas un raisonnement déjà fait, et ne revienne pas sur une décision
sans connaître ses raisons.

| Fichier | Contenu |
|---|---|
| [01_environnement.md](01_environnement.md) | Onyxia, installation, kernel, CPU : pièges et solutions |
| [02_decisions.md](02_decisions.md) | Journal des décisions méthodologiques : contexte, options, choix, raisons |
| [03_protocole.md](03_protocole.md) | Pourquoi le protocole de benchmark est construit ainsi |
| [04_modeles.md](04_modeles.md) | Choix des modèles et des hyperparamètres, modèles envisagés pour la suite |
| [05_journal.md](05_journal.md) | Journal des sessions : ce qui a été fait, résultats, questions ouvertes |

## Règles d'usage (pour Claude)

- **En début de session** : lire `05_journal.md` (dernière entrée) pour reprendre le fil, puis le
  fichier thématique utile à la tâche.
- **Avant de modifier un choix méthodologique** : vérifier dans `02_decisions.md` s'il a déjà été
  tranché, et pourquoi. Si on le remet en cause, ajouter une nouvelle entrée qui remplace
  l'ancienne (ne pas effacer l'historique).
- **En fin de session** (ou après un résultat notable) : ajouter une entrée datée à `05_journal.md`
  et, si un choix a été fait, une entrée à `02_decisions.md`. Reporter dans `CLAUDE.md` seulement
  la conclusion en une ligne.
- Distinguer ce qui est **mesuré** (chiffre, avec le protocole qui l'a produit) de ce qui est une
  **hypothèse** ou une **interprétation**.
- Les entrées antérieures au 2026-11-30 ont été reconstituées à partir de `CLAUDE.md` et du code :
  le raisonnement exact de l'époque n'était pas consigné ailleurs.
