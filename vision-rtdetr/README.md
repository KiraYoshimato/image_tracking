# 🐝 Projet Vision - Détection et suivi des abeilles 🐝

Ce projet vise à évaluer les capacités de deux modèles de vision (YOLOv8 et RT-DETRv2-L) dans la détection et le suivi d'abeilles.

# 🤖 Partie RT-DETRv2-L 🤖

## Installation

Installer Python 3.14 et suivre [la procédure d’installation](docs/DEPENDANCES.md) pour créer l'environnement.

| Objectif | Point d’entrée | Fichiers nécessaires |
|---|---|---|
| Entraîner le détecteur et inspecter ses prédictions | [Notebook de détection](Projet_Vision_RTDETRv2.ipynb) | Images, annotations train/val, poids officiels RT-DETRv2-L |
| Suivre des abeilles | [Notebook de suivi](notebooks/Suivi_abeilles.ipynb) | Une vidéo et le checkpoint entraîné `weights/best.pth` |
| Explorer le prétraitement | [Notebook de prétraitement](notebooks/Exploration_pretraitements.ipynb) | Un dossier d’images |

## Entraîner et comparer les filtres

Utiliser le [guide de fine-tuning](docs/GUIDE_FINETUNING.md) pour choisir les dossiers et les réglages. `best.pth` est sélectionné sur la mAP@50–95 de validation. `last.pth` contient l’état de la dernière époque.

La [campagne des filtres](docs/COMPARAISON_FILTRES.md) utilise les mêmes partitions, poids initiaux et réglages pour les cinq variantes. Le notebook de détection peut afficher les scores d’une campagne terminée.

## Lancer un suivi en terminal

```powershell
.\.venv\Scripts\python.exe scripts/suivi_abeilles.py --video Dataset/Videos/M01C02_final.mp4 --poids weights/best.pth --duree 8 --sortie resultats/suivi/demo
```

Le script génère une vidéo annotée et un export MOT pour chacun des deux trackers, ainsi qu’un fichier CSV des centres. Le mode par défaut est `tuiles`. Ajouter `--mode image-entiere` pour reproduire l’autre mode d’inférence (Attention : il fonctionne mais sur toutes les boîtes crées, aucunes ne se superposent sur les boîtes de référence), ou omettre `--duree` pour traiter la vidéo jusqu’à la fin. Choisir un nouveau dossier de sortie à chaque essai.
Le fichier [rtdetrv2_abeilles.yml](rtdetrv2_abeilles.yml) permet de charger le checkpoint abeilles sur un autre poste. Pour les expériences locales, le script utilise en priorité le `configuration.yml` placé à côté du checkpoint. On peut choisir explicitement le YAML avec `--configuration`.

### Évaluer le suivi sur le passage pilote

Pour un extrait de `M01C02_final.mp4` démarrant à la première image source, lancer les commandes suivantes. Les deux zones annotées couvrent chacune 12 images.

```powershell
.\.venv\Scripts\python.exe scripts/evaluer_suivi.py resultats/suivi/demo annotations/suivi/gt_pilote_m01.txt --fin 12 --roi 420 875 820 990 --numeros-source --sortie resultats/suivi/evaluation_demarrage
.\.venv\Scripts\python.exe scripts/evaluer_suivi.py resultats/suivi/demo annotations/suivi/gt_rupture_m01.txt --debut 80 --fin 91 --roi 1000 205 1160 300 --numeros-source --sortie resultats/suivi/evaluation_rupture
```

## Fichiers du dépôt

Ajouter les scripts, les notebooks, `annotations/suivi/`, la configuration portable et les fichiers d’installation. Le code de RT-DETR est téléchargé séparément à la révision indiquée dans la procédure. Le `.gitignore` exclut les environnements, les données, les poids et les résultats locaux. Pour partager le checkpoint ou des vidéos, indiquer leur emplacement de téléchargement dans le dépôt de groupe.

Les contrôles des métriques se lancent avec `python -m unittest discover -s tests` depuis un environnement du projet.

## Essais complémentaires : suivi vidéo 

Suivre le [guide d’installation](docs/DEPENDANCES.md), puis placer la vidéo dans `Dataset/Videos/` et le checkpoint entraîné dans `weights/best.pth`. Exécuter les commandes depuis `vision-rtdetr/` et choisir un nouveau dossier de sortie pour chaque essai.

### Suivi sur l’extrait annoté

```powershell
.\.venv\Scripts\python.exe scripts/suivi_abeilles.py --video Dataset/Videos/M01C02_final.mp4 --poids weights/best.pth --configuration rtdetrv2_abeilles.yml --debut 915.345573 --duree 30.417125 --sortie resultats/suivi/extrait_annote
```

La commande traite **913 images consécutives** et génère une vidéo annotée et un export MOT pour chaque tracker. Dans le rapport, les scores de localisation sont calculés sur les **305 images correspondantes** de `continuous_bee_dataset`, à raison d’une image sur trois. Les scores d’identité portent sur **deux abeilles vérifiées sur 20 images annotées**.

### Essai de suivi asynchrone

```powershell
.\.venv\Scripts\python.exe scripts/essai_suivi_temps_reel.py --video Dataset/Videos/M01C02_final.mp4 --poids weights/best.pth --configuration rtdetrv2_abeilles.yml --duree 60 --sortie resultats/suivi/essai_asynchrone
```

L’essai utilise **CUDA et la précision mixte**. RT-DETR traite la dernière image disponible en arrière-plan, et Kalman extrapole les boîtes entre les mises à jour. Le script enregistre les mesures de cadence, les pistes au format MOT et une image d’aperçu. Ajouter `--afficher` pour ouvrir la fenêtre de démonstration. Les mesures de cadence du rapport ont été obtenues sans fenêtre ni encodage vidéo.
