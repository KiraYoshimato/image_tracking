# Entrainement et predictions avec RT-DETRv2-L

Le notebook principal est le parcours conseille. Pour travailler en terminal,
executer les commandes depuis la racine du projet, avec le Python de `.venv`.

## Entrainer sur les images originales

```powershell
.\.venv\Scripts\python.exe scripts\finetuning_rtdetrv2.py `
  --modele .\weights\rtdetrv2_r50vd_6x_coco_ema.pth `
  --images-train .\Dataset\bee_dataset_tiled\images\train `
  --annotations-train .\Dataset\bee_dataset_tiled\labels\train `
  --images-val .\Dataset\bee_dataset_tiled\images\val `
  --annotations-val .\Dataset\bee_dataset_tiled\labels\val `
  --epochs 50 --batch 4 --device cuda:0 --amp `
  --sortie .\resultats\original_nouvelle_experience
```

Ajouter `--preparer-seulement` pour verifier les donnees sans lancer l'apprentissage.
Pour un essai technique : `--epochs 1 --limite-train 4 --limite-val 2` et une sortie
distincte. Sur CPU, remplacer `--device cuda:0 --amp` par `--device cpu`.
Le script refuse d'ecraser une sortie contenant best.pth ou last.pth.

Le modele initial doit etre un checkpoint RT-DETRv2-L .pth officiel ou produit
par ce projet. Les checkpoints Ultralytics .pt ne sont pas compatibles.
Les annotations peuvent etre un dossier de rectangles YOLO ou un JSON COCO avec
une seule categorie d'identifiant 0. Les polygones ne sont pas interpretes comme
des rectangles. Les images restent dans leurs dossiers, sans duplication.

## Reglages et interpretation

50 epoques est un budget de depart, pas un optimum garanti. Observer la mAP@50:95
et le rappel sur validation ; retenir best.pth meme si la derniere epoque est moins
bonne. Une progression encore nette peut justifier une experience plus longue.
Le test ne sert pas a choisir les reglages. Il n'y a pas d'arret anticipe automatique.

Reglages initiaux : 640 pixels, batch 4, AdamW lr=1e-4, backbone lr=1e-5,
warmup court, EMA et AMP. La precision mixte permet souvent de reduire la memoire
et d'accelerer les calculs. Si VRAM insuffisante : batch 2. Comparer ensuite les
variantes avec les memes parametres, partitions et poids initiaux.

Le suivi normal occupe trois lignes actualisees : epoque/progression, lots/loss/lr/ETA,
puis mAP de validation/rappel/meilleure mAP. Le lr est celui du premier groupe
(backbone). Le rappel est le rappel COCO moyen maxDets=100. L'ETA concerne la phase
actuelle, sans la sauvegarde ni les epoques futures. Le journal complet est dans
entrainement_detaille.log. `--affichage detaille` affiche directement le moteur.

## Images filtrees

Remplacer les deux dossiers images et ajouter le suffixe correspondant ; conserver
labels/train et labels/val. Les filtres ne doivent pas changer la geometrie.

| Variante | Train | Validation | Suffixe |
|---|---|---|---|
| Original | images/train | images/val | aucun |
| CLAHE | images_clahe/entrainement | images_clahe/valid | _clahe |
| Median | images_median/entrainement | images_median/valid | _median |
| Nettete | images_net/entrainement | images_net/valid | _nettete |
| Nettete + CLAHE | images_net_clahe/entrainement | images_net_clahe/valid | _nettete_clahe |

Les chemins du tableau sont relatifs a Dataset/bee_dataset_tiled.
Exemple : ajouter `--suffixe-images _clahe` pour les images CLAHE.
L'absence de doublons binaires ne prouve pas une separation par video source.
Verifier cette separation avant les experiences finales.

## Resultats et predictions

Chaque experience conserve best.pth, last.pth, configuration.yml, protocole.json,
les JSON COCO et log.txt. Les champs test_coco_eval_bbox du journal designent ici
la VALIDATION. Le nombre de lignes d'epoques du journal indique l'avancement reel.

```powershell
.\.venv\Scripts\python.exe scripts\analyser_images.py `
  .\Dataset\bee_dataset_tiled\images\val `
  --modele .\resultats\finetuning_original_50\best.pth `
  --conf 0.4 --limite 5 --sortie .\resultats\predictions_original
```

La configuration est lue a cote du checkpoint ; fournir `--config chemin.yml`
pour un autre emplacement. Le seuil 0.4 est un point de depart a ajuster sur val.
Les sorties sont les images annotees et detections.csv. Le suivi des identites
et l’export MOT sont décrits dans le [README](../../README.md).
