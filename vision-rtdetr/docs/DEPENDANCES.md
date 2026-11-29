# Installation de RT-DETRv2-L

Les commandes suivantes se lancent dans PowerShell depuis la racine du dossier Vision. Le poste de référence utilise Python 3.14, PyTorch 2.14.1 et torchvision 0.29.1, avec CUDA 13.0.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r ..\requirements.txt

git clone https://github.com/lyuwenyu/RT-DETR.git RT-DETR
git -C RT-DETR checkout df2a96c8c3a098567a1149bf0248da6efe6d495d
git -C RT-DETR apply ../docs/rtdetrv2_compatibilite.patch
```

Le fichier [`requirements.txt`](../../requirements.txt), à la racine du dépôt, regroupe les dépendances des deux parties du projet. Les parties YOLOv8n et RT-DETRv2-L sont incompatibles et demandent chacune leur propre environnement : chaque ligne du fichier est réservée à la version de Python de sa partie, donc un environnement Python 3.14 n'installe que les dépendances de RT-DETRv2-L. Pour une autre plateforme ou un poste CPU, utiliser un couple [PyTorch et torchvision compatible](https://pytorch.org/get-started/locally/) à la place des deux lignes CUDA de la partie RT-DETRv2-L, et adapter l’index en conséquence.

Dans VS Code, installer les extensions Python et Jupyter et sélectionner le Python de `.venv` comme noyau. Pour l’export H.264 des vidéos, installer FFmpeg et l’ajouter au `PATH`. Sans FFmpeg, OpenCV conserve l’export MP4 en MPEG-4.

## Données et poids à récupérer

- **Entraînement** · placer les [poids officiels RT-DETRv2-L](https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetrv2_r50vd_6x_coco_ema.pth) dans `weights/`. Récupérer le jeu d’images et ses annotations auprès de l’équipe. Le [guide d’entraînement](GUIDE_FINETUNING.md) décrit leur arborescence.
- **Inférence** · récupérer auprès de l’équipe le checkpoint d’abeilles `best.pth` et le placer dans `weights/`. Fournir sa propre vidéo ou télécharger celle du projet. Le [YAML portable](../rtdetrv2_abeilles.yml) est fourni dans le code. S’il existe un ancien `configuration.yml` avec des chemins absolus, passer explicitement le YAML portable avec `--configuration` pour le suivi ou `--config` pour les images.

Les fichiers d’origine et les artefacts de calcul sont locaux. Garder le clone `RT-DETR/` au même emplacement que dans la procédure pour que le YAML et les scripts le trouvent.
