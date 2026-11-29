# 🐝 Bee Detection and Tracking in Infrared Hive Videos

Computer vision pipeline that detects and tracks individual honeybees in infrared hive videos. The project has three stages, each evaluated on its own:

| Stage | What we tested | What we kept |
|---|---|---|
| 1. Image preprocessing | Raw images, CLAHE, median, sharpening, sharpening + CLAHE | **Raw images** (no filter improved detection) |
| 2. Object detection | YOLOv8n (CNN) and RT-DETRv2-L (transformer) | **RT-DETRv2-L** (mAP@50-95 = 64.22% on the test set) |
| 3. Multi-object tracking | Greedy IoU and Kalman + Hungarian | **Kalman + Hungarian** |

YOLOv8n is run from the notebook at the root of the repository (Google Colab), and RT-DETRv2-L from the [`vision-rtdetr/`](vision-rtdetr/) folder (local GPU).

> **⚠️ The two parts are not compatible and need two separate environments.** All dependencies are listed in a single [`requirements.txt`](requirements.txt), but the YOLOv8n part uses **Python 3.13** and the RT-DETRv2-L part **Python 3.14**, with different versions of numpy, matplotlib and pillow. Each line of the file is restricted to the Python version of its part, so `pip install -r requirements.txt` installs only the right packages in each environment. Never install both parts in the same environment.

---

## 1. Repository structure

```
image_tracking/
├── README.md                       # This file
├── requirements.txt                # Dependencies of both parts (two incompatible environments)
├── YoloFinal.ipynb                 # YOLOv8n training and test evaluation (Google Colab)
├── Filtre_image.ipynb              # Exploration of the image filters
├── traitementImage.py              # Sharpening + CLAHE filter applied to one image
├── docs/figures/                   # Figures shown in this README (see section 6)
└── vision-rtdetr/                  # RT-DETRv2-L part (detection and tracking)
    ├── README.md                   # Detailed instructions for this part (in French)
    ├── rtdetrv2_abeilles.yml       # Portable configuration of the bee checkpoint
    ├── Projet_Vision_RTDETRv2.ipynb    # Training, filter comparison, predictions
    ├── notebooks/
    │   ├── Exploration_pretraitements.ipynb
    │   └── Suivi_abeilles.ipynb    # Tracking notebook
    ├── scripts/                    # Fine-tuning, evaluation and tracking scripts
    ├── annotations/suivi/          # Identity ground truth used for tracking evaluation
    ├── docs/                       # Installation, fine-tuning guide, filter comparison
    └── tests/                      # Unit tests of the detection metrics
```

Datasets, trained weights and videos are **not stored in the repository** because of their size. They are kept on the team's shared Google Drive (ask the authors for access):

```
Projet_vision/
├── Dataset/            # images.zip, images_clahe.zip, images_median.zip, images_net.zip, images_net_clahe.zip
├── ModeleEntraine/     # YOLOv8n runs: weights/best.pt, results.png, results.csv
└── ResultatsTest/      # YOLOv8n test-set evaluations: curves, confusion matrices, predictions
```

---

## 2. Stage 1 – Image preprocessing

Five variants of the dataset are compared. Each filter is applied to the training **and** evaluation images of its variant.

| Variant | Method |
|---|---|
| Raw | Original infrared images |
| CLAHE | `cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))` |
| Median | OpenCV median filter |
| Sharpening ("net") | Convolution with the kernel `[[0, -1, 0], [-1, 5, -1], [0, -1, 0]]` |
| Sharpening + CLAHE | Sharpening, then CLAHE (see [`traitementImage.py`](traitementImage.py)) |

Other filters (gamma, bilateral, black-hat) were explored in [`Filtre_image.ipynb`](Filtre_image.ipynb) but not kept.

---

## 3. Stage 2 – Object detection

The dataset contains **985 annotated images** of a single class (`bee`): 789 for training, 98 for validation and 98 for testing (80/10/10, alternating selection). Both detectors start from COCO pre-trained weights and use 640 × 640 images.

### 3.1 YOLOv8n (Google Colab)

**Environment.** Developed on Google Colab with Python 3.13, Ultralytics 8.4.207, PyTorch 2.14.1 and a Tesla T4 GPU.

- **Colab (recommended):** upload `Projet_vision/` to `MyDrive/`, open [`YoloFinal.ipynb`](YoloFinal.ipynb) in Colab, select *Runtime > Change runtime type > T4 GPU*, then run the first cells to mount the Drive and install `ultralytics`.
- **Locally,** in a **Python 3.13** environment dedicated to this part:

  ```bash
  py -3.13 -m venv venv-yolo     # Linux/macOS: python3.13 -m venv venv-yolo
  venv-yolo\Scripts\activate     # Linux/macOS: source venv-yolo/bin/activate
  pip install -r requirements.txt
  ```

**Run.**

1. Unzip the dataset variant to test (change the archive name for each filter):

   ```bash
   !unzip "/content/drive/MyDrive/Projet_vision/Dataset/images_median.zip" -d "/content/dataset"
   ```

2. Run the label-renaming cell so that the `.txt` annotation files match the names of the filtered images, and delete the old `.cache` files.

3. Train (10, 30 and 50 epochs were compared):

   ```python
   from ultralytics import YOLO

   model = YOLO("yolov8n.pt")
   model.train(
       data="/content/dataset/images_median/data.yaml",
       epochs=50, imgsz=640, batch=-1, device=0,
       name="modelImagesMedianNew50",
   )
   ```

   The optimizer is chosen automatically by Ultralytics (`optimizer=auto`, which selected AdamW with lr = 0.002), and the seed is the default one (0).

4. Evaluate on the test set:

   ```python
   model.val(data="/content/dataset/images_median/data.yaml", split="test", conf=0.5)  # confusion matrix at conf 0.5
   model.val(data="/content/dataset/images_median/data.yaml", split="test")            # mAP@50 and mAP@50-95
   ```

**Results location.** Training runs are copied from `/content/runs/detect/` to `Projet_vision/ModeleEntraine/<run>/` (`weights/best.pt`, `weights/last.pt`, `results.png`, `results.csv`), and test evaluations to `Projet_vision/ResultatsTest/<run>/` (precision, recall, F1 and PR curves, confusion matrices, annotated predictions).

### 3.2 RT-DETRv2-L (local GPU)

RT-DETRv2-L comes from the official repository [lyuwenyu/RT-DETR](https://github.com/lyuwenyu/RT-DETR) (`rtdetrv2_pytorch`). It is fine-tuned on 640 × 640 tiles of the images.

**Environment.** Python 3.14, PyTorch 2.14.1 and torchvision 0.29.1 with CUDA 13.0 (dedicated GPU of a personal computer). From `vision-rtdetr/`, in PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r ..\requirements.txt

git clone https://github.com/lyuwenyu/RT-DETR.git RT-DETR
git -C RT-DETR checkout df2a96c8c3a098567a1149bf0248da6efe6d495d
git -C RT-DETR apply ../docs/rtdetrv2_compatibilite.patch
```

Then place the [official RT-DETRv2-L weights](https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetrv2_r50vd_6x_coco_ema.pth) in `vision-rtdetr/weights/`. The full procedure (CPU, FFmpeg, VS Code) is in [`docs/DEPENDANCES.md`](vision-rtdetr/docs/DEPENDANCES.md).

**Run.**

- **Training and filter comparison:** [`Projet_Vision_RTDETRv2.ipynb`](vision-rtdetr/Projet_Vision_RTDETRv2.ipynb), or in a terminal:

  ```powershell
  .\.venv\Scripts\python.exe scripts/lancer_comparaison.py --campagne resultats/comparaison_filtres/nouvelle_campagne
  ```

  The five variants use the same settings: 50 epochs, batch 4, AdamW (lr = 1e-4, 1e-5 for the backbone), seed 0, mixed precision. `best.pth` is the checkpoint with the best validation mAP@50-95. Details: [`docs/GUIDE_FINETUNING.md`](vision-rtdetr/docs/GUIDE_FINETUNING.md) and [`docs/COMPARAISON_FILTRES.md`](vision-rtdetr/docs/COMPARAISON_FILTRES.md).

- **Metric tests:** `python -m unittest discover -s tests`

**Results location.** `vision-rtdetr/resultats/comparaison_filtres/<campaign>/<variant>/`: `best.pth`, `last.pth`, learning curves, and for validation and test: `metriques.json`, `matrice_confusion.png`, per-image IoU and annotated predictions.

---

## 4. Stage 3 – Multi-object tracking

Tracking uses the **RT-DETRv2-L checkpoint trained on raw images** (`vision-rtdetr/weights/best.pth`). Each video frame is cut into overlapping 640 × 640 tiles (the format used for fine-tuning); detections with a confidence of at least 0.50 are kept, then merged by non-maximum suppression at IoU 0.50. Both trackers receive exactly the same detections:

- **Greedy IoU:** each box is linked to the box of the previous frame that overlaps it most.
- **Kalman + Hungarian:** a Kalman filter predicts the motion of each bee, and the Hungarian algorithm assigns the detections.

Both use a minimum association IoU of 0.25. Commands are run from `vision-rtdetr/`, with the video in `Dataset/Videos/`.

**Tracking on the annotated excerpt** (913 consecutive frames; annotated video and MOT export for each tracker). The localisation scores are computed on the 305 corresponding frames of `continuous_bee_dataset` (one frame in three):

```powershell
.\.venv\Scripts\python.exe scripts/suivi_abeilles.py --video Dataset/Videos/M01C02_final.mp4 --poids weights/best.pth --configuration rtdetrv2_abeilles.yml --debut 915.345573 --duree 30.417125 --sortie resultats/suivi/extrait_annote
```

**Identity evaluation** (HOTA, DetA, AssA, MOTA, IDF1, IDSW) on the start of the video, with the two annotated zones of `annotations/suivi/` (12 frames each):

```powershell
.\.venv\Scripts\python.exe scripts/suivi_abeilles.py --video Dataset/Videos/M01C02_final.mp4 --poids weights/best.pth --duree 8 --sortie resultats/suivi/demo
.\.venv\Scripts\python.exe scripts/evaluer_suivi.py resultats/suivi/demo annotations/suivi/gt_pilote_m01.txt --fin 12 --roi 420 875 820 990 --numeros-source --sortie resultats/suivi/evaluation_demarrage
.\.venv\Scripts\python.exe scripts/evaluer_suivi.py resultats/suivi/demo annotations/suivi/gt_rupture_m01.txt --debut 80 --fin 91 --roi 1000 205 1160 300 --numeros-source --sortie resultats/suivi/evaluation_rupture
```

**Real-time test** (RT-DETR processes the latest available frame in the background and Kalman extrapolates the boxes in between; uses CUDA and mixed precision):

```powershell
.\.venv\Scripts\python.exe essai_suivi_temps_reel.py --video Dataset/Videos/M01C02_final.mp4 --poids weights/best.pth --configuration rtdetrv2_abeilles.yml --duree 60 --sortie resultats/suivi/essai_asynchrone
```

The tracking notebook [`notebooks/Suivi_abeilles.ipynb`](vision-rtdetr/notebooks/Suivi_abeilles.ipynb) does the same interactively. All options are described in [`vision-rtdetr/README.md`](vision-rtdetr/README.md).

**Results location.** `vision-rtdetr/resultats/suivi/<output>/`: annotated video and MOT file for each tracker, CSV of the bee centres, evaluation metrics.

---

## 5. Main results

**Detection (test set, confidence threshold 0.5)**

| Model (raw images) | Precision | Recall | F1 | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|---:|
| YOLOv8n, 50 epochs | 95.5% | 81.8% | 88.1% | 91.63% | 62.92% |
| RT-DETRv2-L, epoch 42 | 89.58% | 88.38% | 88.97% | 92.85% | **64.22%** |

**Tracking (annotated excerpt of ~30 s, 26,891 reference boxes, IoU 0.50)**

| Output | Precision | Recall | F1 |
|---|---:|---:|---:|
| RT-DETRv2-L alone | 83.66% | 92.19% | 87.72% |
| Greedy IoU | 84.02% | 91.77% | 87.72% |
| Kalman + Hungarian | 84.03% | 91.77% | 87.73% |

**Identity tracking (2 bees over 20 annotated frames)**

| Tracker | HOTA | DetA | AssA | IDF1 | MOTA |
|---|---:|---:|---:|---:|---:|
| Greedy IoU | 73.97% | 74.44% | 73.69% | 95.00% | 92.50% |
| Kalman + Hungarian | 73.97% | 74.44% | 73.69% | 95.00% | 92.50% |

The two trackers obtain identical scores on this small subset, which is not enough to separate them. Kalman + Hungarian is kept because its motion prediction handles occlusions better and makes real-time extrapolation possible.

Real time is not reached yet: on an RTX 5070 Ti, the detector processes about 3.5 frames per second, against 30 for the video.

---

## 6. Results in images

All figures are in [`docs/figures/`](docs/figures/).

### Image preprocessing

Preliminary tests of candidate filters on a full frame, and the sharpening + CLAHE combination that was kept for the experiments:

![Comparison of candidate filters](docs/figures/filters_comparison.jpg)

<p align="center"><img src="docs/figures/sharpening_clahe.jpg" alt="Sharpening + CLAHE" width="70%"></p>

### Detection

Predictions on test tiles of raw images: YOLOv8n (blue boxes, top) and RT-DETRv2-L (red boxes, bottom).

![Detection examples](docs/figures/detection_examples.jpg)

Confusion matrices on the test set (confidence threshold 0.5) and YOLOv8n training curves on raw images (50 epochs):

![Confusion matrices](docs/figures/confusion_matrices.png)

![YOLOv8n training curves](docs/figures/yolo_training_curves.png)

RT-DETRv2-L training curves on raw images (the dashed line marks the selected checkpoint, epoch 42):

![RT-DETRv2-L training curves](docs/figures/rtdetr_training_curves.png)

RT-DETRv2-L mAP by filter on the validation and test sets (raw images come first):

<p align="center"><img src="docs/figures/rtdetr_map_by_filter.png" alt="RT-DETR mAP by filter" width="55%"></p>

### Tracking

Detection results on the annotated video excerpt, before and after tracking:

![Tracking detection results](docs/figures/tracking_detection_results.png)

Output frames of the two trackers, with bounding boxes, identity labels and trajectory trails:

| Greedy IoU (frame 73) | Kalman + Hungarian (frame 41) |
|---|---|
| ![Greedy IoU](docs/figures/tracking_greedy_iou.jpg) | ![Kalman + Hungarian](docs/figures/tracking_kalman_hungarian.jpg) |

**Failure cases** (Kalman + Hungarian; each panel shows the tracker's frame number):

1. *Fast motion* (frames 162, 178, 185, 208): bee 117 moves quickly to the left, is lost and becomes 280, recovers identity 117, then becomes 303.

   ![Failure: fast motion](docs/figures/failure_fast_motion.jpg)

2. *Contact with other bees* (frames 105, 136, 166, 197): bee 5 walks against a group of bees, new overlapping tracks 252 and 268 appear, and the bee continues as 252.

   ![Failure: contact with other bees](docs/figures/failure_contact.jpg)

3. *Duplicate tracks* (frames 197, 227, 258, 288): one bee carries two tracks (4 and 106); when it moves, short-lived tracks 329 and 332 appear and only identity 4 remains.

   ![Failure: duplicate tracks](docs/figures/failure_duplicate_tracks.jpg)

These errors mostly come from missed or duplicated detections, which affect both trackers in the same way.

---

## Authors

Bhamanan Kathirkamanathan, Sophia Chariou Fenu, Sarah Almecija, Kévin Hang
