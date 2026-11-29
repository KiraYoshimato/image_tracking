"""Suivi des abeilles avec RT-DETRv2-L, par tuiles ou en image entière."""
import argparse
from collections import deque
import csv
from contextlib import ExitStack
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from analyser_images import ROOT, REPO, configuration_inference

METHODES = ('iou_glouton', 'kalman_hongrois')
POIDS_PUBLIE = ROOT / 'weights/best.pth'
POIDS_LOCAL = ROOT / 'resultats/comparaison_filtres/filtres_50ep_seed0_autonome/original/best.pth'
POIDS = POIDS_PUBLIE if POIDS_PUBLIE.is_file() or not POIDS_LOCAL.is_file() else POIDS_LOCAL


def iou(a, b):
    a, b = np.asarray(a).reshape(-1, 4), np.asarray(b).reshape(-1, 4)
    inter = np.maximum(np.minimum(a[:, None, 2:], b[None, :, 2:]) -
                       np.maximum(a[:, None, :2], b[None, :, :2]), 0).prod(axis=2)
    union = (a[:, 2:] - a[:, :2]).prod(axis=1)[:, None] + (b[:, 2:] - b[:, :2]).prod(axis=1) - inter
    return np.divide(inter, union, out=np.zeros_like(inter, dtype=float), where=union > 0)


def centre(box):
    return (box[:2] + box[2:]) / 2


def association(similarite, minimum, glouton=False):
    if not similarite.size:
        return []
    scores = np.where(similarite >= minimum, similarite, 0.0)
    if glouton:
        couples = []
        while scores.max() > 0:
            i, j = np.unravel_index(scores.argmax(), scores.shape)
            couples.append((i, j))
            scores[i, :] = scores[:, j] = 0
        return couples
    lignes, colonnes = linear_sum_assignment(scores, maximize=True)
    return [(i, j) for i, j in zip(lignes, colonnes) if scores[i, j] > 0]


def mesure(box):
    return np.r_[centre(box), box[2:] - box[:2]].astype(np.float32)


def kalman(box):
    filtre = cv2.KalmanFilter(8, 4)
    filtre.transitionMatrix = np.eye(8, dtype=np.float32)
    filtre.transitionMatrix[:4, 4:] = np.eye(4, dtype=np.float32)
    filtre.measurementMatrix = np.eye(4, 8, dtype=np.float32)
    filtre.processNoiseCov = np.diag([2, 2, 1, 1, 1, 1, .5, .5]).astype(np.float32)
    filtre.measurementNoiseCov = np.eye(4, dtype=np.float32) * 9
    filtre.errorCovPost = np.diag([9, 9, 9, 9, 100, 100, 25, 25]).astype(np.float32)
    filtre.statePost = np.r_[mesure(box), np.zeros(4, np.float32)].reshape(8, 1)
    return filtre


@dataclass
class Piste:
    identifiant: int
    box: np.ndarray
    score: float
    derniere: int
    historique: deque
    filtre: object = None
    observations: int = 1


@dataclass
class Tracker:
    methode: str
    retention: int
    longueur_trace: int
    seuil_iou: float
    pistes: list = field(default_factory=list)
    compteur: int = 0

    def update(self, image, boxes, scores):
        self.pistes = [p for p in self.pistes if image - p.derniere - 1 <= self.retention]
        predites = []
        for p in self.pistes:
            if p.filtre is None:
                predites.append(p.box)
            else:
                etat = p.filtre.predict().ravel()
                demi = np.maximum(etat[2:4], 2) / 2
                predites.append(np.r_[etat[:2] - demi, etat[:2] + demi])
        couples = association(iou(predites, boxes), self.seuil_iou, self.methode == 'iou_glouton')
        prises = set()
        for i, j in couples:
            p = self.pistes[i]
            if p.filtre is not None:
                p.filtre.correct(mesure(boxes[j]).reshape(4, 1))
            p.box, p.score, p.derniere = boxes[j], scores[j], image
            p.observations += 1
            p.historique.append((image, centre(p.box)))
            prises.add(j)
        for j, box in enumerate(boxes):
            if j in prises:
                continue
            self.compteur += 1
            historique = deque([(image, centre(box))], maxlen=self.longueur_trace)
            filtre = kalman(box) if self.methode == 'kalman_hongrois' else None
            self.pistes.append(Piste(self.compteur, box, scores[j], image, historique, filtre))
        return [p for p in self.pistes if p.derniere == image and p.observations >= 2]


def positions(taille, tuile, recouvrement):
    derniere = max(0, taille - tuile)
    nombre = math.ceil(derniere / (tuile - recouvrement)) + 1
    return np.linspace(0, derniere, nombre, dtype=int)


class Detecteur:
    def __init__(self, poids, configuration, appareil, taille_batch, mode='tuiles'):
        import torch
        import torchvision
        sys.path.insert(0, str(REPO))
        from src.core import YAMLConfig

        self.torch, self.torchvision = torch, torchvision
        self.appareil = ('cuda:0' if torch.cuda.is_available() else 'cpu') if appareil == 'auto' else appareil
        self.taille_batch = taille_batch
        self.mode = mode
        torch.set_num_threads(4)
        cfg = YAMLConfig(str(configuration))
        modele = cfg.model
        checkpoint = torch.load(poids, map_location='cpu', weights_only=False)
        modele.load_state_dict(checkpoint['ema']['module'] if 'ema' in checkpoint else checkpoint['model'])
        if mode == 'image-entiere':
            # Les repères spatiaux dépendent de la résolution de chaque image.
            modele.encoder.eval_spatial_size = None
            modele.decoder.eval_spatial_size = None
        self.modele = modele.deploy().eval().to(self.appareil)
        self.post = cfg.postprocessor.deploy().to(self.appareil)

    def __call__(self, frame, confiance, recouvrement, seuil_nms):
        if self.mode == 'image-entiere':
            return self.image_entiere(frame, confiance, seuil_nms)

        torch = self.torch
        h, w = frame.shape[:2]
        tw, th = min(640, w), min(640, h)
        origines = [(x, y) for y in positions(h, 640, recouvrement) for x in positions(w, 640, recouvrement)]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boites, scores = [], []
        with torch.inference_mode():
            for i in range(0, len(origines), self.taille_batch):
                lot = origines[i:i + self.taille_batch]
                images = [cv2.resize(rgb[y:y+th, x:x+tw], (640, 640)) for x, y in lot]
                entrees = torch.from_numpy(np.stack(images)).to(self.appareil).permute(0, 3, 1, 2).float().div_(255)
                tailles = torch.tensor([[tw, th]] * len(lot), device=self.appareil)
                labels, boxes, conf = self.post(self.modele(entrees), tailles)
                offsets = torch.tensor([[x, y, x, y] for x, y in lot], device=self.appareil)
                garde = (labels == 0) & (conf >= confiance)
                boites.append((boxes + offsets[:, None, :])[garde]); scores.append(conf[garde])
            boxes, conf = torch.cat(boites), torch.cat(scores)
            return self.filtrer_boites(boxes, conf, w, h, seuil_nms)

    def image_entiere(self, frame, confiance, seuil_nms):
        torch = self.torch
        h, w = frame.shape[:2]
        # Les cartes de caractéristiques s'alignent sur une grille de pas 32.
        # Le remplissage à droite et en bas préserve l'échelle des abeilles.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        entree = cv2.copyMakeBorder(rgb, 0, (-h) % 32, 0, (-w) % 32, cv2.BORDER_CONSTANT)
        hauteur, largeur = entree.shape[:2]
        with torch.inference_mode():
            tenseur = torch.from_numpy(entree).to(self.appareil).permute(2, 0, 1)
            tenseur = tenseur.unsqueeze(0).float().div_(255)
            tailles = torch.tensor([[largeur, hauteur]], device=self.appareil)
            labels, boxes, scores = self.post(self.modele(tenseur), tailles)
            garde = (labels[0] == 0) & (scores[0] >= confiance)
            boxes, scores = boxes[0, garde], scores[0, garde]
            return self.filtrer_boites(boxes, scores, w, h, seuil_nms)

    def filtrer_boites(self, boxes, scores, largeur, hauteur, seuil_nms):
        boxes[:, 0::2].clamp_(0, largeur)
        boxes[:, 1::2].clamp_(0, hauteur)
        valides = (boxes[:, 2:] > boxes[:, :2]).all(dim=1)
        boxes, scores = boxes[valides], scores[valides]
        garde = self.torchvision.ops.nms(boxes, scores, seuil_nms)
        return boxes[garde].cpu().numpy(), scores[garde].cpu().numpy()


def dessiner(frame, pistes, methode, numero, boites=True):
    sortie = frame.copy()
    for p in pistes:
        # Une couleur stable par identifiant et un centre issu de la boîte observée.
        hsv = np.uint8([[[int((p.identifiant * 67) % 180), 200, 255]]])
        couleur = tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])
        xy = lambda a: tuple(np.rint(a).astype(int))
        for (t0, a), (t1, b) in zip(p.historique, list(p.historique)[1:]):
            if t1 == t0 + 1:
                cv2.line(sortie, xy(a), xy(b), couleur, 2, cv2.LINE_AA)
        x1, y1, x2, y2 = np.rint(p.box).astype(int)
        if boites:
            cv2.rectangle(sortie, (x1, y1), (x2, y2), couleur, 1, cv2.LINE_AA)
        point = xy(centre(p.box))
        cv2.circle(sortie, point, 5, (20, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(sortie, point, 3, couleur, -1, cv2.LINE_AA)
        for color, epaisseur in [((10, 10, 10), 3), (couleur, 1)]:
            cv2.putText(sortie, str(p.identifiant), (x1, max(16, y1-3)), cv2.FONT_HERSHEY_SIMPLEX,
                        .46, color, epaisseur, cv2.LINE_AA)
    cv2.rectangle(sortie, (0, 0), (520, 33), (18, 25, 36), -1)
    cv2.putText(sortie, f'{methode} | image {numero} | {len(pistes)} pistes visibles', (10, 23),
                cv2.FONT_HERSHEY_SIMPLEX, .62, (255, 255, 255), 1, cv2.LINE_AA)
    return sortie


def encoder_video(temp, finale):
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        temp.replace(finale)
        return 'mp4v'
    subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-i', str(temp), '-an',
                    '-c:v', 'libx264', '-preset', 'fast', '-crf', '20', '-pix_fmt', 'yuv420p',
                    '-movflags', '+faststart', str(finale)], check=True)
    temp.unlink()
    return 'h264'


def sauver_image(chemin, image):
    ok, buffer = cv2.imencode(chemin.suffix, image)
    if not ok:
        raise RuntimeError(f'Échec de l’encodage : {chemin}')
    chemin.write_bytes(buffer.tobytes())


def suivre(a):
    if a.sortie.exists():
        raise FileExistsError(f'Choisir un nouveau dossier de sortie : {a.sortie}')
    cap = cv2.VideoCapture(str(a.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not math.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError(f'Vidéo illisible : {a.video}')
    debut = round(a.debut * fps)
    max_frames = max(1, round(a.duree * fps)) if a.duree else None
    trackers = {m: Tracker(m, a.retention, a.trace, a.iou) for m in METHODES}
    cap.set(cv2.CAP_PROP_POS_FRAMES, debut)
    frame_no = 0
    temps_detection = 0.0
    temps_association = dict.fromkeys(METHODES, 0.0)
    totaux = dict.fromkeys(METHODES, 0)
    ids = {m: set() for m in METHODES}
    temporaires = {m: a.sortie / f'{m}.intermediaire.mp4' for m in METHODES}
    writers = {}
    with ExitStack() as ressources:
        ressources.callback(cap.release)
        detecteur = Detecteur(a.poids, a.configuration, a.appareil, a.batch, a.mode)
        start = time.perf_counter()
        a.sortie.mkdir(parents=True, exist_ok=False)
        fichiers = {m: ressources.enter_context((a.sortie / f'{m}_mot.txt').open('w', encoding='utf-8')) for m in METHODES}
        centres = csv.writer(ressources.enter_context((a.sortie / 'centres.csv').open('w', encoding='utf-8', newline='')))
        centres.writerow(['methode', 'image', 'image_source', 'temps_source_s', 'id', 'centre_x', 'centre_y', 'confiance'])
        while max_frames is None or frame_no < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            frame_no += 1
            if not writers:
                h, w = frame.shape[:2]
                for m, p in temporaires.items():
                    writer = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
                    ressources.callback(writer.release)
                    if not writer.isOpened():
                        raise RuntimeError(f'Échec de l’écriture MP4 : {p}')
                    writers[m] = writer
            t = time.perf_counter()
            boxes, scores = detecteur(frame, a.confiance, a.recouvrement, a.nms)
            temps_detection += time.perf_counter() - t
            for m, tracker in trackers.items():
                t = time.perf_counter()
                pistes = tracker.update(frame_no, boxes, scores)
                temps_association[m] += time.perf_counter() - t
                totaux[m] += len(pistes)
                for p in pistes:
                    ids[m].add(p.identifiant)
                    x, y, x2, y2 = p.box
                    cx, cy = centre(p.box)
                    fichiers[m].write(f'{frame_no},{p.identifiant},{x+1:.4f},{y+1:.4f},{x2-x:.4f},{y2-y:.4f},{p.score:.6f},-1,-1,-1\n')
                    centres.writerow([m, frame_no, debut+frame_no, (debut+frame_no-1)/fps, p.identifiant, cx, cy, p.score])
                trace = dessiner(frame, pistes, m, frame_no, not a.sans_boites)
                writers[m].write(trace)
                if frame_no in {1, round(fps*2), round(fps*5), max_frames}:
                    sauver_image(a.sortie / f'{m}_{frame_no:05d}.jpg', trace)
            if frame_no % 30 == 0:
                print(f'{frame_no}/{max_frames or "fin"} images', flush=True)
    if not frame_no:
        raise ValueError('Aucune image décodée à cet emplacement')
    duree_pipeline = time.perf_counter() - start
    codecs = {m: encoder_video(p, a.sortie / f'{m}.mp4') for m, p in temporaires.items()}
    bilan = dict(video=str(a.video), poids=str(a.poids), configuration=str(a.configuration), appareil=detecteur.appareil,
                 premiere_image_source=debut+1, images=frame_no, largeur=w, hauteur=h, fps_source=fps,
                 secondes_pipeline_hors_encodage_final=duree_pipeline, detection_s=temps_detection,
                 reglages={k: getattr(a, k) for k in ('confiance','iou','nms','recouvrement','retention','trace','batch','sans_boites')},
                 trackers={m: dict(identifiants_exportes=len(ids[m]), observations=totaux[m], codec=codecs[m],
                                   association_s=temps_association[m], fps_detection_et_association=frame_no/(temps_detection+temps_association[m]))
                           for m in METHODES})
    if a.mode == 'image-entiere':
        bilan['entree'] = dict(mode='image_entiere', largeur=w + (-w) % 32, hauteur=h + (-h) % 32)
        for nom in ('recouvrement', 'batch'):
            bilan['reglages'].pop(nom)
    (a.sortie/'bilan.json').write_text(json.dumps(bilan, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(bilan, indent=2, ensure_ascii=False))


def arguments(mode_defaut="tuiles"):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', type=Path, required=True)
    p.add_argument('--sortie', type=Path, required=True, help='Nouveau dossier')
    p.add_argument('--poids', type=Path, default=POIDS)
    p.add_argument('--configuration', type=Path, help='YAML associé aux poids ou configuration abeilles fournie')
    p.add_argument('--mode', choices=('tuiles', 'image-entiere'), default=mode_defaut,
                   help='Mode de détection dans chaque image. Par défaut : %(default)s')
    p.add_argument('--appareil', default='auto')
    p.add_argument('--debut', type=float, default=0, help='Secondes dans la source')
    p.add_argument('--duree', type=float, help='Secondes à traiter')
    p.add_argument('--confiance', type=float, default=.5)
    p.add_argument('--iou', type=float, default=.25)
    p.add_argument('--nms', type=float, default=.5)
    p.add_argument('--recouvrement', type=int, default=160)
    p.add_argument('--retention', type=int, default=8)
    p.add_argument('--trace', type=int, default=45)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--sans-boites', action='store_true')
    a = p.parse_args()
    a.configuration = configuration_inference(a.poids, a.configuration)
    for nom in ('video', 'sortie', 'poids', 'configuration'):
        setattr(a, nom, getattr(a, nom).resolve())
    if (not 0 < a.confiance <= 1 or not 0 < a.iou <= 1 or not 0 < a.nms <= 1
            or not 0 <= a.recouvrement < 640 or min(a.batch, a.trace) < 1 or a.retention < 0
            or not math.isfinite(a.debut) or a.debut < 0
            or (a.duree is not None and (not math.isfinite(a.duree) or a.duree <= 0))):
        p.error('Paramètres hors limites')
    for f in (a.video, a.poids, a.configuration):
        if not f.is_file():
            p.error(f'Fichier introuvable : {f}')
    return a


if __name__ == '__main__':
    suivre(arguments())
