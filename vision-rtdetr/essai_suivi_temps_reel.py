"""Tester le suivi à la cadence de la vidéo, avec RT-DETR dans un seul fil séparé."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import lru_cache
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from suivi_abeilles import (
    Detecteur, POIDS, Tracker, centre, configuration_inference, dessiner, sauver_image,
)


def pistes_projetees(tracker, numero, largeur, hauteur, traces):
    """Prolonger les dernières boîtes observées avec la vitesse estimée par Kalman."""
    visibles = []
    for piste in tracker.pistes:
        age = numero - piste.derniere
        if piste.observations < 2 or age > tracker.retention:
            continue
        vitesse = piste.filtre.statePost.ravel()[4:6]
        boite = piste.box + np.tile(vitesse * age, 2)
        boite[0::2] = np.clip(boite[0::2], 0, largeur)
        boite[1::2] = np.clip(boite[1::2], 0, hauteur)
        if np.any(boite[2:] <= boite[:2]):
            continue
        trace = traces.get(piste.identifiant)
        if trace is None:
            trace = deque(maxlen=tracker.longueur_trace)
        trace.append((numero, centre(boite)))
        visibles.append(replace(piste, box=boite, historique=trace))
    return visibles


@lru_cache(maxsize=180)
def couleur_piste(teinte):
    hsv = np.uint8([[[teinte, 200, 255]]])
    return tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def dessiner_direct(frame, pistes, numero):
    # Dans cette vue les centres de chaque piste sont ajoutés sur des images consécutives.
    # Une polyligne par piste évite de redessiner chaque segment en Python.
    rendu = frame.copy()
    for piste in pistes:
        couleur = couleur_piste((piste.identifiant * 67) % 180)
        points = np.rint([xy for _, xy in piste.historique]).astype(np.int32)
        if len(points) > 1:
            cv2.polylines(rendu, [points], False, couleur, 2, cv2.LINE_AA)
        x, y, x2, y2 = np.rint(piste.box).astype(int)
        cv2.rectangle(rendu, (x, y), (x2, y2), couleur, 1, cv2.LINE_AA)
        cv2.circle(rendu, tuple(points[-1]), 3, couleur, -1, cv2.LINE_AA)
        texte = str(piste.identifiant)
        position = (x, max(16, y - 3))
        cv2.putText(rendu, texte, position, cv2.FONT_HERSHEY_SIMPLEX, .46, (10, 10, 10), 3, cv2.LINE_AA)
        cv2.putText(rendu, texte, position, cv2.FONT_HERSHEY_SIMPLEX, .46, couleur, 1, cv2.LINE_AA)
    cv2.rectangle(rendu, (0, 0), (520, 33), (18, 25, 36), -1)
    cv2.putText(rendu, f'Kalman | image {numero} | {len(pistes)} pistes', (10, 23),
                cv2.FONT_HERSHEY_SIMPLEX, .62, (255, 255, 255), 1, cv2.LINE_AA)
    return rendu


def statistiques(valeurs):
    if not valeurs:
        return None
    return dict(mediane=float(np.median(valeurs)), p95=float(np.percentile(valeurs, 95)),
                maximum=float(max(valeurs)))


def mesurer(args):
    detecteur = Detecteur(args.poids, args.configuration, 'auto', args.batch)
    torch = detecteur.torch
    if not detecteur.appareil.startswith('cuda'):
        raise RuntimeError('CUDA doit être disponible pour cet essai en précision mixte.')
    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not math.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError(f'Vidéo illisible : {args.video}')

    def detecter(numero, frame, acquisition):
        # Le délai est mesuré depuis la lecture de la frame jusqu'aux boîtes sur le CPU.
        with torch.autocast('cuda', dtype=torch.float16):
            boites, scores = detecteur(frame, .50, 160, .50)
        return numero, boites, scores, time.perf_counter() - acquisition, acquisition

    methode = 'kalman_hongrois'
    tracker = Tracker(methode, args.retention, 45, .25)
    vide = np.empty((0, 4))
    scores_vides = np.empty(0)
    traces = {}
    retards, intervalles, delais, ages, corrections = [], [], [], [], []
    ages_reels, temps_dessin, temps_lecture = [], [], []
    acquisition_correction = None
    premiere_cadence = time.perf_counter()
    derniere_cadence = None
    derniere_correction = 0
    nb_images = 0
    rendu = None
    try:
        with ThreadPoolExecutor(max_workers=1) as travail:
            # Échauffer le même fil CUDA qui exécutera l'inférence en direct.
            for _ in range(3):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError('La vidéo doit contenir au moins trois images.')
                travail.submit(detecter, 0, frame, time.perf_counter()).result()
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            args.sortie.mkdir(parents=True, exist_ok=False)
            future = None
            premiere_cadence = time.perf_counter()
            with (args.sortie / 'kalman_hongrois_mot.txt').open('w', encoding='utf-8') as fichier:
                for numero in range(1, round(args.duree * fps) + 1):
                    cible = premiere_cadence + (numero - 1) / fps
                    attente = cible - time.perf_counter()
                    if attente > 0:
                        time.sleep(attente)
                    acquisition = time.perf_counter()
                    ok, frame = cap.read()
                    if not ok:
                        break
                    temps_lecture.append(1000*(time.perf_counter()-acquisition))
                    hauteur, largeur = frame.shape[:2]
                    # Prendre la frame courante dès que le détecteur se libère. Pas de file d'attente.
                    if future is None or future.done():
                        precedent = future
                        future = travail.submit(detecter, numero, frame, acquisition)
                        if precedent is not None:
                            source, boites, scores, delai, acquisition_correction = precedent.result()
                            delais.append(1000 * delai)
                            corrections.append(source)
                            for sautee in range(derniere_correction + 1, source):
                                tracker.update(sautee, vide, scores_vides)
                            tracker.update(source, boites, scores)
                            derniere_correction = source
                    pistes = pistes_projetees(tracker, numero, largeur, hauteur, traces)
                    traces = {p.identifiant: p.historique for p in pistes}
                    debut_dessin = time.perf_counter()
                    rendu = (dessiner(frame, pistes, methode, numero) if args.rendu_original
                             else dessiner_direct(frame, pistes, numero))
                    temps_dessin.append(1000*(time.perf_counter()-debut_dessin))
                    age_ms = 1000 * (numero - derniere_correction) / fps if derniere_correction else None
                    etat = f'Age correction : {age_ms:.0f} ms' if age_ms is not None else 'En attente de detection'
                    cv2.rectangle(rendu, (520, 0), (900, 33), (18, 25, 36), -1)
                    cv2.putText(rendu, etat, (535, 23), cv2.FONT_HERSHEY_SIMPLEX, .62,
                                (255, 255, 255), 1, cv2.LINE_AA)
                    for piste in pistes:
                        x, y, x2, y2 = piste.box
                        fichier.write(f'{numero},{piste.identifiant},{x+1:.4f},{y+1:.4f},'
                                      f'{x2-x:.4f},{y2-y:.4f},{piste.score:.6f},-1,-1,-1\n')
                    quitter = False
                    if args.afficher:
                        cv2.imshow('Suivi des abeilles | q : quitter', rendu)
                        quitter = cv2.waitKey(1) & 0xFF == ord('q')
                    fin_image = time.perf_counter()
                    if derniere_cadence is not None:
                        intervalles.append(1000 * (fin_image - derniere_cadence))
                    derniere_cadence = fin_image
                    retards.append(1000 * (fin_image - cible))
                    if age_ms is not None:
                        ages.append(age_ms)
                        ages_reels.append(1000*(fin_image-acquisition_correction))
                    nb_images = numero
                    if numero % 300 == 0:
                        print(f'{numero} images, {len(corrections)} détections intégrées', flush=True)
                    if quitter:
                        break
    finally:
        cap.release()
        if args.afficher:
            cv2.destroyAllWindows()

    if rendu is None:
        raise RuntimeError('Aucune image lue.')
    sauver_image(args.sortie / 'apercu.jpg', rendu)
    duree = derniere_cadence - premiere_cadence
    bilan = dict(
        video=str(args.video.resolve()), poids=str(args.poids.resolve()),
        configuration=str(args.configuration.resolve()), premiere_image_source=1,
        appareil=detecteur.appareil, precision='AMP FP16', batch_tuiles=args.batch,
        retention_images=args.retention, mode='tuiles', seuils=dict(confiance=.5, nms=.5, association=.25),
        fps_source=fps, images=nb_images, secondes_mesurees=duree,
        images_rendues_par_s=nb_images / duree,
        corrections_integrees=len(corrections), corrections_par_s=len(corrections) / duree,
        images_source_corrigees=corrections, delai_detection_ms=statistiques(delais),
        age_derniere_correction_ms=statistiques(ages),
        age_reel_correction_ms=statistiques(ages_reels),
        dessin_ms=statistiques(temps_dessin), lecture_ms=statistiques(temps_lecture),
        rendu='original' if args.rendu_original else 'polylignes',
        intervalle_entre_rendus_ms=statistiques(intervalles),
        retard_de_rendu_ms=statistiques(retards),
        fraction_rendus_dans_une_periode=float(np.mean(np.array(retards) <= 1000 / fps)),
        nombre_rendus_avant_premiere_correction=nb_images-len(ages),
        affichage_fenetre=args.afficher,
    )
    (args.sortie / 'bilan.json').write_text(json.dumps(bilan, indent=2) + '\n', encoding='utf-8')
    print(f'{bilan["images_rendues_par_s"]:.2f} rendus/s, '
          f'{bilan["corrections_par_s"]:.2f} corrections/s sur {duree:.2f} s.')


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', required=True, type=Path)
    parser.add_argument('--sortie', required=True, type=Path)
    parser.add_argument('--poids', type=Path, default=POIDS)
    parser.add_argument('--configuration', type=Path)
    parser.add_argument('--duree', type=float, default=60)
    parser.add_argument('--batch', type=int, default=12)
    parser.add_argument('--retention', type=int, default=24,
                        help='Âge maximal d’une boîte extrapolée, en images de la source')
    parser.add_argument('--rendu-original', action='store_true', help='Utiliser le dessin image par image historique')
    parser.add_argument('--afficher', action='store_true', help='Ouvrir une fenêtre vidéo')
    args = parser.parse_args()
    args.configuration = configuration_inference(args.poids, args.configuration)
    if args.sortie.exists():
        parser.error('Choisir un nouveau dossier de sortie.')
    if not math.isfinite(args.duree) or args.duree <= 0 or min(args.batch, args.retention) < 1:
        parser.error('Durée, lot de tuiles et rétention doivent être positifs.')
    for chemin in (args.video, args.poids, args.configuration):
        if not chemin.is_file():
            parser.error(f'Fichier absent : {chemin}')
    return args


if __name__ == '__main__':
    mesurer(arguments())
