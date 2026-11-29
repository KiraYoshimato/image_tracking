"""Évaluation MOT monoclasse. HOTA, DetA, AssA, MOTA, IDF1 et IDSW."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from suivi_abeilles import METHODES, association, centre, iou


def lire_mot(path, *, verite=False, decalage=0, debut=1, fin=None, roi=None):
    images = defaultdict(dict)
    with path.open(encoding='utf-8-sig', newline='') as fichier:
        for numero, ligne in enumerate(csv.reader(fichier), 1):
            if not ligne:
                continue
            if len(ligne) < 6:
                raise ValueError(f'{path}, ligne {numero} : 6 colonnes MOT minimum')
            image, identifiant = map(int, ligne[:2])
            image -= decalage
            if image < debut or (fin is not None and image > fin):
                continue
            if verite and ((len(ligne) > 6 and float(ligne[6]) != 1) or
                           (len(ligne) > 7 and float(ligne[7]) not in {-1, 1})):
                raise ValueError('Vérité terrain attendue : une classe, lignes actives, sans zones ignorées')
            x, y, w, h = map(float, ligne[2:6]); x -= 1; y -= 1
            if not np.isfinite([x, y, w, h]).all() or min(w, h, identifiant) <= 0:
                raise ValueError(f'{path}, ligne {numero} : boîte ou identifiant invalide')
            box = np.array([x, y, x+w, y+h])
            if roi:
                cx, cy = centre(box)
                if not (roi[0] <= cx < roi[2] and roi[1] <= cy < roi[3]):
                    continue
            if identifiant in images[image]:
                raise ValueError(f'{path}, image {image} : ID dupliqué {identifiant}')
            images[image][identifiant] = box
    return images


def evaluer(gt, pred, debut, fin, seuil=.5):
    ids_gt = sorted({i for frame in gt.values() for i in frame})
    ids_pred = sorted({i for frame in pred.values() for i in frame})
    index_gt = {i: j for j, i in enumerate(ids_gt)}
    index_pred = {i: j for j, i in enumerate(ids_pred)}
    identites = np.zeros((len(ids_gt), len(ids_pred)), dtype=int)
    comptes = Counter()
    precedent = {}
    dernier = {}
    evenements = []
    for image in range(debut, fin+1):
        vrais, proposes = gt.get(image, {}), pred.get(image, {})
        vi, pi = list(vrais), list(proposes)
        recouvrement = iou(list(vrais.values()), list(proposes.values()))
        for i, j in zip(*np.nonzero(recouvrement >= seuil)):
            identites[index_gt[vi[i]], index_pred[pi[j]]] += 1
        # CLEAR favorise une association qui se poursuit depuis l'image précédente.
        scores = recouvrement.copy()
        for i, v in enumerate(vi):
            for j, p in enumerate(pi):
                if precedent.get(v) == p and recouvrement[i, j] >= seuil:
                    scores[i, j] += 1000
        couples = association(scores, seuil)
        gt_pris, pred_pris = set(), set()
        precedent = {}
        for i, j in couples:
            v, p = vi[i], pi[j]
            gt_pris.add(v); pred_pris.add(p)
            precedent[v] = p
            change = v in dernier and dernier[v] != p
            comptes['IDSW'] += int(change)
            if change:
                evenements.append((image, 'IDSW', v, p, dernier[v]))
            dernier[v] = p
        comptes['TP'] += len(couples)
        comptes['FN'] += len(vi)-len(couples)
        comptes['FP'] += len(pi)-len(couples)
        evenements.extend((image, 'FN', v, '', '') for v in vi if v not in gt_pris)
        evenements.extend((image, 'FP', '', p, '') for p in pi if p not in pred_pris)
    n_gt, n_pred = comptes['TP']+comptes['FN'], comptes['TP']+comptes['FP']
    if not n_gt:
        raise ValueError('Aucune abeille annotée sur l’intervalle évalué')
    i, j = linear_sum_assignment(identites, maximize=True)
    idtp = int(identites[i, j].sum())
    mesures = {k: comptes[k] for k in ('TP', 'FP', 'FN', 'IDSW')}
    mesures.update(MOTA=1-(comptes['FN']+comptes['FP']+comptes['IDSW'])/n_gt,
                   IDF1=2*idtp/(n_gt+n_pred), IDTP=idtp, IDFP=n_pred-idtp, IDFN=n_gt-idtp)
    return mesures, evenements


def evaluer_hota(gt, pred, debut, fin):
    """HOTA, DetA et AssA sur les 19 seuils du protocole TrackEval."""
    seuils = np.arange(1, 20) / 20
    images = range(debut, fin + 1)
    comptages = [
        Counter(identifiant for t in images for identifiant in pistes.get(t, {}))
        for pistes in (gt, pred)
    ]
    index_gt, index_pred = ({identifiant: i for i, identifiant in enumerate(c)} for c in comptages)
    effectifs_gt, effectifs_pred = (np.array(list(c.values())) for c in comptages)
    total_gt, total_pred = effectifs_gt.sum(), effectifs_pred.sum()
    taille = effectifs_gt[:, None] + effectifs_pred[None, :]
    potentiel = np.zeros(taille.shape)
    images_preparees = []
    for t in images:
        vrais, proposes = gt.get(t, {}), pred.get(t, {})
        if not vrais or not proposes:
            continue
        g = np.array([index_gt[i] for i in vrais])
        p = np.array([index_pred[i] for i in proposes])
        recouvrement = iou(list(vrais.values()), list(proposes.values()))
        union = recouvrement.sum(axis=1)[:, None] + recouvrement.sum(axis=0) - recouvrement
        potentiel[np.ix_(g, p)] += np.divide(
            recouvrement, union, out=np.zeros_like(recouvrement), where=union > np.finfo(float).eps,
        )
        images_preparees.append((g, p, recouvrement))
    alignement = potentiel / (taille - potentiel)
    associations = []
    for g, p, recouvrement in images_preparees:
        lignes, colonnes = linear_sum_assignment(alignement[np.ix_(g, p)] * recouvrement, maximize=True)
        associations.append((g[lignes], p[colonnes], recouvrement[lignes, colonnes]))

    courbe = []
    for seuil in seuils:
        appariements = np.zeros(taille.shape, dtype=int)
        for g, p, recouvrement in associations:
            valides = recouvrement >= seuil - np.finfo(float).eps
            appariements[g[valides], p[valides]] += 1
        tp = int(appariements.sum())
        fp, fn = int(total_pred - tp), int(total_gt - tp)
        deta = tp / max(1, tp + fp + fn)
        iou_pistes = appariements / np.maximum(1, taille - appariements)
        assa = float((appariements * iou_pistes).sum() / max(1, tp))
        courbe.append(dict(IoU=float(seuil), HOTA=float(np.sqrt(deta * assa)),
                           DetA=deta, AssA=assa, TP=tp, FP=fp, FN=fn))
    moyennes = {nom: sum(point[nom] for point in courbe) / len(courbe)
                for nom in ('HOTA', 'DetA', 'AssA')}
    return moyennes, courbe



def comparer(dossier, verite, debut=1, fin=None, *, numeros_source=False, roi=None, seuil=.5, sortie=None):
    dossier, verite = Path(dossier), Path(verite)
    bilan = json.loads((dossier/'bilan.json').read_text(encoding='utf-8'))
    fin = bilan['images'] if fin is None else fin
    if not 1 <= debut <= fin <= bilan['images'] or not 0 < seuil <= 1:
        raise ValueError('Intervalle de l’extrait ou seuil IoU invalide')
    decalage = bilan['premiere_image_source']-1 if numeros_source else 0
    gt = lire_mot(verite, verite=True, decalage=decalage, debut=debut, fin=fin, roi=roi)
    sortie = Path(sortie) if sortie is not None else dossier
    sortie.mkdir(parents=True, exist_ok=True)
    resultats = {}
    for methode in METHODES:
        pred = lire_mot(dossier/f'{methode}_mot.txt', debut=debut, fin=fin, roi=roi)
        mesures, evenements = evaluer(gt, pred, debut, fin, seuil)
        moyennes, courbe = evaluer_hota(gt, pred, debut, fin)
        mesures.update(moyennes, courbe_hota=courbe)
        mesures['FPS'] = bilan['trackers'][methode]['fps_detection_et_association']
        resultats[methode] = mesures
        with (sortie/f'{methode}_erreurs.csv').open('w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['image', 'type', 'id_verite', 'id_predit', 'id_predit_precedent'])
            writer.writerows(evenements)
    rapport = dict(video=bilan['video'], verite=str(verite.resolve()), images=[debut, fin], roi=roi, seuil_iou=seuil,
                   decalage_verite=decalage, trackers=resultats)
    (sortie/'evaluation_mot.json').write_text(json.dumps(rapport, indent=2), encoding='utf-8')
    return rapport


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dossier', type=Path)
    p.add_argument('verite', type=Path)
    p.add_argument('--debut', type=int, default=1)
    p.add_argument('--fin', type=int)
    p.add_argument('--numeros-source', action='store_true')
    p.add_argument('--roi', nargs=4, type=int)
    p.add_argument('--iou', type=float, default=.5)
    p.add_argument('--sortie', type=Path)
    a = p.parse_args()
    print(json.dumps(comparer(a.dossier, a.verite, a.debut, a.fin,
                              numeros_source=a.numeros_source, roi=a.roi, seuil=a.iou, sortie=a.sortie), indent=2))
