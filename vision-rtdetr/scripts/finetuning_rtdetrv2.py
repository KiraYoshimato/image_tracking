"""Fine-tuning de RT-DETRv2-L officiel sur une seule classe : abeille.

Entrees : checkpoint .pth, images et annotations d'entrainement ET de validation.
Annotations acceptees : dossiers de rectangles YOLO ou fichiers COCO JSON.
Sorties : best.pth (meilleure mAP de validation), last.pth et configuration exacte.

Ce script prepare les donnees puis appelle le moteur d'entrainement du depot.
Il ne lance jamais d'evaluation sur le jeu de test et n'utilise pas Ultralytics.
Voir docs/GUIDE_FINETUNING.md pour une commande adaptee au projet.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / 'RT-DETR' / 'rtdetrv2_pytorch'
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp'}


def arguments():
    """Les chemins sont explicites pour eviter d'entrainer sur le mauvais dossier."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--modele', type=Path, required=True, help='Checkpoint officiel RT-DETRv2-L .pth (COCO ou abeilles)')
    p.add_argument('--images-train', type=Path, required=True)
    p.add_argument('--annotations-train', type=Path, required=True, help='Dossier labels/train ou JSON COCO')
    p.add_argument('--images-val', type=Path, required=True)
    p.add_argument('--annotations-val', type=Path, required=True, help='Dossier labels/val ou JSON COCO')
    p.add_argument('--epochs', type=int, default=50, help='Budget de depart, pas une garantie de convergence')
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-4, help='Taux principal ; le backbone utilise lr/10')
    p.add_argument('--device', default='auto', help='auto, cpu ou cuda:0')
    p.add_argument('--amp', action='store_true', help='Precision mixte, uniquement avec CUDA')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--mesurer-iou', action='store_true', help='Journal IoU de validation a chaque epoque')
    p.add_argument('--conf-iou', type=float, default=0.4)
    p.add_argument('--iou-association', type=float, default=0.5)
    p.add_argument('--sortie', type=Path, default=ROOT / 'resultats' / 'finetuning_original')
    p.add_argument('--suffixe-images', default='', help='Exemple : _clahe pour relier bee_001_clahe.jpg a bee_001.txt')
    p.add_argument('--preparer-seulement', action='store_true', help='Convertir et verifier, sans entrainer')
    p.add_argument('--affichage', choices=('compact', 'detaille', 'notebook'), default='compact',
                   help='compact : 3 lignes ; detaille : journal moteur ; notebook : mises a jour structurees')
    p.add_argument('--limite-train', type=int, help='Essai technique seulement : limiter le nombre images train')
    p.add_argument('--limite-val', type=int, help='Essai technique seulement : limiter le nombre images val')
    a = p.parse_args()
    if a.epochs < 1 or a.batch < 1 or not math.isfinite(a.lr) or a.lr <= 0:
        p.error('epochs, batch et lr doivent etre positifs')
    if not 0 <= a.conf_iou <= 1 or not 0 < a.iou_association <= 1:
        p.error('Seuils confiance/IoU invalides')
    for limite in (a.limite_train, a.limite_val):
        if limite is not None and limite < 1:
            p.error('Les limites doivent etre positives')
    for name in ('modele', 'images_train', 'annotations_train', 'images_val', 'annotations_val', 'sortie'):
        setattr(a, name, getattr(a, name).resolve())
    if not a.modele.is_file() or a.modele.suffix != '.pth':
        p.error('--modele doit etre un checkpoint RT-DETRv2-L .pth existant')
    if a.images_train == a.images_val:
        p.error('Les dossiers train et val doivent etre differents')
    if any((a.sortie / name).exists() for name in ('best.pth', 'last.pth')):
        p.error('La sortie contient deja un entrainement : choisir un autre --sortie')
    return a


def dimensions(path):
    """Lire les dimensions reelles et verifier que le fichier image est lisible."""
    with Image.open(path) as im:
        size = im.size
        im.verify()
    return size


def convertir_yolo(images, labels, suffixe, limite):
    """Transformer les rectangles normalises YOLO en rectangles COCO en pixels.

    Les filtres locaux ne changent pas la geometrie. Un suffixe de nom peut donc
    etre retire pour retrouver les annotations originales, sans les dupliquer.
    Les polygones du continuous_bee_dataset sont refuses explicitement.
    """
    files = sorted(p for p in images.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if len({p.stem for p in files}) != len(files):
        raise ValueError(f'Deux extensions partagent le meme nom dans {images}')
    files = files[:limite] if limite else files
    doc = {'info': {'description': 'Abeilles, conversion YOLO vers COCO'}, 'licenses': [],
           'images': [], 'annotations': [], 'categories': [{'id': 0, 'name': 'abeille'}]}
    for image_id, path in enumerate(files, 1):
        w, h = dimensions(path)
        stem = path.stem
        if suffixe:
            if not stem.endswith(suffixe):
                raise ValueError(f'Le nom {path.name} ne se termine pas par {suffixe}')
            stem = stem[:-len(suffixe)]
        annotation = labels / (stem + '.txt')
        # Un fichier manquant n'est pas assimile a une image sans abeilles.
        # Une image negative doit avoir un fichier d'annotations vide.
        lines = annotation.read_text(encoding='utf-8-sig').splitlines()
        doc['images'].append({'id': image_id, 'file_name': path.name, 'width': w, 'height': h})
        for n, line in enumerate(lines, 1):
            if not line.strip():
                continue
            if len(line.split()) != 5:
                raise ValueError(f'{annotation}:{n} : rectangle YOLO attendu, pas un polygone')
            cls, cx, cy, bw, bh = map(float, line.split())
            if cls != 0 or not all(math.isfinite(v) and 0 <= v <= 1 for v in (cx, cy, bw, bh)) or min(bw, bh) <= 0:
                raise ValueError(f'{annotation}:{n} : classe ou coordonnees invalides')
            x1, y1 = max(0, (cx-bw/2)*w), max(0, (cy-bh/2)*h)
            x2, y2 = min(w, (cx+bw/2)*w), min(h, (cy+bh/2)*h)
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f'{annotation}:{n} : rectangle vide apres limitation aux bords')
            doc['annotations'].append({'id': len(doc['annotations'])+1, 'image_id': image_id,
                'category_id': 0, 'bbox': [x1, y1, x2-x1, y2-y1], 'area': (x2-x1)*(y2-y1), 'iscrowd': 0})
    return doc


def preparer_annotations(images, annotations, suffixe, limite, destination):
    """Accepter les labels de l'arborescence actuelle ou les JSON deja convertis."""
    if not images.is_dir():
        raise ValueError(f'Dossier images introuvable : {images}')
    if annotations.is_dir():
        doc = convertir_yolo(images, annotations, suffixe, limite)
    else:
        doc = json.loads(annotations.read_text(encoding='utf-8'))
        # Le moteur est configure pour une categorie 0, sans remappage COCO.
        if len(doc.get('categories', [])) != 1 or doc['categories'][0]['id'] != 0:
            raise ValueError('Le JSON doit contenir une seule categorie, id=0 (abeille)')
        if limite:
            doc['images'] = doc['images'][:limite]
            ids = {im['id'] for im in doc['images']}
            doc['annotations'] = [a for a in doc['annotations'] if a['image_id'] in ids]
        doc.setdefault('info', {})
        doc.setdefault('licenses', [])
    if not doc['images'] or not doc['annotations']:
        raise ValueError(f'Images ou annotations absentes : {annotations}')
    ids = [im['id'] for im in doc['images']]
    if len(ids) != len(set(ids)):
        raise ValueError('IDs images dupliques dans le JSON')
    ids_annotations = [ann['id'] for ann in doc['annotations']]
    if len(ids_annotations) != len(set(ids_annotations)):
        raise ValueError('IDs annotations dupliques dans le JSON')
    sizes = {}
    fingerprints = set()
    # Les empreintes detectent les copies exactes entre train et val.
    # Elles ne detectent pas les images voisines d'une meme video.
    for im in doc['images']:
        path = (images / im['file_name']).resolve()
        if not path.is_relative_to(images):
            raise ValueError('Une image COCO sort du dossier images fourni')
        w, h = dimensions(path)
        if (w, h) != (im['width'], im['height']):
            raise ValueError(f'Dimensions COCO incorrectes : {path}')
        sizes[im['id']] = (w, h)
        fingerprints.add(hashlib.sha256(path.read_bytes()).hexdigest())
    for ann in doc['annotations']:
        if ann['image_id'] not in sizes or ann['category_id'] != 0:
            raise ValueError('Annotation COCO sans image ou categorie incorrecte')
        x, y, w, h = ann['bbox']
        iw, ih = sizes[ann['image_id']]
        if not all(math.isfinite(v) for v in (x,y,w,h)) or min(x,y) < 0 or min(w,h) <= 0 or x+w > iw+1e-3 or y+h > ih+1e-3:
            raise ValueError(f'Rectangle COCO invalide : {ann["id"]}')
        ann['area'] = w*h
        ann.setdefault('iscrowd', 0)
    destination.write_text(json.dumps(doc, ensure_ascii=False), encoding='utf-8')
    return len(doc['images']), len(doc['annotations']), fingerprints


def creer_configuration(a, nb_train):
    """Conserver l'architecture officielle et ajuster les reglages au petit dataset."""
    steps = nb_train // a.batch  # drop_last=True : les lots incomplets sont exclus.
    if steps == 0:
        raise ValueError('Le batch est plus grand que le nombre images train')
    # Au maximum 500 mises a jour, environ une epoque au debut sur ce dataset.
    # Le warmup initial du depot (2000 pas) durerait trop longtemps pour un essai court.
    warmup = max(1, min(500, steps, steps*a.epochs//10))
    fin_augmentations = max(1, int(0.8*a.epochs))
    cfg = {'__include__': [(REPO/'configs/rtdetrv2/rtdetrv2_r50vd_6x_coco.yml').as_posix()],
        'num_classes': 1, 'remap_mscoco_category': False,
        # Les poids complets viennent de --modele ; aucun deuxieme telechargement.
        'PResNet': {'pretrained': False}, 'epoches': a.epochs,
        'output_dir': a.sortie.as_posix(), 'use_amp': a.amp,
        'use_ema': True, 'sync_bn': False, 'checkpoint_freq': 1000, 'print_freq': 1,
        # AdamW : ajustement prudent du backbone deja preentraine.
        'optimizer': {'lr': a.lr, 'params': [
            {'params': '^(?=.*backbone)(?!.*norm).*$', 'lr': a.lr/10},
            {'params': '^(?=.*(?:encoder|decoder))(?=.*(?:norm|bn)).*$', 'weight_decay': 0.0}]},
        'lr_warmup_scheduler': {'warmup_duration': warmup},
        'lr_scheduler': {'milestones': [fin_augmentations], 'gamma': 0.1}}
    for split, key, folder in [('train', 'train_dataloader', a.images_train), ('val', 'val_dataloader', a.images_val)]:
        cfg[key] = {'total_batch_size': a.batch, 'num_workers': 0,
            'dataset': {'img_folder': folder.as_posix(), 'ann_file': (a.sortie/f'{split}.json').as_posix()}}
    # Taille 640 fixe pour commencer et comparer equitablement les filtres.
    cfg['train_dataloader']['collate_fn'] = {'scales': None, 'stop_epoch': fin_augmentations}
    cfg['train_dataloader']['dataset']['transforms'] = {'policy': {'epoch': fin_augmentations}}
    return cfg


def verifier_modele(path, configuration):
    """Refuser une autre architecture au lieu d'ignorer presque tous ses poids."""
    import torch
    sys.path.insert(0, str(REPO))
    from src.core import YAMLConfig
    # N'utiliser ici que des checkpoints officiels ou produits par le projet.
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    state = checkpoint['ema']['module'] if 'ema' in checkpoint else checkpoint['model']
    expected = YAMLConfig(str(configuration)).model.state_dict()
    heads = ('decoder.denoising_class_embed.', 'decoder.enc_score_head.', 'decoder.dec_score_head.')
    incompatible = [k for k, v in expected.items()
                    if not k.startswith(heads) and (k not in state or state[k].shape != v.shape)]
    if incompatible:
        raise ValueError(f'Le checkpoint ne correspond pas a RT-DETRv2-L : {incompatible[:5]}')


def main():
    """Preparer, enregistrer le protocole puis deleguer le calcul au moteur officiel."""
    a = arguments()
    a.sortie.mkdir(parents=True, exist_ok=True)
    nt, bt, ht = preparer_annotations(a.images_train, a.annotations_train, a.suffixe_images, a.limite_train, a.sortie/'train.json')
    nv, bv, hv = preparer_annotations(a.images_val, a.annotations_val, a.suffixe_images, a.limite_val, a.sortie/'val.json')
    if ht & hv:
        raise ValueError('Copies exactes communes entre train et val : corriger la partition')
    cfg = creer_configuration(a, nt)
    path = a.sortie/'configuration.yml'
    path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding='utf-8')
    protocol = {'arguments': {k: str(v) if isinstance(v, Path) else v for k,v in vars(a).items()},
                'donnees': {'images_train':nt, 'images_val':nv, 'rectangles_train':bt, 'rectangles_val':bv},
                'selection':'best.pth = meilleure mAP@50:95 sur val ; aucun test utilise'}
    (a.sortie/'protocole.json').write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding='utf-8')
    if a.preparer_seulement or a.affichage == 'detaille':
        print(f'Train : {nt} images / {bt} rectangles ; val : {nv} images / {bv} rectangles.', flush=True)
        print(f'Configuration : {path}', flush=True)
    if a.preparer_seulement:
        print('Preparation terminee. Aucun entrainement lance.')
        return
    import torch
    device = ('cuda:0' if torch.cuda.is_available() else 'cpu') if a.device == 'auto' else a.device
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('PyTorch CUDA indisponible. Installer les paquets CUDA ou demander --device cpu.')
    if a.amp and not device.startswith('cuda'):
        raise ValueError('--amp exige un GPU CUDA')
    verifier_modele(a.modele, path)
    # -t signifie transfert des poids avec nouvel optimiseur ; -r serait une reprise.
    # Le moteur ignore les tetes de classification COCO dont les tailles different.
    moteur = ROOT/'scripts/moteur_avec_iou.py' if a.mesurer_iou else REPO/'tools/train.py'
    cmd = [sys.executable, str(moteur), '-c', str(path), '-t', str(a.modele),
           '-d', device, '--seed', str(a.seed)]
    if a.amp:
        cmd.append('--use-amp')
    (a.sortie/'commande.json').write_text(json.dumps(cmd, indent=2), encoding='utf-8')
    env = os.environ.copy()
    env.update(PYTHONUTF8='1', PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    if a.mesurer_iou:
        env.update(VISION_IOU_CONF=str(a.conf_iou), VISION_IOU_SEUIL=str(a.iou_association),
                   VISION_IOU_JOURNAL=str(a.sortie/'iou_validation.jsonl'))
    if a.affichage == 'detaille':
        print(f'Debut du fine-tuning sur {device}, {a.epochs} epoques.', flush=True)
        subprocess.run(cmd, cwd=REPO, env=env, check=True)
    else:
        from suivi_entrainement import SuiviEntrainement, lancer_avec_suivi
        suivi = SuiviEntrainement(a.epochs, mode=a.affichage)
        lancer_avec_suivi(cmd, REPO, env, a.sortie, suivi)
    best = a.sortie/'best.pth'
    if not best.is_file():
        raise RuntimeError('Le moteur a termine sans produire best.pth')
    if a.affichage == 'detaille':
        print(f'Modele retenu sur validation : {best}')


if __name__ == '__main__':
    main()
