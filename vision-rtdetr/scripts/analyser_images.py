"""Predictions RT-DETRv2-L : checkpoint entraine -> images annotees et CSV.

Le script utilise le YAML associé au checkpoint ou la configuration portable du projet.
"""
import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / 'RT-DETR' / 'rtdetrv2_pytorch'


def configuration_inference(poids, configuration=None):
    """Utiliser la configuration de l'expérience quand elle est fournie."""
    if configuration is not None:
        return configuration.resolve()
    associee = poids.with_name('configuration.yml')
    return associee if associee.is_file() else ROOT / 'rtdetrv2_abeilles.yml'


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dossier', type=Path, help='Dossier images a analyser')
    p.add_argument('--modele', type=Path, required=True, help='Checkpoint abeilles best.pth')
    p.add_argument('--config', type=Path, help='YAML associé au checkpoint ou configuration abeilles fournie')
    p.add_argument('--conf', type=float, default=0.4)
    p.add_argument('--device', default='auto', help='auto, cpu ou cuda:0')
    p.add_argument('--sortie', type=Path, default=ROOT / 'resultats' / 'predictions')
    p.add_argument('--limite', type=int)
    a = p.parse_args()
    if not 0 <= a.conf <= 1 or (a.limite is not None and a.limite < 1):
        p.error('conf doit etre entre 0 et 1 et limite doit etre positive')
    a.modele = a.modele.resolve()
    a.dossier = a.dossier.resolve()
    a.sortie = a.sortie.resolve()
    a.config = configuration_inference(a.modele, a.config)
    for fichier in (a.modele, a.config):
        if not fichier.is_file():
            p.error(f'Fichier introuvable : {fichier}')
    if not a.dossier.is_dir():
        p.error(f'Dossier introuvable : {a.dossier}')
    return a


def main():
    a = arguments()
    import torch
    import torchvision.transforms as T
    from PIL import Image, ImageDraw

    sys.path.insert(0, str(REPO))
    from src.core import YAMLConfig

    device = ('cuda:0' if torch.cuda.is_available() else 'cpu') if a.device == 'auto' else a.device
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA indisponible : installer PyTorch CUDA ou utiliser --device cpu')
    images = sorted(p for p in a.dossier.rglob('*') if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'})
    if not images:
        raise ValueError('Aucune image trouvee')
    if a.limite:
        images = images[:a.limite]

    cfg = YAMLConfig(str(a.config))
    model = cfg.model
    # Uniquement les checkpoints officiels ou produits par ce projet.
    checkpoint = torch.load(a.modele, map_location='cpu', weights_only=False)
    state = checkpoint['ema']['module'] if 'ema' in checkpoint else checkpoint['model']
    model.load_state_dict(state)
    model = model.deploy().eval().to(device)
    postprocessor = cfg.postprocessor.deploy().to(device)
    transform = T.Compose([T.Resize((640, 640)), T.ToTensor()])
    torch.set_num_threads(4)
    a.sortie.mkdir(parents=True, exist_ok=True)

    with (a.sortie / 'detections.csv').open('w', newline='', encoding='utf-8') as fichier:
        writer = csv.writer(fichier, delimiter=';')
        writer.writerow(['image', 'classe', 'confiance', 'x1', 'y1', 'x2', 'y2'])
        for chemin in images:
            relatif = chemin.relative_to(a.dossier)
            with Image.open(chemin) as im:
                image = im.convert('RGB')
            w, h = image.size
            with torch.inference_mode():
                _, boxes, scores = postprocessor(
                    model(transform(image)[None].to(device)),
                    torch.tensor([[w, h]], device=device),
                )
            dessin = ImageDraw.Draw(image)
            nombre = 0
            for box, score in zip(boxes[0].cpu(), scores[0].cpu()):
                if score.item() < a.conf:
                    continue
                x1, y1, x2, y2 = box.tolist()
                coords = [max(0, min(w, x1)), max(0, min(h, y1)), max(0, min(w, x2)), max(0, min(h, y2))]
                if coords[2] <= coords[0] or coords[3] <= coords[1]:
                    continue
                writer.writerow([relatif.as_posix(), 'abeille', round(score.item(), 4), *coords])
                dessin.rectangle(coords, outline='red', width=2)
                dessin.text((coords[0], coords[1]), f'abeille {score.item():.2f}', fill='red')
                nombre += 1
            destination = a.sortie / 'images' / relatif
            destination.parent.mkdir(parents=True, exist_ok=True)
            image.save(destination)
            print(f'{relatif} : {nombre} detections', flush=True)
    print('Resultats :', a.sortie)


if __name__ == '__main__':
    main()
