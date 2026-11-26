"""Lance la campagne complète depuis un terminal, avec le protocole du notebook."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from experiences_filtres import VARIANTES, comparer_experiences, executer_experience


def main():
    projet = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campagne', type=Path, required=True)
    p.add_argument('--variante', nargs='+', choices=VARIANTES, default=list(VARIANTES))
    p.add_argument('--confiance', type=float, default=0.5)
    args = p.parse_args()
    environnement = dict(os.environ, PYTHONUTF8='1', PYTHONUNBUFFERED='1', MPLBACKEND='Agg')

    def executer(arguments):
        commande = [sys.executable, '-u', *map(str, arguments)]
        with subprocess.Popen(commande, cwd=projet, env=environnement, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, encoding='utf-8', errors='replace') as processus:
            dernier_etat = None
            for ligne in processus.stdout:
                if ligne.startswith('@@VISION_PROGRESS@@'):
                    etat = json.loads(ligne.removeprefix('@@VISION_PROGRESS@@'))['lignes'][0]
                    if 'terminee' in etat and etat != dernier_etat:
                        print(etat, flush=True)
                        dernier_etat = etat
                else:
                    print(ligne, end='', flush=True)
            retour = processus.wait()
        if retour:
            raise subprocess.CalledProcessError(retour, commande)

    for variante in args.variante:
        print(f'=== {variante} ===', flush=True)
        executer_experience(
            variante, projet=projet, poids=projet/'weights/rtdetrv2_r50vd_6x_coco_ema.pth',
            campagne=args.campagne.resolve(), epochs=50, batch=4, lr=1e-4, seed=0,
            device='cuda:0', amp=True, confiance=args.confiance, iou=0.5, lancer=True,
            evaluer_test=True, essai=False, nb_apercus=3, executer=executer,
        )
        comparer_experiences(args.campagne.resolve())


if __name__ == '__main__':
    main()
