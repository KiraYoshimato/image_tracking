"""Affichage du moteur RT-DETRv2 : trois lignes terminal ou mises a jour notebook.

Ce module ne depend que de la bibliotheque standard. Le moteur garde son journal
complet, mais sa sortie volumineuse est transformee en informations essentielles.
"""
import ast
import datetime
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys

PREFIXE_NOTEBOOK = '@@VISION_PROGRESS@@'


class SuiviEntrainement:
    def __init__(self, epochs, mode='compact', flux=None):
        self.epochs = epochs
        self.mode = mode
        self.flux = flux or sys.stdout
        self.epoch = 0
        self.phase = 'Initialisation'
        self.lot = 0
        self.total = 0
        self.loss = '--'
        self.lr = '--'
        self.eta = '--'
        self.map = None
        self.rappel = None
        self.meilleur = None
        self._affiche = False
        # Activer les sequences ANSI du terminal Windows si necessaire.
        if os.name == 'nt' and mode == 'compact' and self.flux.isatty():
            import ctypes
            handle = ctypes.windll.kernel32.GetStdHandle(-11)
            flags = ctypes.c_ulong()
            if ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(flags)):
                ctypes.windll.kernel32.SetConsoleMode(handle, flags.value | 0x0004)

    def lignes(self):
        proportion = self.lot / self.total if self.total else 0
        largeur_barre = 12
        rempli = min(largeur_barre, int(proportion*largeur_barre))
        barre = '#' * rempli + '-' * (largeur_barre-rempli)
        score = lambda v: '--' if v is None else f'{v:.3f}'
        lignes = [
            f'Epoque {self.epoch}/{self.epochs} | {self.phase} [{barre}] {proportion:4.0%}',
            f'Lots {self.lot}/{self.total or "?"} | loss {self.loss} | lr {self.lr} | ETA {self.eta}',
            f'Val mAP50:95 {score(self.map)} | rappel {score(self.rappel)} | meilleur {score(self.meilleur)}',
        ]
        # Eviter le retour automatique a la ligne dans un terminal etroit.
        largeur = max(10, shutil.get_terminal_size(fallback=(100, 24)).columns-1)
        return [ligne[:largeur] for ligne in lignes]

    def afficher(self):
        lignes = self.lignes()
        if self.mode == 'notebook':
            self.flux.write(PREFIXE_NOTEBOOK + json.dumps({'lignes': lignes}) + '\n')
        else:
            if self._affiche:
                self.flux.write('\x1b[2A\r')
            self.flux.write('\n'.join('\x1b[2K\r' + ligne for ligne in lignes))
        self.flux.flush()
        self._affiche = True

    def actualiser(self, ligne):
        # Le moteur numerote les epoques/lots depuis zero ; l'utilisateur depuis un.
        train = re.search(r'Epoch:\s*\[(\d+)\]\s*\[\s*(\d+)/(\d+)\]', ligne)
        val = re.search(r'Test:\s*\[\s*(\d+)/(\d+)\]', ligne)
        if train:
            self.epoch, self.lot, self.total = int(train[1])+1, int(train[2])+1, int(train[3])
            self.phase = 'Entrainement'
            loss = re.search(r'\bloss:\s*([\d.eE+-]+)', ligne)
            lr = re.search(r'\blr:\s*([\d.eE+-]+)', ligne)
            temps = re.search(r'\btime:\s*([\d.]+)', ligne)
            if loss:
                self.loss = f'{float(loss[1]):.3f}'
            if lr:
                self.lr = f'{float(lr[1]):.1e}'
            if temps:
                secondes = max(0, int(float(temps[1])*(self.total-self.lot)))
                self.eta = str(datetime.timedelta(seconds=secondes))
        elif val:
            self.lot, self.total = int(val[1])+1, int(val[2])
            self.phase, self.eta = 'Validation', '--'
        elif re.search(r'Average Precision.*IoU=0.50:0.95.*area=\s*all.*maxDets=\s*100', ligne):
            self.map = float(ligne.rsplit('=', 1)[1])
        elif re.search(r'Average Recall.*IoU=0.50:0.95.*area=\s*all.*maxDets=\s*100', ligne):
            self.rappel = float(ligne.rsplit('=', 1)[1])
        elif ligne.startswith('best_stat:'):
            valeurs = ast.literal_eval(ligne.split(':', 1)[1].strip())
            self.meilleur = valeurs.get('coco_eval_bbox', self.meilleur)
            self.phase = 'Epoque terminee'
        else:
            return
        self.afficher()

    def terminer(self, phase='Termine'):
        self.phase = phase
        self.afficher()
        if self.mode == 'compact':
            self.flux.write('\n')
            self.flux.flush()


def lancer_avec_suivi(commande, cwd, environnement, sortie, suivi):
    """Capturer le journal complet et n'afficher que les informations utiles."""
    journal = Path(sortie) / 'entrainement_detaille.log'
    suivi.phase = 'Chargement du modele'
    suivi.afficher()
    processus = subprocess.Popen(
        commande, cwd=cwd, env=environnement, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
        start_new_session=(os.name != 'nt'),
    )
    try:
        with journal.open('w', encoding='utf-8') as fichier:
            for ligne in processus.stdout:
                fichier.write(ligne)
                fichier.flush()
                suivi.actualiser(ligne)
        retour = processus.wait()
    except KeyboardInterrupt:
        if processus.poll() is None:
            if os.name == 'nt':
                subprocess.run(['taskkill', '/PID', str(processus.pid), '/T', '/F'],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            else:
                os.killpg(processus.pid, signal.SIGTERM)
            processus.wait()
        suivi.terminer('Interrompu')
        raise SystemExit(130)
    finally:
        processus.stdout.close()
    suivi.terminer('Termine' if retour == 0 else 'Erreur : voir entrainement_detaille.log')
    if retour:
        raise SystemExit(retour)
