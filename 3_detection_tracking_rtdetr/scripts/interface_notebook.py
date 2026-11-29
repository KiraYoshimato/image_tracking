"""Execution des scripts avec un seul bloc de progression dans Jupyter."""
import json
import os
import subprocess
import sys
from IPython.display import display

def executer_script(arguments, projet):
    # Utiliser exactement le Python du noyau choisi dans VS Code.
    commande = [sys.executable, "-u", *map(str, arguments)]
    environnement = os.environ.copy()
    environnement.update(PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    processus = subprocess.Popen(
        commande, cwd=projet, env=environnement,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
        start_new_session=(os.name != "nt"),
    )
    affichage_suivi = None
    try:
        for ligne in processus.stdout:
            if ligne.startswith("@@VISION_PROGRESS@@"):
                # Mettre à jour un seul bloc HTML, au lieu d'ajouter une ligne par lot.
                from html import escape
                from IPython.display import HTML
                etat = json.loads(ligne.removeprefix("@@VISION_PROGRESS@@"))
                panneau = HTML("<pre style='white-space:pre;overflow:auto'>" +
                               escape("\n".join(etat["lignes"])) + "</pre>")
                if affichage_suivi is None:
                    affichage_suivi = display(panneau, display_id=True)
                else:
                    affichage_suivi.update(panneau)
            else:
                print(ligne, end="", flush=True)
        retour = processus.wait()
        if retour:
            raise subprocess.CalledProcessError(retour, commande)
    except KeyboardInterrupt:
        # Arrêter aussi le moteur enfant, pour libérer le GPU lors d'une interruption.
        if processus.poll() is None:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(processus.pid), "/T", "/F"], check=False)
            else:
                import signal
                os.killpg(processus.pid, signal.SIGTERM)
            processus.wait()
        raise
    finally:
        processus.stdout.close()
