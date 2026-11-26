# Comparaison des filtres, confusion et IoU

La section 4 du [notebook de détection](../Projet_Vision_RTDETRv2.ipynb)
peut lancer une campagne ou afficher ses résultats. Le choix des variantes se fait
avec FILTRES. La campagne complète est aussi disponible en terminal.

```powershell
.\.venv\Scripts\python.exe scripts/lancer_comparaison.py --campagne resultats/comparaison_filtres/nouvelle_campagne
```

- LANCER_CAMPAGNE lance les variantes choisies dans FILTRES.
- ESSAI_COURT utilise quatre images train, deux images val et une époque pour un contrôle technique.
- EVALUER_TEST active l’évaluation sur test en plus de la validation.
- NB_APERCUS limite le nombre d’images illustrées.

Les cinq variantes repartent des memes poids COCO, avec les memes epoques, batch,
lr, seed, appareil et AMP. Chaque filtre est utilise pendant l'apprentissage et
pendant l'evaluation de sa variante. Ce protocole mesure le gain de la chaine
complete avec filtre ; il ne mesure pas un filtre applique seulement a l'inference.
La correspondance des images et de leurs dimensions est controlee.
La separation par video source reste a verifier pour eviter la fuite de donnees.

Les resultats vont dans resultats/comparaison_filtres/<campagne>/<variante>.
Une experience terminee peut etre relue sans reentrainement si ses parametres,
poids initiaux et empreinte des donnees correspondent. Une experience incomplete
est signalee et n'est pas consideree comme terminee. Il n'y a pas de reprise
automatique apres interruption : choisir une nouvelle campagne pour recommencer.

## Sorties par variante

- best.pth, last.pth et les journaux de l'apprentissage.
- courbes_apprentissage.png : loss train, mAP/rappel val, IoU val par epoque.
- iou_validation.jsonl : IoU mesuree pendant la validation de chaque epoque,
  sans second passage du reseau et sans changer la selection de best.pth.
- evaluations/val/ et evaluations/test/ : metriques.json, matrice_confusion.png,
  iou_par_image.png, par_image.csv, predictions_coco.json et quelques images annotees.
- comparaison.csv et comparaison_validation.png au niveau de la campagne.

Les evaluations sont reutilisees si modele, configuration, images, annotations,
seuils et code de mesure n'ont pas change. Le nombre d'apercus n'affecte pas les
metriques. Les anciens entrainements sans journal IoU ne peuvent pas fournir une
courbe IoU par epoque retrospectivement : aucune courbe n'est inventee.

## Definition des metriques

La mAP est calculee par faster-coco-eval, comme dans le depot officiel, avec tous
les scores et maxDets=100. La precision, le rappel, F1, la confusion et l'IoU
utilisent le seuil de confiance fixe (0.4 au depart) et l'IoU d'association (0.5).
Les predictions sont triees par confiance decroissante ; chacune est associee a
la meilleure abeille encore disponible si l'IoU atteint le seuil. Une prediction
dupliquee devient FP ; une abeille non associee devient FN. Les rectangles sont
limites aux bords de l'image pour ces metriques d'association.

Matrice : lignes = verite terrain, colonnes = prediction.

| | Abeille predite | Fond / absence |
|---|---:|---:|
| Abeille reelle | TP | FN |
| Fond / absence | FP | N/A |

Les vrais negatifs ne sont pas denombrables dans cet espace de rectangles possibles.
On ne calcule donc pas d'accuracy a partir de cette matrice.

- IoU des TP : moyenne des recouvrements des associations reussies, non definie
  s'il n'y a aucun TP (courbe interrompue, pas une fausse valeur zero).
- IoU globale : somme des IoU des TP / nombre d'abeilles annotees. Les FN comptent
  pour zero ; le resultat combine localisation et capacite a retrouver les abeilles.
- Les deux courbes sont disponibles par epoque sur validation et par image pour
  le checkpoint selectionne. La seconde courbe permet de reperer les images difficiles.

Le tableau est classe sur la mAP de VALIDATION. Le gain de mAP est la difference
avec la reference sans filtre. Le test reste descriptif et ne pilote pas ce tri.
Une seule seed donne une comparaison descriptive ; repeter avec plusieurs seeds
permet d'evaluer si un petit gain est robuste. Ne pas ajuster les seuils sur test.

## Code et controles

- scripts/experiences_filtres.py : orchestration et graphiques du notebook.
- scripts/evaluer_detection.py : evaluation du checkpoint sur une partition.
- scripts/metriques_detection.py : IoU et appariements abeille/fond.
- scripts/moteur_avec_iou.py : adaptateur du moteur officiel pour mesurer l'IoU val.
- scripts/interface_notebook.py : bloc de progression partage entre les parcours.

Les tests de metriques fonctionnent sans PyTorch :
`python -m unittest discover -s tests`.
