"""Metriques abeille/fond et IoU : appariement un-a-un, sans vrais negatifs fictifs."""
from collections import defaultdict


def iou(a, b):
    """Rectangles au format x1,y1,x2,y2 en pixels."""
    inter = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = max(0,a[2]-a[0])*max(0,a[3]-a[1]) + max(0,b[2]-b[0])*max(0,b[3]-b[1])-inter
    return inter/union if union > 0 else 0.0


def bilan_detection(verite, predictions, confiance=0.4, seuil_iou=0.5):
    """Predictions COCO (image_id,bbox,score), GT COCO, une classe 0.

    Tri par score decroissant puis meilleur GT disponible si IoU >= seuil.
    Une prediction dupliquee devient FP. Une abeille non associee devient FN.
    IoU globale = somme des IoU des TP / nombre total de GT (FN = 0).
    IoU des TP = moyenne sur les seules associations reussies, None si aucun TP.
    """
    if not 0 <= confiance <= 1 or not 0 < seuil_iou <= 1:
        raise ValueError('Seuils invalides')
    gt, pred = defaultdict(list), defaultdict(list)
    tailles={im['id']:(im['width'],im['height']) for im in verite['images']}
    def xyxy(b,image_id):
        w,h=tailles[image_id]
        return [max(0,min(w,b[0])),max(0,min(h,b[1])),max(0,min(w,b[0]+b[2])),max(0,min(h,b[1]+b[3]))]
    for ann in verite['annotations']:
        if ann.get('iscrowd',0):
            raise ValueError('Les annotations crowd demandent une autre politique de matching')
        if ann['category_id'] != 0:
            raise ValueError('Une seule classe abeille, id 0, est attendue')
        gt[ann['image_id']].append(xyxy(ann['bbox'],ann['image_id']))
    ids = {im['id'] for im in verite['images']}
    for p in predictions:
        if p['image_id'] not in ids or p['category_id'] != 0:
            raise ValueError('Prediction sans image ou classe inattendue')
        if p['score'] >= confiance:
            pred[p['image_id']].append(p)
    details=[]
    for image in verite['images']:
        cibles = gt[image['id']]
        disponibles = set(range(len(cibles)))
        valeurs=[]; fp=0
        for p in sorted(pred[image['id']],key=lambda p:p['score'],reverse=True):
            candidats = [(iou(xyxy(p['bbox'],p['image_id']),cibles[j]),j) for j in sorted(disponibles)]
            valeur,j = max(candidats,default=(0,None))
            if j is not None and valeur >= seuil_iou:
                disponibles.remove(j); valeurs.append(valeur)
            else:
                fp+=1
        tp=len(valeurs); fn=len(disponibles)
        details.append({'image':image['file_name'],'tp':tp,'fp':fp,'fn':fn,
            'somme_iou':sum(valeurs),'iou_tp':sum(valeurs)/tp if tp else None,
            'iou_globale':sum(valeurs)/len(cibles) if cibles else None})
    tp=sum(d['tp'] for d in details); fp=sum(d['fp'] for d in details); fn=sum(d['fn'] for d in details)
    somme=sum(d['somme_iou'] for d in details)
    return {'tp':tp,'fp':fp,'fn':fn,'precision':tp/(tp+fp) if tp+fp else 0,
        'rappel':tp/(tp+fn) if tp+fn else 0,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,
        'iou_tp':somme/tp if tp else None,'iou_globale':somme/(tp+fn) if tp+fn else None,
        'matrice':[[tp,fn],[fp,None]],'par_image':details,
        'seuil_confiance':confiance,'seuil_iou':seuil_iou,
        'definition':'Lignes=verite, colonnes=prediction ; fond/fond non defini. IoU globale : FN comptent pour zero.'}


def graphiques_evaluation(bilan, sortie, titre):
    """Figures exportables, sans ajouter une classe fond a l'apprentissage."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    sortie.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(6,5),layout='constrained')
    matrice=np.array([[bilan['tp'],bilan['fn']],[bilan['fp'],float('nan')]])
    cm=ax.imshow(np.ma.masked_invalid(matrice),cmap='Blues',vmin=0,vmax=max(1,bilan['tp'],bilan['fp'],bilan['fn']))
    for r in range(2):
        for c in range(2):
            couleur='white' if not (r==c==1) and matrice[r,c]>.5*max(1,bilan['tp'],bilan['fp'],bilan['fn']) else 'black'
            ax.text(c,r,'N/A' if r==c==1 else str(int(matrice[r,c])),ha='center',va='center',color=couleur,fontsize=14)
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Abeille','Fond / absence'],yticklabels=['Abeille','Fond / absence'],
           xlabel='Prediction',ylabel='Verite terrain',title=f'{titre}\nConf={bilan["seuil_confiance"]:g}, IoU >= {bilan["seuil_iou"]:g}')
    fig.colorbar(cm,ax=ax,label='Nombre'); fig.savefig(sortie/'matrice_confusion.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
    x=list(range(1,len(bilan['par_image'])+1))
    for cle,nom in [('iou_tp','IoU des TP'),('iou_globale','IoU globale (FN = 0)')]:
        ax.plot(x,[d[cle] if d[cle] is not None else float('nan') for d in bilan['par_image']],label=nom)
    ax.set(xlabel='Image (ordre du fichier par_image.csv)',ylabel='IoU',ylim=(0,1),title=titre+' : IoU par image')
    ax.grid(alpha=.25); ax.legend(); fig.savefig(sortie/'iou_par_image.png',dpi=160); plt.close(fig)
