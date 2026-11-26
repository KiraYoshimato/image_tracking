"""Adaptateur du moteur officiel : capturer l'IoU de validation sans second forward.

Le resultat COCO retourne au moteur reste identique, pour conserver sa selection
de best.pth exclusivement selon la mAP. Les IoU vont dans un journal separe.
"""
import json
import os
from pathlib import Path
import runpy
import sys

ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT/'RT-DETR/rtdetrv2_pytorch'
sys.path.insert(0,str(REPO))
from src.solver import det_solver
from metriques_detection import bilan_detection

evaluation_originale=det_solver.evaluate
numero_epoque=0


def evaluation_avec_iou(model,criterion,postprocessor,data_loader,coco_evaluator,device):
    global numero_epoque
    predictions=[]
    update_original=coco_evaluator.update
    def capturer(resultats):
        for image_id,resultat in resultats.items():
            for box,score,label in zip(resultat['boxes'].detach().cpu().tolist(),resultat['scores'].detach().cpu().tolist(),resultat['labels'].detach().cpu().tolist()):
                x1,y1,x2,y2=box
                predictions.append({'image_id':image_id,'category_id':int(label),'bbox':[x1,y1,x2-x1,y2-y1],'score':score})
        return update_original(resultats)
    coco_evaluator.update=capturer
    try:
        stats,evaluateur=evaluation_originale(model,criterion,postprocessor,data_loader,coco_evaluator,device)
    finally:
        coco_evaluator.update=update_original
    verite=data_loader.dataset.coco.dataset
    bilan=bilan_detection(verite,predictions,float(os.environ['VISION_IOU_CONF']),float(os.environ['VISION_IOU_SEUIL']))
    numero_epoque+=1
    ligne={k:bilan[k] for k in ('iou_tp','iou_globale','tp','fp','fn','seuil_confiance','seuil_iou')}
    ligne['epoch']=numero_epoque
    with Path(os.environ['VISION_IOU_JOURNAL']).open('a',encoding='utf-8') as fichier:
        fichier.write(json.dumps(ligne,allow_nan=False)+'\n')
    return stats,evaluateur


if __name__=='__main__':
    det_solver.evaluate=evaluation_avec_iou
    sys.argv[0]=str(REPO/'tools/train.py')
    runpy.run_path(sys.argv[0],run_name='__main__')
