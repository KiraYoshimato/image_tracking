"""Evaluation complete d'un checkpoint sur val/test : COCO, confusion et IoU."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

from finetuning_rtdetrv2 import preparer_annotations, ROOT, REPO
from metriques_detection import bilan_detection, graphiques_evaluation
from suivi_entrainement import SuiviEntrainement


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--modele',type=Path,required=True)
    p.add_argument('--images',type=Path,required=True)
    p.add_argument('--annotations',type=Path,required=True)
    p.add_argument('--suffixe-images',default='')
    p.add_argument('--sortie',type=Path,required=True)
    p.add_argument('--device',default='auto')
    p.add_argument('--conf',type=float,default=.4)
    p.add_argument('--iou',type=float,default=.5)
    p.add_argument('--split',choices=('val','test'),default='val')
    p.add_argument('--limite',type=int)
    p.add_argument('--nb-apercus',type=int,default=5)
    p.add_argument('--affichage',choices=('compact','notebook'),default='compact')
    a=p.parse_args()
    if not 0<=a.conf<=1 or not 0<a.iou<=1 or (a.limite is not None and a.limite<1) or a.nb_apercus<0:
        p.error('Seuils/limites invalides')
    a.modele=a.modele.resolve(); a.images=a.images.resolve(); a.annotations=a.annotations.resolve(); a.sortie=a.sortie.resolve()
    a.sortie.mkdir(parents=True,exist_ok=True)
    gt_path=a.sortie/'verite_coco.json'
    preparer_annotations(a.images,a.annotations,a.suffixe_images,a.limite,gt_path)
    verite=json.loads(gt_path.read_text(encoding='utf-8'))
    # Invalider le cache si checkpoint, annotations, images ou seuils changent.
    fichiers=[(im['file_name'],(a.images/im['file_name']).stat().st_mtime_ns,(a.images/im['file_name']).stat().st_size) for im in verite['images']]
    signature=hashlib.sha256(json.dumps([a.modele.as_posix(),a.modele.stat().st_size,a.modele.stat().st_mtime_ns,
        verite,fichiers,a.conf,a.iou,a.nb_apercus,
        hashlib.sha256((a.modele.parent/'configuration.yml').read_bytes()).hexdigest(),
        hashlib.sha256(Path(__file__).read_bytes()+Path(__file__).with_name('metriques_detection.py').read_bytes()).hexdigest(),
        1],sort_keys=True).encode()).hexdigest()
    rapport_path=a.sortie/'metriques.json'
    if rapport_path.exists():
        ancien=json.loads(rapport_path.read_text(encoding='utf-8'))
        if ancien.get('signature')==signature and (a.sortie/'predictions_coco.json').exists():
            graphiques_evaluation(ancien,a.sortie,f'Evaluation {a.split}')
            print('Evaluation deja disponible :',a.sortie)
            return

    import torch
    import torchvision.transforms as T
    from PIL import Image,ImageDraw
    from faster_coco_eval import COCO,COCOeval_faster
    sys.path.insert(0,str(REPO))
    from src.core import YAMLConfig
    device=('cuda:0' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA indisponible')
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    cfg=YAMLConfig(str(a.modele.parent/'configuration.yml'))
    model=cfg.model
    checkpoint=torch.load(a.modele,map_location='cpu',weights_only=False)
    model.load_state_dict(checkpoint['ema']['module'] if 'ema' in checkpoint else checkpoint['model'])
    del checkpoint
    model=model.deploy().eval().to(device)
    post=cfg.postprocessor.deploy().to(device)
    transform=T.Compose([T.Resize((640,640)),T.ToTensor()])
    predictions=[]; apercus=[]
    suivi=SuiviEntrainement(1,mode=a.affichage)
    suivi.phase=f'Evaluation {a.split}'; suivi.epoch=1; suivi.total=len(verite['images']); suivi.afficher()
    with torch.inference_mode():
        for n,im in enumerate(verite['images']):
            with Image.open(a.images/im['file_name']) as source:
                image=source.convert('RGB')
            w,h=image.size
            labels,boxes,scores=post(model(transform(image)[None].to(device)),torch.tensor([[w,h]],device=device))
            dessin=ImageDraw.Draw(image)
            for label,box,score in zip(labels[0].cpu().tolist(),boxes[0].cpu().tolist(),scores[0].cpu().tolist()):
                x1,y1,x2,y2=box
                if x2<=x1 or y2<=y1:
                    continue
                predictions.append({'image_id':im['id'],'category_id':int(label),'bbox':[x1,y1,x2-x1,y2-y1],'score':score})
                if n<a.nb_apercus and score>=a.conf:
                    cadre=[max(0,min(w,x1)),max(0,min(h,y1)),max(0,min(w,x2)),max(0,min(h,y2))]
                    dessin.rectangle(cadre,outline='red',width=2)
                    dessin.text((x1,y1),f'abeille {score:.2f}',fill='red')
            if n<a.nb_apercus:
                dest=a.sortie/'images'/im['file_name']; dest.parent.mkdir(parents=True,exist_ok=True); image.save(dest)
                apercus.append(im['file_name'])
            suivi.lot=n+1; suivi.afficher()
    # COCO utilise tous les scores (maxDets=100), pas seulement le seuil de la matrice.
    coco_gt=COCO(verite,print_function=lambda *args,**kwargs:None)
    if predictions:
        coco_dt=coco_gt.loadRes(predictions)
    else:
        coco_dt=COCO({'images':verite['images'],'categories':verite['categories'],'annotations':[]})
    evaluation=COCOeval_faster(coco_gt,coco_dt,'bbox',print_function=lambda *args,**kwargs:None)
    evaluation.evaluate(); evaluation.accumulate(); evaluation.summarize()
    bilan=bilan_detection(verite,predictions,a.conf,a.iou)
    bilan.update(map50_95=float(evaluation.stats[0]),map50=float(evaluation.stats[1]),
        rappel_coco=float(evaluation.stats[8]),split=a.split,signature=signature,modele=str(a.modele),nb_images=len(verite['images']),apercus=apercus)
    (a.sortie/'predictions_coco.json').write_text(json.dumps(predictions,allow_nan=False),encoding='utf-8')
    with (a.sortie/'par_image.csv').open('w',newline='',encoding='utf-8') as fichier:
        writer=csv.DictWriter(fichier,fieldnames=list(bilan['par_image'][0])); writer.writeheader(); writer.writerows(bilan['par_image'])
    graphiques_evaluation(bilan,a.sortie,f'Evaluation {a.split}')
    rapport_path.write_text(json.dumps(bilan,indent=2,allow_nan=False),encoding='utf-8')
    suivi.map=bilan['map50_95']; suivi.rappel=bilan['rappel']; suivi.terminer(f'Evaluation {a.split} terminee')


if __name__=='__main__':
    main()
