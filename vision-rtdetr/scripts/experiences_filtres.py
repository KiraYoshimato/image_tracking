"""Orchestration des cinq experiences du notebook, figures et comparaison."""
import csv
import hashlib
import json
from pathlib import Path

VARIANTES={'original':('images',''), 'median':('images_median','_median'),
           'nettete':('images_net','_nettete'), 'clahe':('images_clahe','_clahe'),
           'nettete_clahe':('images_net_clahe','_nettete_clahe')}


def pyplot():
    # Les figures sont inline dans Jupyter ; aucun popup lors d'un controle en terminal.
    from IPython import get_ipython
    import matplotlib
    if get_ipython() is None:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def lire_journal(path):
    if not path.exists():
        return []
    return [json.loads(ligne) for ligne in path.read_text(encoding='utf-8').splitlines() if ligne.strip()]


def verifier_protocole_commun(campagne,protocole):
    """Interdire une comparaison de variantes entrainees avec des reglages differents."""
    commun={k:v for k,v in protocole.items() if k not in ('variante','donnees_train_val_sha256')}
    campagne=Path(campagne); campagne.mkdir(parents=True,exist_ok=True)
    fichier=campagne/'protocole_commun.json'
    if fichier.exists() and json.loads(fichier.read_text(encoding='utf-8'))!=commun:
        raise ValueError('Reglages differents dans cette campagne : choisir un nouveau NOM_CAMPAGNE_FILTRES.')
    fichier.write_text(json.dumps(commun,indent=2),encoding='utf-8')


def tracer_apprentissage(sortie):
    plt=pyplot()
    historique=lire_journal(sortie/'log.txt')
    if not historique:
        return None
    fig,axes=plt.subplots(1,3,figsize=(15,4),layout='constrained')
    x=[r['epoch']+1 for r in historique]
    axes[0].plot(x,[r['train_loss'] for r in historique],label='Loss train',marker='.')
    axes[0].set(ylabel='Loss',title='Apprentissage')
    for index,nom in [(0,'mAP50:95 val'),(1,'mAP50 val'),(8,'Rappel COCO val')]:
        axes[1].plot(x,[r['test_coco_eval_bbox'][index] for r in historique],label=nom,marker='.')
    axes[1].set(ylim=(0,1),title='Validation')
    ious=lire_journal(sortie/'iou_validation.jsonl')
    if ious:
        for cle,nom in [('iou_tp','IoU des TP'),('iou_globale','IoU globale (FN = 0)')]:
            axes[2].plot([r['epoch'] for r in ious],[r[cle] if r[cle] is not None else float('nan') for r in ious],label=nom,marker='.')
    else:
        axes[2].text(.5,.5,'IoU non mesuree\npour cet ancien entrainement',ha='center',transform=axes[2].transAxes)
    axes[2].set(ylim=(0,1),ylabel='IoU',title='Localisation sur validation')
    for ax in axes:
        ax.set_xlabel('Epoque'); ax.grid(alpha=.25)
        handles,_=ax.get_legend_handles_labels()
        if handles: ax.legend()
    fig.savefig(sortie/'courbes_apprentissage.png',dpi=160)
    from IPython import get_ipython
    if get_ipython() is not None: plt.show()
    plt.close(fig)
    return historique


def afficher_evaluation(sortie,split):
    from IPython.display import display,Image,Markdown
    p=sortie/'evaluations'/split
    rapport=p/'metriques.json'
    if not rapport.exists():
        return
    r=json.loads(rapport.read_text(encoding='utf-8'))
    display(Markdown(f'**{split.upper()} — {r["nb_images"]} images** : mAP50:95={r["map50_95"]:.3f}, '
        f'precision={r["precision"]:.3f}, rappel={r["rappel"]:.3f}, F1={r["f1"]:.3f}.'))
    for nom in ('matrice_confusion.png','iou_par_image.png'):
        display(Image(filename=str(p/nom)))
    exemples=[p/'images'/nom for nom in r['apercus']] if 'apercus' in r else sorted((p/'images').glob('*'))[:2]
    for im in exemples:
        display(Image(filename=str(im),width=480))


def verifier_partition(projet,variante):
    """Les cinq variantes doivent porter sur les memes images et dimensions."""
    from PIL import Image
    data=projet/'Dataset/bee_dataset_tiled'; dossier,suffixe=VARIANTES[variante]
    for split in ('train','val','test'):
        sous=split if variante=='original' else {'train':'entrainement','val':'valid','test':'test'}[split]
        originaux=sorted(p for p in (data/'images'/split).iterdir() if p.suffix.lower() in {'.png','.jpg','.jpeg','.bmp'})
        attendus={p.stem+suffixe+p.suffix for p in originaux}
        presents={p.name for p in (data/dossier/sous).iterdir() if p.suffix.lower() in {'.png','.jpg','.jpeg','.bmp'}}
        if presents!=attendus:
            raise ValueError(f'Partition differente : {variante}/{split}')
        for p in originaux:
            with Image.open(p) as a,Image.open(data/dossier/sous/(p.stem+suffixe+p.suffix)) as b:
                if a.size!=b.size: raise ValueError(f'Geometrie modifiee : {p.name}')


def executer_experience(variante,*,projet,poids,campagne,epochs,batch,lr,seed,device,amp,
                       confiance,iou,lancer,evaluer_test,essai,nb_apercus,executer):
    from IPython.display import display,Markdown
    if variante not in VARIANTES:
        raise ValueError(variante)
    projet=Path(projet); poids=Path(poids)
    sortie=Path(campagne)/variante
    if not lancer:
        display(Markdown(f'**{variante}** : execution desactivee. Activer `LANCER_EXPERIENCES_FILTRES` dans les parametres ci-dessus.'))
        if sortie.exists():
            tracer_apprentissage(sortie)
            afficher_evaluation(sortie,'val')
            if evaluer_test: afficher_evaluation(sortie,'test')
        return sortie
    verifier_partition(projet,variante)
    dossier,suffixe=VARIANTES[variante]; data=projet/'Dataset/bee_dataset_tiled'
    train=data/dossier/('train' if variante=='original' else 'entrainement')
    val=data/dossier/('val' if variante=='original' else 'valid')
    epochs_effectifs=1 if essai else epochs
    batch_effectif=min(batch,4) if essai else batch
    protocole={'variante':variante,'poids_sha256':hashlib.sha256(poids.read_bytes()).hexdigest(),
        'epochs':epochs_effectifs,'batch':batch_effectif,'lr':lr,'seed':seed,'device':device,'amp':amp,
        'confiance':confiance,'iou':iou,'essai':essai,'version':1}
    empreinte=hashlib.sha256()
    for split,images in [('train',train),('val',val)]:
        for image in sorted(p for p in images.iterdir() if p.suffix.lower() in {'.png','.jpg','.jpeg','.bmp'}):
            nom=image.stem[:-len(suffixe)] if suffixe else image.stem
            label=data/'labels'/split/(nom+'.txt')
            empreinte.update(json.dumps([split,image.name,image.stat().st_size,image.stat().st_mtime_ns]).encode())
            empreinte.update(label.read_bytes())
    protocole['donnees_train_val_sha256']=empreinte.hexdigest()
    verifier_protocole_commun(campagne,protocole)
    signature=sortie/'protocole_filtres.json'
    if signature.exists() and json.loads(signature.read_text(encoding='utf-8'))!=protocole:
        raise ValueError('Parametres modifies : choisir une nouvelle CAMPAGNE_FILTRES pour ne pas melanger les experiences.')
    if not signature.exists() and any((sortie/n).exists() for n in ('best.pth','last.pth')):
        raise ValueError('Checkpoint existant sans protocole comparable : choisir une autre campagne.')
    sortie.mkdir(parents=True,exist_ok=True)
    signature.write_text(json.dumps(protocole,indent=2),encoding='utf-8')
    historique=lire_journal(sortie/'log.txt')
    termine=historique and max(r['epoch'] for r in historique)+1>=epochs_effectifs and (sortie/'best.pth').exists()
    if not termine:
        if any((sortie/n).exists() for n in ('best.pth','last.pth')):
            raise RuntimeError('Entrainement incomplet : non utilise comme resultat final. Choisir une nouvelle campagne pour recommencer.')
        commande=[projet/'scripts/finetuning_rtdetrv2.py','--modele',poids,'--images-train',train,
            '--annotations-train',data/'labels/train','--images-val',val,'--annotations-val',data/'labels/val',
            '--epochs',epochs_effectifs,'--batch',batch_effectif,'--lr',lr,'--seed',seed,'--device',device,
            '--sortie',sortie,'--mesurer-iou','--conf-iou',confiance,'--iou-association',iou,'--affichage','notebook']
        if amp: commande+=['--amp']
        if suffixe: commande+=['--suffixe-images',suffixe]
        if essai: commande+=['--limite-train',4,'--limite-val',2]
        executer(commande)
    else:
        display(Markdown(f'**{variante}** : entrainement termine reutilise (memes parametres).'))
    tracer_apprentissage(sortie)
    for split in (('val','test') if evaluer_test else ('val',)):
        sous=split if variante=='original' else {'val':'valid','test':'test'}[split]
        commande=[projet/'scripts/evaluer_detection.py','--modele',sortie/'best.pth','--images',data/dossier/sous,
            '--annotations',data/'labels'/split,'--sortie',sortie/'evaluations'/split,'--device',device,
            '--conf',confiance,'--iou',iou,'--split',split,'--nb-apercus',nb_apercus,'--affichage','notebook']
        if suffixe: commande+=['--suffixe-images',suffixe]
        if essai: commande+=['--limite',2]
        executer(commande)
        afficher_evaluation(sortie,split)
    return sortie


def comparer_experiences(campagne):
    """Classer selon VAL uniquement ; les scores TEST restent descriptifs."""
    from IPython.display import display,Markdown
    plt=pyplot()
    lignes=[]
    for variante in VARIANTES:
        sortie=Path(campagne)/variante
        protocole=sortie/'protocole_filtres.json'
        if not protocole.exists(): continue
        ligne={'variante':variante,'essai':json.loads(protocole.read_text(encoding='utf-8'))['essai']}
        for split in ('val','test'):
            p=sortie/'evaluations'/split/'metriques.json'
            if p.exists():
                r=json.loads(p.read_text(encoding='utf-8'))
                ligne.update({f'{split}_{k}':r[k] for k in ('map50_95','precision','rappel','f1','iou_tp','iou_globale')})
        if 'val_map50_95' in ligne: lignes.append(ligne)
    if not lignes:
        print('Aucune experience evaluee dans cette campagne.'); return []
    lignes.sort(key=lambda r:r['val_map50_95'],reverse=True)
    baseline=next((r['val_map50_95'] for r in lignes if r['variante']=='original'),None)
    for ligne in lignes: ligne['gain_val_map50_95']=ligne['val_map50_95']-baseline if baseline is not None else None
    champs=sorted({k for r in lignes for k in r})
    with (Path(campagne)/'comparaison.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=champs); w.writeheader(); w.writerows(lignes)
    def fmt(v): return '--' if v is None else f'{v:.3f}'
    texte='| Variante | mAP val | Gain val vs original | F1 val | IoU globale val | mAP test |\n|---|---:|---:|---:|---:|---:|\n'
    texte+='\n'.join(f'| {r["variante"]} | {fmt(r["val_map50_95"])} | {fmt(r["gain_val_map50_95"])} | {fmt(r["val_f1"])} | {fmt(r["val_iou_globale"])} | {fmt(r.get("test_map50_95"))} |' for r in lignes)
    display(Markdown(texte))
    if any(r['essai'] for r in lignes): display(Markdown('**Essai technique : ces scores ne permettent pas de conclure sur les filtres.**'))
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    noms=[r['variante'] for r in lignes]
    axes[0].bar(noms,[r['val_map50_95'] for r in lignes]); axes[0].set(title='mAP@50:95 sur validation',ylim=(0,1))
    axes[1].bar(noms,[r['val_iou_globale'] or 0 for r in lignes]); axes[1].set(title='IoU globale sur validation (FN = 0)',ylim=(0,1))
    for ax in axes: ax.tick_params(axis='x',rotation=25); ax.grid(axis='y',alpha=.25)
    fig.savefig(Path(campagne)/'comparaison_validation.png',dpi=160)
    from IPython import get_ipython
    if get_ipython() is not None: plt.show()
    plt.close(fig)
    return lignes
