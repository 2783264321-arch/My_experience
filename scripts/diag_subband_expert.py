#!/usr/bin/env python3
"""Sub-band expert diagnostic on multi failures (existing SHARED expert)."""
from __future__ import annotations
import json, math, pickle, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, torch
from torchvision.ops import box_iou
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'scripts')); sys.path.insert(0,str(ROOT/'scripts/detector_upgrade'))
from src.signals.data import N_TIME,SPLIT_MANIFEST,load_manifest
from src.signals.infer import Prediction,soft_classwise_nms,gt_global
from src.signals.metrics import ImagePredictions
from src.wifi_expert_suppress import (_frontend_subband,_load_experts,_classify,
                                      box_to_physical,DEFAULT_WEIGHTS)
from validate_dual import _eval_set
CAND=Path('/root/autodl-fs/runs_local/dfine_local_iq/val_candidates.npz')
SYNC=Path('/root/autodl-fs/runs_local/dfine_local_iq/wifi_sync_coverage.pkl')
SHORT=Path('/root/autodl-fs/runs_local/dfine_local_iq/wifi_short_start.pkl')
_G={}
def _init(): torch.set_num_threads(1)
def _merge(i):
    a,b=int(_G['offsets'][i]),int(_G['offsets'][i+1])
    p=Prediction(torch.from_numpy(_G['boxes'][a:b]).float(),torch.from_numpy(_G['scores'][a:b]).float(),torch.from_numpy(_G['labels'][a:b]).long())
    f=soft_classwise_nms(p,0.5,0.5,1e-3,100)
    return f.boxes.numpy(),f.scores.numpy(),f.labels.numpy()
def _eval_variant(name):
    drop=_G['drops'][name]; preds=[]
    for si,(mb,ms,ml) in enumerate(_G['merged']):
        keep=[k for k in range(len(ml)) if (si,k) not in drop]
        preds.append(ImagePredictions(mb[keep],ms[keep],ml[keep]))
    m=_eval_set(_G['gts'],preds); m['n_pred']=int(sum(len(p.boxes) for p in preds)); m['dropped']=len(drop); m['name']=name
    return m
def main():
    with open(SYNC,'rb') as f: sy=pickle.load(f)
    refs=sy['refs']; rows=sy['rows']
    failures=[i for i,r in enumerate(rows) if r['status'] not in ('ok','ok_low')]
    print('multi failures',len(failures),flush=True)
    with np.load(CAND,allow_pickle=True) as zf:
        c={k:zf[k] for k in ('boxes','scores','labels','sample_offsets')}
    meta=json.loads(CAND.with_suffix('.json').read_text()); n=int(meta['samples'])
    recs=load_manifest(SPLIT_MANIFEST,split='val')[:n]
    gts=[gt_global(r,math.ceil(r.N/(N_TIME-1))) for r in recs]
    jobs=[]; idxs=[]
    for i in failures:
        si,k,lab,sc,box,dur=refs[i]; r=recs[si]
        f1,f2,t1,t2=box_to_physical(*box,r.B_mhz,r.f_lo,r.N)
        jobs.append((str(r.bin_path),r.f_lo,r.B_mhz,r.N,(f1+f2)/2,t1,t2,20 if lab<=2 else 40,5.0,(0.0,0.5,1.0)))
        idxs.append(i)
    feats=[]
    with ProcessPoolExecutor(max_workers=16,initializer=_init) as ex:
        for x in ex.map(_frontend_subband,jobs,chunksize=8): feats.append(x)
    ok=[j for j,x in enumerate(feats) if x['status']=='ok']
    print('subband sync',len(ok),'/',len(jobs),f'{len(ok)/max(len(jobs),1)*100:.1f}%',flush=True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    models=_load_experts(DEFAULT_WEIGHTS,device,'shared')['SHARED']
    probs=_classify(feats,ok,models,device)
    C=[]
    for j,i in enumerate(idxs):
        si,k,lab,sc,box,dur=refs[i]; f=feats[j]
        g=gts[si]; gb=np.asarray(g.boxes); gl=np.asarray(g.labels)
        iou=box_iou(torch.from_numpy(box[None]).float(),torch.from_numpy(gb).float())[0].numpy()
        gi=int(np.argmax(iou)); best=float(iou[gi]); matched=best>=0.5; gt=int(gl[gi]) if matched else -1
        row={'si':si,'k':k,'label':lab,'score':sc,'matched':matched,'gt':gt,
             'det_ok':matched and lab==gt,'status':f['status'],
             'metric':f.get('metric'),'ratio':f.get('ratio'),'pos':f.get('pos'),
             'subband':f.get('subband')}
        if j in probs:
            p=probs[j]; pm=int(np.argmax(p)); conf=float(p.max()); expert=pm if lab<=2 else 3+pm
            row.update(expert=expert,conf=conf,disagree=expert!=lab,expert_ok=matched and expert==gt)
        C.append(row)
    strict={(r['si'],r['k']) for r in rows if r.get('status')=='ok' and r.get('disagree') and r.get('conf',0)>=0.9}
    low={(r['si'],r['k']) for r in rows if r.get('status')=='ok_low' and r.get('disagree') and r.get('conf',0)>=0.95}
    with open(SHORT,'rb') as f: sh=pickle.load(f)
    short={(r['si'],r['k']) for r in sh['rows'] if r.get('status')=='ok' and r.get('disagree') and r.get('conf',0)>=0.9}
    cdrop={(r['si'],r['k']) for r in C if r.get('status')=='ok' and r.get('disagree') and r.get('conf',0)>=0.9}
    cdrop_qam={(r['si'],r['k']) for r in C if r.get('status')=='ok' and r.get('disagree') and r.get('conf',0)>=0.9 and r.get('label') not in (2,5)}
    cur=strict|low|short
    print('current drops',len(cur),'C drops',len(cdrop),'C new',len(cdrop-cur),'C_qam new',len(cdrop_qam-cur),flush=True)
    for name,mask in (('C_new',cdrop-cur),('C_all',cdrop)):
        print(name,'fix',sum((not r['det_ok']) and r.get('expert_ok') for r in C if (r['si'],r['k']) in mask),
              'break',sum(r['det_ok'] for r in C if (r['si'],r['k']) in mask))
    # per class new fixes
    for cls in range(6):
        sub=[r for r in C if r.get('gt')==cls and (r['si'],r['k']) in (cdrop-cur) and r.get('disagree') and r.get('conf',0)>=0.9]
        if sub: print(' class',cls,'new',len(sub),'fix',sum((not r['det_ok']) and r.get('expert_ok') for r in sub),'break',sum(r['det_ok'] for r in sub))
    with open('/root/autodl-fs/runs_local/dfine_local_iq/subband_expert_rows.pkl','wb') as f:
        pickle.dump({'rows':C,'feats':feats,'probs':probs},f)
    _G.update(boxes=c['boxes'],scores=c['scores'],labels=c['labels'],offsets=c['sample_offsets'])
    merged=[]
    with ProcessPoolExecutor(max_workers=16,initializer=_init) as ex:
        for r in ex.map(_merge,range(n),chunksize=8): merged.append(r)
    drops={'current':cur,'current+C':cur|cdrop,'current+C_qam':cur|cdrop_qam}
    _G.update(merged=merged,gts=gts,drops=drops)
    with ProcessPoolExecutor(max_workers=3,mp_context=__import__('multiprocessing').get_context('fork'),initializer=_init) as ex:
        res=list(ex.map(_eval_variant,['current','current+C','current+C_qam']))
    for m in res:
        print(f"{m['name']:10s} {m['map50']:.6f} {m['map50_95']:.6f} drops {m['dropped']}")
    Path('/root/autodl-fs/runs_local/dfine_local_iq/subband_expert.json').write_text(json.dumps({'rows':C,'results':res},default=float)+'\n')
if __name__=='__main__': main()
