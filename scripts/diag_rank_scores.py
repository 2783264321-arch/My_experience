#!/usr/bin/env python3
"""Per-GT rank of the correct class in D-FINE's 14 sigmoid scores.

For every val GT with an IoU>=0.5 candidate, take the highest-score
candidate, rank the GT class among the 14 class scores, and compare with
the merged Soft-NMS outcome. Separates 'correct class was ranked 2/3 and
lost at merge' from 'correct class was never high in any view'.
"""
from __future__ import annotations
import json, math, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from torchvision.ops import box_iou

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'scripts')); sys.path.insert(0,str(ROOT/'scripts/detector_upgrade'))
from src.signals.data import N_TIME,SPLIT_MANIFEST,load_manifest
from src.signals.infer import gt_global

CAND=Path('/root/autodl-fs/runs_local/dfine_local_iq/val_candidates.npz')
ERR=Path('/root/autodl-fs/runs_local/dfine_local_iq/postprocess_errors.json')
_G={}

def _init(): torch.set_num_threads(1)

def _family(c):
    if c in (0,1,2): return 'WiFi20'
    if c in (3,4,5): return 'WiFi40'
    if c in (10,11): return 'SRRC'
    return 'Narrow'

def _sample(i):
    a,b=int(_G['offsets'][i]),int(_G['offsets'][i+1])
    cb=_G['boxes'][a:b]; cs=_G['scores'][a:b]; vt=_G['view_type'][a:b]
    sc=_G['class_scores'][a:b]
    gb=_G['gts'][i].boxes.numpy(); gl=_G['gts'][i].labels.numpy().astype(np.int64)
    if len(gb)==0: return []
    iou=box_iou(torch.from_numpy(cb).float(),torch.from_numpy(gb).float()).numpy()
    out=[]
    for gi,gt in enumerate(gl):
        m=np.flatnonzero(iou[:,gi]>=0.5)
        if not m.size:
            out.append({'sample':i,'gi':int(gi),'gt':int(gt),'family':_family(int(gt)),
                        'covered':False,'rank':None,'merged':_G['merged'].get((i,int(gi)))})
            continue
        j=int(m[np.argmax(cs[m])])
        order=np.argsort(-sc[j])
        rank=int(np.where(order==int(gt))[0][0])+1
        s_corr=float(sc[j,int(gt)])
        s_other=np.delete(sc[j],int(gt))
        margin=float(s_corr-s_other.max()) if s_other.size else 0.0
        vr={}
        for v in (0,1):
            mv=m[vt[m]==v]
            if mv.size:
                jv=int(mv[np.argmax(cs[mv])])
                ov=np.argsort(-sc[jv])
                vr[v]=int(np.where(ov==int(gt))[0][0])+1
            else:
                vr[v]=None
        out.append({'sample':i,'gi':int(gi),'gt':int(gt),'family':_family(int(gt)),
                    'covered':True,'rank':rank,'s_correct':s_corr,'s_top1':float(sc[j].max()),
                    'margin':margin,'n_cand':int(m.size),'rank_coarse':vr[0],'rank_fine':vr[1],
                    'merged':_G['merged'].get((i,int(gi)))})
    return out

def main():
    with np.load(CAND,allow_pickle=True) as zf:
        c={k:zf[k] for k in ('boxes','scores','class_scores','view_type','sample_offsets')}
    meta=json.loads(CAND.with_suffix('.json').read_text()); n=int(meta['samples'])
    recs=load_manifest(SPLIT_MANIFEST,split='val')[:n]
    gts=[gt_global(r,math.ceil(r.N/(N_TIME-1))) for r in recs]
    # merged outcomes from postprocess_errors (soft mode)
    merged={}
    if ERR.exists():
        d=json.loads(ERR.read_text())
        for r in d['rows']:
            md=r['modes'].get('soft')
            if not md: continue
            for g in md['gts']:
                merged[(int(r['sample']),int(g['gi']))]=g['outcome']
    _G.update(boxes=c['boxes'],scores=c['scores'],class_scores=c['class_scores'],
              view_type=c['view_type'],offsets=c['sample_offsets'],gts=gts,merged=merged)
    rows=[]
    with ProcessPoolExecutor(max_workers=16,initializer=_init) as ex:
        for r in ex.map(_sample,range(n),chunksize=4): rows.extend(r)
    print('GT rows',len(rows),'covered',sum(r['covered'] for r in rows),flush=True)
    # overall / family
    for fam in ('WiFi20','WiFi40','SRRC','Narrow','ALL'):
        sub=[r for r in rows if (fam=='ALL' or r['family']==fam) and r['covered']]
        if not sub: continue
        ranks=np.array([r['rank'] for r in sub])
        merged_correct=sum(r['merged']=='correct' for r in sub)
        recover=[r for r in sub if r['rank'] in (2,3) and r['merged']!='correct']
        anyview=[r for r in sub if (r['rank_coarse']==1 or r['rank_fine']==1)]
        anyview_bad=[r for r in anyview if r['merged']!='correct']
        print(f'{fam:7s} covered {len(sub):5d} rank1 {int((ranks==1).sum()):5d} '
              f'rank2 {int((ranks==2).sum()):5d} rank3 {int((ranks==3).sum()):5d} '
              f'top2 {int((ranks<=2).sum()):5d} ({np.mean(ranks<=2)*100:5.1f}%) '
              f'merged_correct {merged_correct:5d} '
              f'recover_rank23 {len(recover):5d} anyview_rank1 {len(anyview):5d} anyview_but_merged_wrong {len(anyview_bad):5d}')
    # per class
    for cls in range(14):
        sub=[r for r in rows if r['gt']==cls and r['covered']]
        if not sub: continue
        ranks=np.array([r['rank'] for r in sub])
        print(f'cls {cls:2d} n {len(sub):4d} rank1 {int((ranks==1).sum()):4d} rank2 {int((ranks==2).sum()):4d} '
              f'rank3 {int((ranks==3).sum()):4d} merged {sum(r["merged"]=="correct" for r in sub):4d}')
    # per-view rank1 rate
    for v,name in ((0,'coarse'),(1,'fine')):
        vals=[r[f'rank_{name}'] for r in rows if r['covered'] and r[f'rank_{name}'] is not None]
        if vals:
            print(name,'GT-view pairs',len(vals),'rank1',sum(x==1 for x in vals),
                  f'{sum(x==1 for x in vals)/len(vals)*100:.1f}%')
    Path('/root/autodl-fs/runs_local/dfine_local_iq/rank_scores.json').write_text(json.dumps(rows)+'\n')
if __name__=='__main__': main()
