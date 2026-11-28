#!/usr/bin/env python3
"""Geometric availability of clean 5 ms / sub-band observations inside Wi-Fi GTs.

For each Wi-Fi GT with duration >=5 ms, exclude the target itself and ask:
  A full band, centered 5 ms
  B full band, any 5 ms window
  C any of four equal sub-bands, any 5 ms window
  + a 10% area-tolerance variant.
This is annotation geometry only, not waveform evidence.
"""
from __future__ import annotations
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'scripts'))
from src.signals.data import SPLIT_MANIFEST,load_manifest

WIN=5.0

def overlaps(t1,t2,f1,f2,o):
    return (min(t2,o['end_time'])>max(t1,o['start_time']) and
            min(f2,o['end_frequency'])>max(f1,o['start_frequency']))

def gap_clean(t1,t2,band,others):
    iv=[]
    for o in others:
        if min(band[1],o['end_frequency'])<=max(band[0],o['start_frequency']): continue
        a=max(t1,o['start_time']); b=min(t2,o['end_time'])
        if b>a: iv.append((a,b))
    if not iv: return True
    iv.sort(); cur_a,cur_b=iv[0]
    gaps=[]
    for a,b in iv[1:]:
        if a>cur_b: gaps.append((cur_b,a)); cur_a,cur_b=a,b
        else: cur_b=max(cur_b,b)
    gaps.append((t1,cur_a)); gaps.append((cur_b,t2))
    return any(b-a>=WIN for a,b in gaps)

def area_tol(t1,t2,band,others,tol=0.10,step=0.25):
    W=band[1]-band[0]; area=WIN*W
    pos=np.arange(t1,t2-WIN+1e-9,step)
    if len(pos)==0: pos=np.array([max(t1,t2-WIN)])
    for ts in pos:
        te=ts+WIN; ov=0.0
        for o in others:
            it=max(0.0,min(te,o['end_time'])-max(ts,o['start_time']))
            iff=max(0.0,min(band[1],o['end_frequency'])-max(band[0],o['start_frequency']))
            ov+=it*iff
        if ov<=tol*area: return True
    return False

def analyze(split):
    recs=load_manifest(SPLIT_MANIFEST,split=split)
    stats=defaultdict(Counter); total=0
    for r in recs:
        sigs=r.signals
        for idx,s in enumerate(sigs):
            c=int(s['class'])
            if c not in range(6): continue
            t1,t2=float(s['start_time']),float(s['end_time']); dur=t2-t1
            if dur<WIN: continue
            f1,f2=float(s['start_frequency']),float(s['end_frequency'])
            others=[o for j,o in enumerate(sigs) if j!=idx]
            fam='W20' if c<=2 else 'W40'
            any_ov=any(overlaps(t1,t2,f1,f2,o) for o in others)
            total+=1
            center=not any(overlaps((t1+t2)/2-WIN/2,(t1+t2)/2+WIN/2,f1,f2,o) for o in others)
            full_any=gap_clean(t1,t2,(f1,f2),others)
            edges=np.linspace(f1,f2,5)
            q_strict=any(gap_clean(t1,t2,(edges[j],edges[j+1]),others) for j in range(4))
            full_tol=area_tol(t1,t2,(f1,f2),others)
            q_tol=any(area_tol(t1,t2,(edges[j],edges[j+1]),others) for j in range(4))
            for key,val in (('center',center),('full_any',full_any),('quarter',q_strict),
                            ('full_tol10',full_tol),('quarter_tol10',q_tol),
                            ('any_overlap',any_ov),('clean',not any_ov)):
                stats[fam][key]+=int(val); stats['ALL'][key]+=int(val)
            stats[fam]['n']+=1; stats['ALL']['n']+=1
    return total,stats

def main():
    out={}
    for split in ('fit','val'):
        total,stats=analyze(split)
        print(f'=== {split} Wi-Fi >=5ms: {total}')
        for fam in ('ALL','W20','W40'):
            s=stats[fam]; n=s['n']
            if not n: continue
            print(f'{fam}: n {n} center {s["center"]} ({s["center"]/n*100:.1f}%) '
                  f'full_any {s["full_any"]} ({s["full_any"]/n*100:.1f}%) '
                  f'quarter {s["quarter"]} ({s["quarter"]/n*100:.1f}%) '
                  f'full_tol10 {s["full_tol10"]} ({s["full_tol10"]/n*100:.1f}%) '
                  f'quarter_tol10 {s["quarter_tol10"]} ({s["quarter_tol10"]/n*100:.1f}%) '
                  f'clean {s["clean"]} ({s["clean"]/n*100:.1f}%)')
        out[split]={fam:dict(stats[fam]) for fam in stats}
    Path('/root/autodl-fs/runs_local/dfine_local_iq/subband_geometry.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__': main()
