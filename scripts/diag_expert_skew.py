#!/usr/bin/env python3
"""Expert fix/break skew by true class, and unique sync coverage."""
from __future__ import annotations
import json, pickle
from collections import Counter
from pathlib import Path
P=Path('/root/autodl-fs/runs_local/dfine_local_iq/pilot_wifi_suppress.json')
LOW=Path('/root/autodl-fs/runs_local/dfine_local_iq/wifi_sync_coverage.pkl')
SHORT=Path('/root/autodl-fs/runs_local/dfine_local_iq/wifi_short_start.pkl')

def skew(rows, name, cond):
    sub=[r for r in rows if cond(r)]
    fix=Counter(); brk=Counter(); drops=Counter()
    for r in sub:
        gt=int(r.get('gt',-1)); lab=int(r.get('label',-1))
        if r.get('disagree') and r.get('conf',0)>=0:
            if (not r.get('det_ok')) and r.get('expert_ok'): fix[gt]+=1
            elif r.get('det_ok'): brk[gt]+=1
    print(name,'n',len(sub),'fix by gt',dict(fix),'break by gt',dict(brk))
    return fix,brk

def main():
    pilot=json.loads(P.read_text())['rows']
    skew(pilot,'center',lambda r: r.get('disagree') and r.get('expert_conf',0)>=0.9)
    with open(LOW,'rb') as f: low=pickle.load(f)
    lr=low['rows']
    skew(lr,'multi strict',lambda r: r.get('status')=='ok' and r.get('disagree') and r.get('conf',0)>=0.9)
    skew(lr,'multi low',lambda r: r.get('status')=='ok_low' and r.get('disagree') and r.get('conf',0)>=0.95)
    with open(SHORT,'rb') as f: sh=pickle.load(f)
    sr=sh['rows']
    skew(sr,'short',lambda r: r.get('status')=='ok' and r.get('disagree') and r.get('conf',0)>=0.9)
    # unique coverage
    n=len(lr); s_ok=sum(r.get('status')=='ok' for r in lr); l_ok=sum(r.get('status')=='ok_low' for r in lr)
    sh_ok=sum(r.get('status')=='ok' for r in sr)
    print('val unique coverage',s_ok,l_ok,sh_ok,'total',s_ok+l_ok+sh_ok,'/',n,
          f'{(s_ok+l_ok+sh_ok)/n*100:.1f}%')
    # combined stats if available
    for name in ('wifi_expert_combined_val.json','test_soft_expert_combined.json'):
        p=Path('/root/autodl-fs/runs_local/dfine_local_iq')/name
        if p.exists():
            d=json.loads(p.read_text()); st=d['stats']
            upd=st.get('sync_ok',0)+st.get('short_ok',0)
            print(name,'sync_ok long',st.get('sync_ok'),'short',st.get('short_ok'),'unique',upd,
                  'drops',st.get('n_drops'),'drops_by_class',st.get('drops_by_class'))
if __name__=='__main__': main()
