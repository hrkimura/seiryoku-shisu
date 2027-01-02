import sys,json
sys.path[:0]=['src',sys.argv[1]]
from dataclasses import replace
from datetime import date,timedelta
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from seiryoku import poll_v41 as v, state_space_poll as sp, state_space_glm as glm
import jx
POP=0.483
def ann(polls): return [replace(p,firm='ANN(年代補正)') if p.firm=='ANN' and p.end>='2026-04-01' else p for p in polls]
def sexw(polls,rows,w):
    by={date(int(o['page'][:4]),int(o['page'][4:6]),int(o['page'][6:])):o for o in rows}; out=[];size=[];n=0
    for p in polls:
        o=None
        if p.firm=='Mainichi/SSRC':
            e=date.fromisoformat(p.end); o=next((x for d,x in by.items() if 0<=(d-e).days<=2),None)
        if o:
            n+=1; sh=dict(p.shares)
            for k in sh:
                if k in o['party']:
                    a,m,f=o['party'][k]; c=(POP-w)*(m-f); sh[k]=max(sh[k]+c,0); size.append((k,c,m-f))
            p=replace(p,shares=sh)
        out.append(p)
    return out,size,n
def run(a):
    sp._INIT=a[6]; return jx.job(a[:6])
if __name__=='__main__':
    S=sys.argv[1]; rows=json.load(open(S+'/ssrc.json'))
    R=[np.array([x[2:] for x in o['rows']],float) for o in rows]
    est=lambda A:(lambda d:(d*(A[:,0]-A[:,2])).sum()/(d*d).sum())(A[:,1]-A[:,2])
    rng=np.random.default_rng(0); w=est(np.vstack(R)); b=[est(np.vstack([R[i] for i in rng.integers(0,len(R),len(R))])) for _ in range(1000)]
    print('男性の重み %.3f ±2SE %.3f'%(w,2*np.std(b)))
    nat,_,base,polls,first=v.load_inputs(); tau=date.fromisoformat(max(p.end for p in polls))
    A=ann(jx.split(polls)); B,size,n=sexw(A,rows,w); print('補正した調査',n,'/',len(rows))
    for k in dict.fromkeys(s[0] for s in size):
        c=[s[1] for s in size if s[0]==k]; print(k,'男女差の平均%+.1f 補正の平均%+.2f 最大%.2f'%(np.mean([s[2] for s in size if s[0]==k]),np.mean(c),max(map(abs,c))))
    J=json.load(open(S+'/jx.json')); par={r['party']:r['par'] for r in J if r['arm']=='split'}
    jobs=[(a,p,sp.with_polls(nat[p],sp.poll_events(pl,p,first[p])),base[p],first[p],tau,par[p]) for a,pl in(('ann',A),('sex',B)) for p in par]
    with ProcessPoolExecutor(6) as ex: out=list(ex.map(run,jobs))
    json.dump(out,open(S+'/sex.json','w'),ensure_ascii=False)
    allr={(r['arm'],r['party']):r for r in J+out}
    for a in('one','split','ann','sex'):
        ch={p:[{'months':h,'dz':d,'dz_sd':s} for h,d,s in allr[a,p]['ch'] if h<12] for p in par}
        hit=[]
        for h in(1,3,6):
            it=[(p,c) for p in par for c in ch[p] if c['months']==h]
            from scipy.stats import norm
            for (p,c),s in zip(it,glm.holm_significant([2*norm.sf(abs(c['dz'])/c['dz_sd']) for _,c in it])):
                if s: hit.append((p,h,round(c['dz']/c['dz_sd'],2)))
        print(a,'LL計%.1f'%sum(allr[a,p]['ll'] for p in par),'誤差超え',hit)
        print('   ',' '.join(f"{p[:3]}{allr[a,p]['x']*100:.2f}[{allr[a,p]['lo']*100:.1f}-{allr[a,p]['hi']*100:.1f}]" for p in par))
