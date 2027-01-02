import sys,json,math
sys.path[:0]=['src',sys.argv[1]]
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from seiryoku import poll_v41 as v, state_space_poll as sp, state_space_glm as glm
JX='Senkyo.com/JX'; ANN='ANN'
def cut(polls,firm,d): return [replace(p,firm=firm+'*') if p.firm==firm and p.end>=d else p for p in polls]
def job(a):
    p,firm,d,obs,par=a
    par=replace(par,poll_firms=sp.firms_of(obs)); tr=[]
    ll=glm.run_filter(obs,par,trace=tr).loglik; m,C=tr[-1][3],tr[-1][4]
    _,h=par.poll_index(); r=None
    if d:
        i,j=h[firm+'*'],h[firm]; r=(m[i]-m[j],math.sqrt(C[i,i]+C[j,j]-2*C[i,j]))
    return p,firm,d,ll,r
if __name__=='__main__':
    nat,_,base,polls,first=v.load_inputs(); saved=sp.load_poll_params(base,v.PARAMS_PATH)
    cuts=[(JX,None)]+[(JX,d) for d in ('2022-10-01','2023-04-01','2023-10-01','2024-04-01','2024-10-01','2025-04-01','2025-07-01','2025-10-01','2026-01-01','2026-04-01')]+[(ANN,d) for d in ('2024-04-01','2025-04-01','2025-10-01','2026-04-01')]
    jobs=[(p,f,d,sp.with_polls(nat[p],sp.poll_events(cut(polls,f,d) if d else polls,p,first[p])),saved[p]) for p in saved for f,d in cuts]
    with ProcessPoolExecutor(6) as ex: R=list(ex.map(job,jobs,chunksize=3))
    b={p:ll for p,f,d,ll,_ in R if d is None}
    for f,d in cuts[1:]:
        rs=[r for r in R if r[1]==f and r[2]==d]
        print(f[-3:],d,'計%+.1f'%sum(r[3]-b[r[0]] for r in rs),' '.join(f"{r[0][:2]}{r[3]-b[r[0]]:+.1f}({r[4][0]:+.2f}±{2*r[4][1]:.2f})" for r in rs))
