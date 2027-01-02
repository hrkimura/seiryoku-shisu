import sys, json, math
from dataclasses import replace
from datetime import date
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,'src')
from seiryoku import poll_v41 as v, state_space_poll as sp, state_space_glm as glm, state_space as ss
CUT='2025-10-01'; JX='Senkyo.com/JX'; NEW=JX+'(携帯併用)'
def split(polls): return [replace(p,firm=NEW) if p.firm==JX and p.end>=CUT else p for p in polls]
def job(a):
    arm,party,obs,base,first,tau=a
    f,ll=sp.fit_poll_params(obs,base)
    nc=glm.nowcast(obs,f,tau); ch=[]
    for h in (1,3,6,12):
        t0=v._months_before(tau,h)
        if t0<first: continue
        dz,sd=glm.change_posterior(obs,f,ss._t(t0),ss._t(tau)); ch.append((h,dz,sd))
    r=glm.run_filter(obs,f)
    return dict(arm=arm,party=party,ll=ll,x=nc.x,lo=nc.x_lo,hi=nc.x_hi,ch=ch,par={k:getattr(f,k) for k in sp.POLL_PARAMS})
if __name__=='__main__':
    nat,_,base,polls,first=v.load_inputs()
    tau=date.fromisoformat(max(p.end for p in polls))
    saved=sp.load_poll_params(base,v.PARAMS_PATH)
    jobs=[(arm,p,sp.with_polls(nat[p],sp.poll_events(pl,p,first[p])),base[p],first[p],tau)
          for arm,pl in (('one',polls),('split',split(polls))) for p in saved]
    with ProcessPoolExecutor(4) as ex: R=list(ex.map(job,jobs))
    json.dump(R,open(sys.argv[1],'w'),ensure_ascii=False,indent=1)
    by={(r['arm'],r['party']):r for r in R}; tot=0
    for p in saved:
        a,b=by['one',p],by['split',p]; tot+=b['ll']-a['ll']
        print(p,f"dLL {b['ll']-a['ll']:+.2f} x {a['x']*100:.2f}[{a['lo']*100:.1f},{a['hi']*100:.1f}] -> {b['x']*100:.2f}[{b['lo']*100:.1f},{b['hi']*100:.1f}]",
          ' '.join(f"{h}m {d/s:+.2f}->{d2/s2:+.2f}" for (h,d,s),(_,d2,s2) in zip(a['ch'],b['ch'])))
    print('total dLL',tot)
