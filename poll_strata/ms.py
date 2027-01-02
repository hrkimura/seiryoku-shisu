import sys,json,math,time
sys.path[:0]=['src',sys.argv[1]]
from datetime import date
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
from seiryoku import poll_v41 as v, state_space_poll as sp, state_space_glm as glm
from jx import split
def job(a):
    arm,p,obs,base,name,init=a
    sp._INIT=init; t=time.time(); f,ll=sp.fit_poll_params(obs,base,maxiter=60)
    return dict(arm=arm,party=p,start=name,ll=ll,sec=time.time()-t,par={k:getattr(f,k) for k in sp.POLL_PARAMS})
if __name__=='__main__':
    nat,_,base,polls,first=v.load_inputs()
    R=json.load(open(sys.argv[1]+'/jx.json')); par={(r['arm'],r['party']):r['par'] for r in R}
    saved=json.load(open(v.PARAMS_PATH))['parties']
    jobs=[]
    for p in ['いのちの党','国民民主党','自由民主党','日本共産党','立憲民主党','公明党','参政党','日本維新の会']:
        for arm,pl in (('one',polls),('split',split(polls))):
            o=sp.with_polls(nat[p],sp.poll_events(pl,p,first[p]))
            for n,i in (('from_one',par['one',p]),('from_split',par['split',p]),('saved',{k:saved[p][k] for k in sp.POLL_PARAMS})):
                jobs.append((arm,p,o,base[p],n,i))
    with ProcessPoolExecutor(6) as ex: out=list(ex.map(job,jobs))
    json.dump(out,open(sys.argv[1]+'/ms.json','w'),ensure_ascii=False,indent=1)
    tot=0
    for p in dict.fromkeys(r['party'] for r in out):
        b={arm:max((r for r in out if r['party']==p and r['arm']==arm),key=lambda r:r['ll']) for arm in('one','split')}
        tot+=b['split']['ll']-b['one']['ll']
        print(p,'dLL %.2f'%(b['split']['ll']-b['one']['ll']),{a:{r['start']:round(r['ll'],2) for r in out if r['party']==p and r['arm']==a} for a in b}, {a:{k:float('%.3g'%x) for k,x in b[a]['par'].items()} for a in b})
    print('total',tot)
