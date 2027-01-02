import glob,re,html,json
P={'自民':'自由民主党','立憲民主':'立憲民主党','維新':'日本維新の会','国民民主':'国民民主党','公明':'公明党','共産':'日本共産党','参政':'参政党','れいわ':'いのちの党','いのち':'いのちの党','保守':'日本保守党','社民':'社会民主党','みらい':'チームみらい','中道':'中道改革連合','支持政党はない':'無党派'}
out=[]
for f in sorted(glob.glob('ssrc/*')):
    s=open(f,encoding='utf-8',errors='ignore').read()
    t=html.unescape(re.sub(r'<[^>]+>','\n',re.sub(r'(?s)<(script|style).*?</\1>','',s))); L=[x.strip() for x in t.split('\n') if x.strip()]
    if '男性' not in L[:40]: continue
    i=next((i for i,x in enumerate(L) if re.search('どの政党を支持',x)),None)
    if i is None: continue
    rows={};allrows=[];k=i+1;lab=None;v=[]
    # 全設問の(全体,男,女)も重みの推定に使う
    cur=None
    def flush(lab,v,section):
        if lab and len(v)==3: allrows.append((section,lab,*v))
    sec=0;lab=None;v=[]
    for x in L:
        m=re.fullmatch(r'(\d+)[%％]',x)
        if m: v.append(int(m.group(1)));continue
        if re.fullmatch(r'[(（]\d+[%％][)）]',x): continue
        flush(lab,v,sec); v=[]; lab=x
        if re.fullmatch(r'問\d.*',x): sec=x
        if 'どの政党を支持' in x: psec=sec
    flush(lab,v,sec)
    pr={}
    for se,l,a,b,c in allrows:
        if se==psec:
            key=next((q for p,q in P.items() if p in l),l[:12]); pr[key]=(a,b,c)
    meth=next((x for x in L if '有効回答' in x or '回答を得た' in x),'')
    n=re.search(r'([\d,]+)人(?:から|が|の)',meth); title=L[0]
    out.append(dict(page=f[-8:],title=title[:22],n=n and n.group(1),party=pr,rows=allrows))
json.dump(out,open('ssrc.json','w'),ensure_ascii=False)
import numpy as np
tot=[]
for o in out:
    r=np.array([[a,b,c] for *_,a,b,c in [x for x in o['rows']]],float)
    d=r[:,1]-r[:,2]; w=(d*(r[:,0]-r[:,2])).sum()/(d*d).sum(); tot.append(r)
    print(o['page'],o['title'],o['n'],len(o['party']),sum(v[0] for v in o['party'].values()),'w男=%.2f'%w,'自民',o['party'].get('自由民主党'),'参政',o['party'].get('参政党'))
r=np.vstack(tot);d=r[:,1]-r[:,2];print('全体の男性の重み',(d*(r[:,0]-r[:,2])).sum()/(d*d).sum(),len(r))
