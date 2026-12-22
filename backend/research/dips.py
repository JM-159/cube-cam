"""Where the confidence dips, with and without the one-turn margin.  dips.py "<par>" samples"""
import sys; sys.path.insert(0,"research")
from hmmeval import *
import numpy as np, torch
par=H.Par(**{k: type(getattr(H.Par, k))(float(v)) for k, v in (x.split("=") for x in sys.argv[1].split(",") if x)})
for n in map(int,sys.argv[2:]):
    usual(n); c=CASES[n]; st=Cube().move(parse(c["scramble"])).s; ev=H.evidence(H.load(n,DIR),st,WIN[str(n)],par,motion(n))
    W=H.W; s=W.Search(ev,par); L=lambda x: np.array([W.LETTERS.index(q) for q in x],np.int8)
    with torch.no_grad():
        r=s.settle(s.run(L(st)),s.run(L(W.SOLVED_COLORS),True),L(st),L(W.SOLVED_COLORS)); _,mv,_,G=r
        way=s.along(L(st),[s.names[m] for _,m in mv]); near=s.hash(torch.cat([way,way[:,s.perms].reshape(-1,54)])).cpu(); on=s.hash(way).cpu()
    for nm,k in (("on",on),("near",near)):
        x=np.array([float(v[torch.isin(h,k)].sum()) for h,v in G]); low=np.nonzero(x<.9)[0]
        print(n,nm,"min",x.min().round(3),"dips at",[(round(float(ev.times[b]),2),x[b].round(2)) for b in low[:14]])
    print("  moves near dip:",[(round(float(ev.times[b]),2),"".join(s.names[m])) for b,m in mv if len(low) and abs(b-low[0])<25],flush=True)
