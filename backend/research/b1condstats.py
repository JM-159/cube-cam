import numpy as np,sys
d=sys.argv[1]; c=np.load(d+"/cond.npz"); r=np.load(d+"/diag.npy"); r=r[r[:,1]==1]
z={s:np.load(f"{d}/cubecheck/sample_{s}.npz")["corners"] for s in range(3,14)}
key=c["sample"]*1e5+c["frame"]; idx={k:i for i,k in enumerate(key)}
ri=np.array([idx.get(a*1e5+b,-1) for a,b in r[:,[0,2]]]); ok=ri>=0; r,ri=r[ok],ri[ok]
e=(r[:,4]!=r[:,5]).astype(float); hi=r[:,7]>=.9
# cube-shaped? corners from the middle one + three edges (no perspective): worst corner miss / longest edge
def shape(p):
    C=p[6]; a,b,v=p[1]-C,p[3]-C,p[5]-C
    m=max(np.linalg.norm(p[2]-(C+a+b)),np.linalg.norm(p[4]-(C+b+v)),np.linalg.norm(p[0]-(C+a+v)))
    return m/max(np.linalg.norm(x) for x in (a,b,v))
sh=np.array([shape(z[int(s)][int(f)]) for s,f in zip(c["sample"],c["frame"])])
np.save(d+"/shape.npy",sh)
A=c["sample"]<=8
def show(name,val,qs,grp=None):
    g=np.ones(len(val),bool) if grp is None else grp
    edges=np.quantile(val[g],qs); o=[]
    for lo,hi_ in zip(edges[:-1],edges[1:]):
        s=g&(val>=lo)&((val<hi_)|(hi_==edges[-1])); k=s[ri]
        o.append(f"{lo:7.2f}-{hi_:7.2f}: {e[k].mean():.0%}/{e[k&hi].mean():.0%} (n {s.sum()})")
    print(f"{name:22s}"," | ".join(o))
q4=[0,.25,.5,.75,1]
for nm,g in (("ALL",None),("solves 3-8",A),("solves 9-13",~A)):
    print("==",nm,"  error all/at bar .9, by quartile")
    for k in ("sharp","light","sat","size","thin","covered"): show(k,c[k],q4 if k!="covered" else [0,.2,.4,.6,.8,1],g)
    show("shape miss",sh,q4,g)
    for n in (2,3):
        s=(c["nfaces"]==n)&(True if g is None else g); k=s[ri]; print("   faces",n,f"{e[k].mean():.0%}/{e[k&hi].mean():.0%} n {s.sum()}")
print("per solve medians: sharp light sat size thin covered shape nfaces3 | err")
for s in range(3,14):
    m=c["sample"]==s; k=m[ri]
    print(s,*[f"{np.median(c[x][m]):.2f}" for x in("sharp","light","sat","size","thin","covered")],f"{np.median(sh[m]):.2f} {np.mean(c['nfaces'][m]==3):.0%} | {e[k].mean():.0%} {e[k&hi].mean():.0%} | cube-shaped (<.15) {np.mean(sh[m]<.15):.0%} err {e[k&(sh[ri]<.15)].mean():.0%} else {e[k&(sh[ri]>=.15)].mean():.0%}")
for mm in (0,1):
  for t in (.1,.15,.2,.3):
    k=(r[:,6]==mm); print("mid" if mm else "settled","shape<",t,f"{e[k&(sh[ri]<t)].mean():.1%} ({(sh[ri]<t)[k].mean():.0%} of stickers) else {e[k&(sh[ri]>=t)].mean():.1%}; with bar .9 {e[k&hi&(sh[ri]<t)].mean():.1%}")
