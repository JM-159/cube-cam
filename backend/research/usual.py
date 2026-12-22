"""Where the turned layer points (as the camera sees the cube), in the typed solves: W.USUAL.  Also per solve, for leave-one-out."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from hmmeval import *
import numpy as np
from cubecam.cube.model import FACES
def counts(n, par=H.Par(temp=.15)):
    c = CASES[n]; st = Cube().move(parse(c["scramble"])).s
    ev = H.evidence(H.load(n, DIR), st, WIN[str(n)], par); _, when, holds, _ = H.truth_path(ev, c, par)
    names, _, sl, _, R, _ = H.W.tables(); _, M, _ = H.typed_states(c); k = np.zeros(6)
    for m, b in zip(M, when):
        if not sl[m]:
            r = ev.names[b][holds[b]]; k[next(q for q in range(6) if R[r][q * 9 + 4] // 9 == FACES.index(names[m][0][0]))] += 1
    return k
if __name__ == "__main__":
    K = {n: counts(n) for n in range(3, 15)}
    for n, k in K.items(): print(n, dict(zip(FACES, k.astype(int))))
    t = sum(K.values()); json.dump({str(n): (-np.log((t - k + 3) / (t - k + 3).sum() * 6)).round(2).tolist() for n, k in K.items()}, open("research/usual_loo.json", "w"))
    print(dict(zip(FACES, (-np.log((t + 3) / (t + 3).sum() * 6)).round(2))))
