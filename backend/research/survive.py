"""Where the right cube is in neither search.  survive.py "<pars>" <n> <black|fast11>"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from hmmgap import *
from beam11 import setup
def report(n, x, par, A):
    usual(n); ev = evidence(n, x, par); c = CASES[n]; _, start = setup(n)
    _, when, holds, st = H.truth_path(ev, c, par); S, M, _ = H.typed_states(c); names = W.tables()[0]
    with torch.no_grad():
        s = W.Search(ev, par, None, A); print("cubes where hidden", max(s.beams[0]), "steps", sum(b > s.beam for b in s.beams[0]))
        L = lambda x: np.array([W.LETTERS.index(q) for q in x], np.int8)
        fw, bw = s.run(L(start)), s.run(L(W.SOLVED_COLORS), True)
    T = W.pack(torch.tensor(S))
    on = np.array([[(q[b] == T[st[b]]).all(1).any().item() for b in range(s.n)] for q in (fw, bw)])
    print(f"sample {n} {x}: forwards lost at", ev.times[np.argmin(on[0])].round(2) if not on[0].all() else "never", " backwards lost at", ev.times[s.n - 1 - np.argmin(on[1][::-1])].round(2) if not on[1].all() else "never")
    line, seen = [], np.abs(ev.logs).sum((1, 2))
    miss = np.flatnonzero(~on.any(0))
    print("steps with it in neither:", len(miss))
    for b in range(max(0, miss[0] - 12), min(s.n, miss[-1] + 8)) if len(miss) and miss[-1] - miss[0] < 120 else miss:
        print(f"{ev.times[b]:.2f} {'F' if on[0][b] else '.'}{'B' if on[1][b] else '.'} seen {seen[b]:4.0f} {s.beams[0][b]:6} {s.beams[1][b]:6}", " ".join("+".join(names[M[i]]) for i, w in enumerate(when) if w == b))
if __name__ == "__main__":
    par = H.Par(app=0.5, **{k: type(getattr(H.Par, k))(float(v)) for k, v in (q.split("=") for q in sys.argv[1].split(",") if q)})
    report(int(sys.argv[2]), sys.argv[3] if sys.argv[3] == "fast11" else float(sys.argv[3]), par, algs(int(sys.argv[2])))
