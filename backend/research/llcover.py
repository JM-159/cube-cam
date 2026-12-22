"""How much of each typed solve's last layer lies on a known algorithm's path (vision/endings.py), with the app's library."""
import sys, os, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import torch
import hmm as H
from cases import CASES
from cubecam.algs.library import default_library
from cubecam.vision import endings as E
W = H.W
if __name__ == "__main__":
    lib = default_library()
    dev = "cuda"
    Z = torch.randint(-(2**62), 2**62, (54, 6), generator=torch.Generator().manual_seed(1)).to(dev)
    t = time.time()
    sets = E.known(Z, E.from_library(lib))
    print("cubes", [len(s) for s in sets], "in %.1f s" % (time.time() - t))
    for n, c in CASES.items():
        S, M, at = H.typed_states(c)
        h = Z[torch.arange(54, device=dev), torch.tensor(S, device=dev).long()].sum(-1)
        on = [torch.isin(h, s).int().tolist() for s in sets]
        toks = sum(len(m.split()) for _, m in c["steps"][:5])
        print(n, "".join("B" if a and b else "P" if a else "o" if b else "." for a, b in zip(*on)), "  F2L ends at", sum(a < toks for a in at))
