import os

# tests use the algorithm files in the repo, never the network (see cubecam/algs/remote.py)
os.environ["CUBECAM_ALGS"] = "files"
