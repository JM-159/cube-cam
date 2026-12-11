import os

# tests use the algorithm files in the repo, never the network (see cubecam/algs/remote.py)
os.environ["CUBECAM_ALGS"] = "files"
# ...and the solve history stays in a local file (see cubecam/history.py)
os.environ["CUBECAM_HISTORY_REMOTE"] = "off"
