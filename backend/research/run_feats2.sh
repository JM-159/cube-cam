#!/bin/sh
# set2 (camera facing the solver): wait for the render, pack labels, extract sticker readings, train, test
cd "D:/Claude/Cube Cam/backend"
SV="../Sample Video"
until grep -q "clips in" research/run_synth_set2.log; do sleep 30; done
.venv/Scripts/python research/synthpack.py "$SV/synth/set2" "$SV/synth/upload2" > research/run_pack2.log 2>&1
for o in 0 1 2; do
  .venv/Scripts/python research/stickerfeats.py synth "$SV/synth/set2" "$SV/synth/feats2" --every 3 --offset $o > research/run_feats2_$o.log 2>&1 &
done
wait
OUT="$SV/scans/runs/2026-12-08_feats-train2"
mkdir -p "$OUT"
.venv/Scripts/python research/train_feats.py train "$SV/synth/feats2" "$SV/synth/upload2/labels.json" "$OUT" > "$OUT/train.log" 2>&1
.venv/Scripts/python research/train_feats.py test "$OUT/feats.pt" "$SV/synth/feats_real" train2 > "$OUT/test.log" 2>&1
.venv/Scripts/python research/featsdiag.py "$OUT/feats.pt" "$SV/synth/feats_real" > "$OUT/diag.log" 2>&1
echo ALLDONE >> "$OUT/test.log"
