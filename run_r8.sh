#!/bin/bash
# Round 8 chain: wait for extraction, train the REF recipe on clean + augmented rows, pool and score.
cd /c/Projects/Mosquito-FIzan
PY=.venv/Scripts/python.exe
for i in $(seq 1 1000); do grep -q "ALL DONE" embed_aug.log && break; grep -q Traceback embed_aug.log && exit 1; sleep 20; done
B="$PY r7_train.py --feat pool_max --mmd 1.0 --ensemble 3 --seed 0"
for V in eq wh all; do
  case $V in eq) AUG=eq1,eq2;; wh) AUG=wh;; all) AUG=eq1,eq2,wh;; esac
  $B --width 512 --coral 0.5 --aug $AUG --tag r8_${V}_coral --step 8 > r8_${V}_coral.log 2>&1
  $B --width 512 --epochs 60 --aug $AUG --tag r8_${V}_ep60 --step 8 > r8_${V}_ep60.log 2>&1
  $B --width 1024 --aug $AUG --tag r8_${V}_w1024 --step 8 > r8_${V}_w1024.log 2>&1
  $PY r7_post.py --name R8_$V --tags r8_${V}_coral r8_${V}_ep60 r8_${V}_w1024 --step 8 --base_row --methods > post_r8_$V.log 2>&1
done
# whitened view at test time (clean + whitened training rows, whitened test and validation features)
$B --width 512 --aug wh --testview wh --tag r8_whview --step 8 > r8_whview.log 2>&1
echo done > r8_done.flag
