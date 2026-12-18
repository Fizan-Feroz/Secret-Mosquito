#!/bin/bash
# Round 9 quick checks: (a) REF members predicting clean and whitened test views, (b) D5-only augmentation, CE only.
cd /c/Projects/Mosquito-FIzan
PY=.venv/Scripts/python.exe
B="$PY r7_train.py --feat pool_max --mmd 1.0 --ensemble 3 --seed 0 --step 9"
$B --width 512 --coral 0.5 --also_view wh --tag v_coral > v_coral.log 2>&1
$B --width 512 --epochs 60 --also_view wh --tag v_ep60 > v_ep60.log 2>&1
$B --width 1024 --also_view wh --tag v_w1024 > v_w1024.log 2>&1
for V in eq1,eq2 wh eq1,eq2,wh; do
  $B --width 512 --coral 0.5 --aug $V --aug_d5only --aug_ce_only --tag d5aug_${V//,/} > d5aug_${V//,/}.log 2>&1
done
echo done > r9a_done.flag
