#!/bin/bash
# Round 14: REF recipe with domain-balanced weights (frozen variant dom20), 3 members x 3 seeds
cd /c/Projects/Mosquito-FIzan
R=".venv/Scripts/python.exe r7_train.py --feat pool_max --mmd 1.0 --ensemble 3 --seed 0 --width 512 --reweight domain --wcap 20 --step 14"
$R --coral 0.5 --tag dom20_coral > dom20_coral.log 2>&1
$R --epochs 60 --tag dom20_ep60 > dom20_ep60.log 2>&1
$R --width 1024 --tag dom20_w1024 > dom20_w1024.log 2>&1
echo done > r14_final_done.flag
