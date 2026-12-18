#!/bin/bash
cd /c/Projects/Mosquito-FIzan
P=".venv/Scripts/python.exe r9_bird.py --full --ensemble 3 --seed 0 --step 10b --coral 0.5 --epochs 30"
$P --reweight class --tag bmF_class > bmFw1.log 2>&1
$P --reweight cell --tag bmF_cell > bmFw2.log 2>&1
$P --focal 2 --tag bmF_focal2 > bmFw3.log 2>&1
echo done > r10b2_done.flag
