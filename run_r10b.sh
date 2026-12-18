#!/bin/bash
cd /c/Projects/Mosquito-FIzan
B=".venv/Scripts/python.exe r7_train.py --feat pool_max --mmd 1.0 --width 512 --coral 0.5 --ensemble 3 --seed 0 --step 10b"
$B --reweight class --tag w_class > w_class.log 2>&1
$B --reweight cell --wcap 20 --tag w_cell20 > w_cell20.log 2>&1
$B --reweight cell --wcap 100 --tag w_cell100 > w_cell100.log 2>&1
$B --focal 2 --tag w_focal2 > w_focal2.log 2>&1
$B --reweight cell --wcap 20 --focal 2 --tag w_cell20_focal2 > w_cell20_focal2.log 2>&1
echo done > r10b_done.flag
