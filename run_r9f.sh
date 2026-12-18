#!/bin/bash
cd /c/Projects/Mosquito-FIzan
P=".venv/Scripts/python.exe r9_bird.py --full --ensemble 3 --seed 0 --step 9e"
$P --tag bmF_coral_ep60 --coral 0.5 --epochs 60 > bmF1.log 2>&1
$P --tag bmF_coral_w1024 --coral 0.5 --width 1024 --epochs 30 > bmF2.log 2>&1
$P --tag bmF_mmd --coral 0 --epochs 30 > bmF3.log 2>&1
$P --tag catF_coral --concat --std global --coral 0.5 --epochs 30 > bmF4.log 2>&1
$P --tag catF_coral_w1024 --concat --std global --coral 0.5 --width 1024 --epochs 30 > bmF5.log 2>&1
echo done > r9f_done.flag
