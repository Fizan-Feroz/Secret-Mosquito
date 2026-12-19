#!/bin/bash
cd /c/Projects/Mosquito-FIzan
PY=.venv/Scripts/python.exe
$PY r15_ft.py --tag f4_s0 --K 2 --epochs 4 --seed 0 > r16_f4_s0.log 2>&1
$PY r15_ft.py --tag f4_s1 --K 2 --epochs 4 --seed 1 > r16_f4_s1.log 2>&1
echo done > r16b_done.flag
