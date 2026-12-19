#!/bin/bash
cd /c/Projects/Mosquito-FIzan
PY=.venv/Scripts/python.exe
$PY r15_ft.py --tag m4_s0 --K 2 --epochs 4 --seed 0 --mimic > r16_m4_s0.log 2>&1
$PY r15_ft.py --tag m4_s1 --K 2 --epochs 4 --seed 1 --mimic > r16_m4_s1.log 2>&1
$PY r15_ft.py --tag f4_s2 --K 2 --epochs 4 --seed 2 > r16_f4_s2.log 2>&1
echo done > r16a_done.flag
