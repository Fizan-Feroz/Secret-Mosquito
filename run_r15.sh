#!/bin/bash
cd /c/Projects/Mosquito-FIzan
PY=.venv/Scripts/python.exe
$PY r15_ft.py --tag m_K2 --K 2 --mimic > r15_m_K2.log 2>&1
$PY r15_ft.py --tag m_K4 --K 4 --mimic > r15_m_K4.log 2>&1
$PY r15_ft.py --tag m_K4_lr3 --K 4 --lr_bb 3e-5 --mimic > r15_m_K4_lr3.log 2>&1
echo done > r15_mimic_done.flag
