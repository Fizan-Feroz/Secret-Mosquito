#!/bin/bash
cd /c/Projects/Mosquito-FIzan
PY=.venv/Scripts/python.exe
$PY r14_lodo.py cell5 --rw cell --wcap 5 > r14_cell5.log 2>&1
$PY r14_lodo.py dom20 --rw domain --wcap 20 > r14_dom20.log 2>&1
$PY r14_lodo.py grl03 --grl 0.3 > r14_grl03.log 2>&1
$PY r14_lodo.py grl10 --grl 1.0 > r14_grl10.log 2>&1
$PY r14_lodo.py pz --pz > r14_pz.log 2>&1
echo done > r14_done.flag
