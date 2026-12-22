#!/bin/bash
cd /c/Projects/Mosquito-FIzan
until [ -f data/bm_fbank/train_rest.done ]; do sleep 5; done
.venv/Scripts/python.exe r17_ft.py --tag full2 --K 2 --epochs 2 --lr_bb 1e-5 --seed 0 >> r17_full2.log 2>&1
