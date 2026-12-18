#!/bin/bash
cd /c/Projects/Mosquito-FIzan
B=".venv/Scripts/python.exe r7_train.py --feat pool_max --mmd 1.0 --width 512 --coral 0.5 --ensemble 3 --seed 0 --step 11 --also_view wh"
$B --dshift 1.0 --dshift_species 3,4,5 --tag ds_345_1 > ds1.log 2>&1
$B --dshift 1.0 --dshift_species 4,5 --tag ds_45_1 > ds2.log 2>&1
$B --dshift 0.5 --dshift_species 3,4,5 --tag ds_345_h > ds3.log 2>&1
$B --dshift 1.5 --dshift_species 3,4,5 --tag ds_345_15 > ds4.log 2>&1
echo done > r11_done.flag
