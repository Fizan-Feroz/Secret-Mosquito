#!/bin/bash
# Round 7 chain A: REF members, REF post-hoc methods, step 2 (standardisation), step 3 (transductive MMD).
cd /c/Projects/Mosquito-FIzan
PY=.venv/Scripts/python.exe
R="$PY r7_train.py --feat pool_max --mmd 1.0 --width 512 --ensemble 3 --seed 0"
$R --tag ref_ep60 --epochs 60 --step REF > ref_ep60.log 2>&1
$R --tag ref_w1024 --width 1024 --step REF > ref_w1024.log 2>&1
$PY r7_post.py --name REF --tags ref_coral ref_ep60 ref_w1024 --step 1 --base_row --methods la0.5 la1 bcts em lame5 lame10 > post_ref.log 2>&1
$R --tag s2_none --step 2 > s2_none.log 2>&1
$R --tag s2_global --std global --step 2 > s2_global.log 2>&1
$R --tag s2_dom_k5 --std domain --testcl 5 --step 2 > s2_dom_k5.log 2>&1
$R --tag s2_dom_k8 --std domain --testcl 8 --step 2 > s2_dom_k8.log 2>&1
$R --tag s2_dom_dk5 --std domain --testcl 5 --testsrc dom --step 2 > s2_dom_dk5.log 2>&1
$R --tag s2_dom_dk8 --std domain --testcl 8 --testsrc dom --step 2 > s2_dom_dk8.log 2>&1
$R --tag s3_t025 --tmmd 0.25 --step 3 > s3_t025.log 2>&1
$R --tag s3_t05 --tmmd 0.5 --step 3 > s3_t05.log 2>&1
echo done > r7a_done.flag
