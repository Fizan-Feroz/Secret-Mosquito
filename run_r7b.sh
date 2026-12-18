#!/bin/bash
# Round 7 chain B: self-training on the A-best transductive MMD weight, then the stack of A-best settings.
cd /c/Projects/Mosquito-FIzan
PY=.venv/Scripts/python.exe
R="$PY r7_train.py --feat pool_max --mmd 1.0 --width 512 --ensemble 3 --seed 0"
$R --tag s3_st --tmmd 0.25 --selftrain 2 --step 3 > s3_st.log 2>&1
$R --tag s5_dk8_t025 --std domain --testcl 8 --testsrc dom --tmmd 0.25 --step 5 > s5_dk8_t025.log 2>&1
$PY r7_post.py --name s2_dom_dk8 --tags s2_dom_dk8 --step 4 --methods lame5@0.1 lame10@0.1 > post_dk8.log 2>&1
$PY r7_post.py --name s5_dk8_t025 --tags s5_dk8_t025 --step 5 --methods lame5@0.1 lame10@0.1 > post_s5.log 2>&1
echo done > r7b_done.flag
