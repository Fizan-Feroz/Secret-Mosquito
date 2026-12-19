set -e
P=./.venv/Scripts/python
for s in 0 1 2; do
  $P probe.py --mode test --mmd 0 --noise 0 --seed $s --tag best_mmd0_n0 2>&1 | grep -v Warning
  $P probe.py --mode test --mmd 0.25 --noise 0.05 --seed $s --tag paper_mmd0.25_n0.05 2>&1 | grep -v Warning
  $P probe.py --mode test --arch linear --mmd 0 --noise 0 --fdrop 0 --seed $s --tag linear 2>&1 | grep -v Warning
done
echo TEST_DONE
