P=./.venv/Scripts/python
for s in 0 1 2; do
  $P probe.py --mode val --mmd 0 --noise 0 --seed $s --tag P_A 2>&1 | grep -v Warning
  $P probe.py --mode val --mmd 0.25 --noise 0.05 --seed $s --tag P_D 2>&1 | grep -v Warning
  $P probe.py --mode val --arch linear --mmd 0 --noise 0 --fdrop 0 --seed $s --tag P_linear 2>&1 | grep -v Warning
done
echo PROXY_DONE
