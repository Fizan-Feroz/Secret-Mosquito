set -e
P=./.venv/Scripts/python
for m in 0 0.25 1.0; do for n in 0 0.05; do
  $P probe.py --mode val --mmd $m --noise $n --seed 0 --tag mlp_m${m}_n${n} 2>&1 | grep -v Warning
done; done
$P probe.py --mode val --arch linear --mmd 0 --noise 0 --fdrop 0 --seed 0 --tag linear 2>&1 | grep -v Warning
echo GRID_DONE
