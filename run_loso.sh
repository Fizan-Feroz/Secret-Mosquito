P=./.venv/Scripts/python
for s in 0 1 2; do
  $P probe.py --mode loso --mmd 0 --noise 0 --seed $s --tag A_mmd0 2>&1 | grep -v Warning
  $P probe.py --mode loso --mmd 1.0 --noise 0 --seed $s --tag B_mmd1 2>&1 | grep -v Warning
  $P probe.py --mode loso --mmd 0.25 --noise 0 --seed $s --tag C_mmd025 2>&1 | grep -v Warning
  $P probe.py --mode loso --mmd 0.25 --noise 0.05 --seed $s --tag D_paper 2>&1 | grep -v Warning
  $P probe.py --mode loso --mmd 0.25 --coral 1 --supcon 0.5 --genus 0.5 --noise 0.05 --seed $s --tag E_fullmix 2>&1 | grep -v Warning
done
echo LOSO_DONE
