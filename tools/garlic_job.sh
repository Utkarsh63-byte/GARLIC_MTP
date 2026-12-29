#!/bin/zsh
# One GARLIC run: train in a private copy of the dataset's work folder, then score the validation part at
# the listed epochs, pick the epoch with the lowest validation Error (code formula), and score the test
# part at that epoch and at the last epoch. The selection rule is fixed before any test score is seen.
# Usage: garlic_job.sh CITY NAME SLOT EPOCHS "EVAL_EPOCHS" [training arguments...]
set -u
R=/Users/utkarshpandey/Desktop/garlic_RL/repro_v2
CITY=$1 NAME=$2 SLOT=$3 EPOCHS=$4 EVALS=$5; shift 5
W=$R/work/${CITY}_slot$SLOT/GARLIC
OUT=$R/runs/$CITY/$NAME
mkdir -p $OUT $R/work/${CITY}_slot$SLOT
# lock: a second queue may reach the same job; only one process may run it
if ! mkdir $OUT/.running 2>/dev/null; then echo "$NAME is being run by another process; skipped"; exit 0; fi
trap 'rmdir $OUT/.running 2>/dev/null' EXIT
rsync -a --delete --exclude 'logs/' $R/work/$CITY/GARLIC/ $W/
rsync -a --exclude '.git' --exclude '__pycache__' --exclude 'data.zip' --exclude 'data/' --exclude 'logs/' $R/code/GARLIC/ $W/
export PYTHONDONTWRITEBYTECODE=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python OMP_NUM_THREADS=${OMP_NUM_THREADS:-3}
mkdir -p $W/logs/param $W/logs/tensorboard
cd $W
echo "code $(git -C $R/code/GARLIC rev-parse --short HEAD), started $(date '+%F %T'), args: --epochs $EPOCHS $*" >> $OUT/job.txt
RESUME=()
if [[ -s $OUT/checkpoint.pt && ! -s $OUT/checkpoint_epoch$(printf %03d $EPOCHS).pt ]]; then
  E0=$($R/envs/garlic/bin/python -c "import torch; print(torch.load('$OUT/checkpoint.pt', map_location='cpu')['epoch'])")
  RESUME=(--resume-epoch $E0)
  echo "resuming after epoch $E0 (optimizer and schedule state restored; Python random state not saved)" >> $OUT/job.txt
fi
if [[ ! -s $OUT/checkpoint_epoch$(printf %03d $EPOCHS).pt ]]; then
  /usr/bin/time -l $R/envs/garlic/bin/python -u training_multicar.py --cuda -1 --epochs $EPOCHS --split 0.6,0.3,0.1 \
      --save-dir $OUT "$@" $RESUME >> $OUT/train.log 2>> $OUT/train.err || { echo "training failed" >> $OUT/job.txt; exit 1; }
fi
for e in ${=EVALS}; do
  [[ -s $OUT/eval_val_epoch$(printf %03d $e).json ]] || $R/envs/garlic/bin/python evaluate.py --run-dir $OUT --epoch $e --part val > /dev/null 2>> $OUT/eval.err
done
BEST=$($R/envs/garlic/bin/python -c "
import json, sys
eps = [int(e) for e in '$EVALS'.split()]
err = {e: json.load(open('$OUT/eval_val_epoch%03d.json' % e))['error_code'] for e in eps}
print(min(eps, key=lambda e: (err[e], e)))")
for e in $BEST $EPOCHS; do
  [[ -s $OUT/eval_test_epoch$(printf %03d $e).json ]] || $R/envs/garlic/bin/python evaluate.py --run-dir $OUT --epoch $e --part test > /dev/null 2>> $OUT/eval.err
done
echo "best validation epoch $BEST; finished $(date '+%F %T')" >> $OUT/job.txt
