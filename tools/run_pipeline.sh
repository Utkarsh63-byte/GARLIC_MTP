#!/bin/zsh
# Run the authors' preprocessing (fixed copy) for one dataset.
# Usage: run_pipeline.sh CITY WORKDIR setup            -> copy the code, make the zones (07, 09)
#        run_pipeline.sh CITY WORKDIR day YYYYMMDD ... -> per-day scripts 00 03 04 05 14 15 16 17
#        run_pipeline.sh CITY WORKDIR combine          -> script 20
# Arguments of the dataset: data/CITY/preprocess_args.txt (written by tools/dataset_args.py).
# Logs: runs/pipeline_CITY/<day>_<script>.log and progress.txt (exit code and seconds per step).
set -u
R=/Users/utkarshpandey/Desktop/garlic_RL/repro_v2
CITY=$1; W=$2; MODE=$3; shift 3
ARGS=(${=$(cat $R/data/$CITY/preprocess_args.txt)})
LOG=$R/runs/pipeline_$CITY
mkdir -p $LOG
export PYTHONPATH=$W PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
step() {   # env tag script [extra args]
  local py=$R/envs/$1/bin/python tag=$2 s=$3; shift 3
  local t0=$(date +%s)
  (cd $W/preprocess && $py -u $s $ARGS "$@" > $LOG/${tag}_${s%.py}.log 2>&1)
  local rc=$?
  echo "$tag $s exit=$rc $(( $(date +%s) - t0 ))s" >> $LOG/progress.txt
  return $rc
}
case $MODE in
  setup)
    mkdir -p $W && rsync -a --exclude .git --exclude '__pycache__' --exclude 'data.zip' $R/code/GARLIC/ $W/
    mkdir -p $W/data/preprocess $W/data/taxi_zones/hg2 $W/data/taxi_zones/hg5 $W/data/taxi_zones/hg10 $W/data/hangzhou $W/logs/pic
    echo "code: $(git -C $R/code/GARLIC rev-parse --short HEAD) copied to $W" >> $LOG/progress.txt
    step gdal setup 07.hexagon_grids_generate.py || exit 1
    step garlic setup 09.adjacency_zones_relation_find.py || exit 1
    ;;
  day)
    for d in "$@"; do
      for s in 00.taxi_id_file.py 03.data_filter.py 04.demand_data_selection.py 05.time_format_change.py \
               14.demand_graph.py 15.data_sample.py 16.sample_trajectory.py 17.sample_graph.py; do
        step garlic $d $s --table taxi_run_$d || { echo "FAILED $d $s" >> $LOG/progress.txt; exit 1; }
      done
    done
    ;;
  combine)
    step garlic combine 20.multi_days_data_combine.py || exit 1
    ;;
esac
