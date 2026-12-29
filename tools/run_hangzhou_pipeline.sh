#!/bin/zsh
# Hangzhou preprocessing: setup + day 1 (writes the fixed car list), then days 2-30 in three worker
# copies (the scripts keep intermediate files in ../data/preprocess, so each worker needs its own
# copy), then gather the per-day folders into the main copy and combine (script 20).
# Usage: run_hangzhou_pipeline.sh [skip-first]   (skip-first: setup and day 1 are already done)
R=/Users/utkarshpandey/Desktop/garlic_RL/repro_v2
P=$R/tools/run_pipeline.sh
M=$R/work/hangzhou/GARLIC
if [[ ${1:-} != skip-first ]]; then
  $P hangzhou $M setup || exit 1
  $P hangzhou $M day 20170901 || exit 1
fi
for w in 1 2 3; do
  mkdir -p $R/work/hangzhou_w$w/GARLIC
  rsync -a $M/ $R/work/hangzhou_w$w/GARLIC/
done
days=($(for d in $(seq 2 30); do printf "201709%02d " $d; done))
$P hangzhou $R/work/hangzhou_w1/GARLIC day ${days[1,10]} &
$P hangzhou $R/work/hangzhou_w2/GARLIC day ${days[11,20]} &
$P hangzhou $R/work/hangzhou_w3/GARLIC day ${days[21,29]} &
wait
for w in 1 2 3; do
  for d in $R/work/hangzhou_w$w/GARLIC/data/preprocess/09[0-9][0-9](N/); do cp -R $d $M/data/preprocess/; done
done
ls -d $M/data/preprocess/09[0-9][0-9](N/) | wc -l
$P hangzhou $M combine || exit 1
echo ALL_DONE
