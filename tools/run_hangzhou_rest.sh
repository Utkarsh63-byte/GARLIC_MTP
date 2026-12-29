#!/bin/zsh
# Re-run the Hangzhou days that had not been processed when script 16 failed (see the work log),
# with the fixed script 16, then gather the per-day folders and combine.
R=/Users/utkarshpandey/Desktop/garlic_RL/repro_v2
P=$R/tools/run_pipeline.sh
M=$R/work/hangzhou/GARLIC
# days 1-6 had finished (script 16 gives the same output there: no window had a partial zone ID)
$P hangzhou $R/work/hangzhou_w1/GARLIC day 20170907 20170908 20170909 20170910 20170911 &
$P hangzhou $R/work/hangzhou_w2/GARLIC day 20170912 20170913 20170914 20170915 20170916 20170917 20170918 20170919 20170920 20170921 &
$P hangzhou $R/work/hangzhou_w3/GARLIC day 20170922 20170923 20170924 20170925 20170926 20170927 20170928 20170929 20170930 &
wait
for w in 1 2 3; do
  for d in $R/work/hangzhou_w$w/GARLIC/data/preprocess/09[0-9][0-9](N/); do cp -R $d $M/data/preprocess/; done
done
echo "day folders: $(ls -d $M/data/preprocess/09[0-9][0-9](N/) | wc -l)"
$P hangzhou $M combine || exit 1
echo ALL_DONE
