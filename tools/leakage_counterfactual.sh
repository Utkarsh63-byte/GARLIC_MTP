#!/bin/zsh
# Test B of the leakage check (Manhattan): move one car's GPS points in window t+1 by 500 m to the east
# in a copy of the raw data, run the whole preprocessing again on that copy, and compare.
# Usage: leakage_counterfactual.sh CAR_INDEX STEP
set -e
R=/Users/utkarshpandey/Desktop/garlic_RL/repro_v2
CAR=$1; T=$2
D=$R/checks/leak_cf
rm -rf $D && mkdir -p $D
cp $R/data/manhattan/raw/manhattan.sqlite $D/manhattan_changed.sqlite
PLATE=$($R/envs/garlic/bin/python -c "
import pickle; print(pickle.load(open('$R/work/manhattan/GARLIC/data/preprocess/tmp_carIDs.pkl','rb'))[$CAR])")
$R/envs/tools/bin/python - $D/manhattan_changed.sqlite $PLATE $T <<'EOF'
import sqlite3, sys
from pyproj import Transformer
db, plate, t = sys.argv[1], sys.argv[2], int(sys.argv[3])
fwd = Transformer.from_crs('EPSG:4326', 'EPSG:32618', always_xy=True)
inv = Transformer.from_crs('EPSG:32618', 'EPSG:4326', always_xy=True)
c = sqlite3.connect(db)
s0 = 61200 + (t + 1) * 60
lo, hi = '2018-04-24 %02d:%02d:%02d' % (s0 // 3600, s0 % 3600 // 60, s0 % 60), '2018-04-24 %02d:%02d:%02d' % ((s0 + 60) // 3600, (s0 + 60) % 3600 // 60, (s0 + 60) % 60)
rows = c.execute("select rowid, LONGI, LATI from taxi_run_20180424 where PLA_NO = ? and GPS_TIME >= ? and GPS_TIME < ?", (plate, lo, hi)).fetchall()
for rid, lon, lat in rows:
    x, y = fwd.transform(lon, lat)
    nlon, nlat = inv.transform(x + 500, y)
    c.execute("update taxi_run_20180424 set LONGI = ?, LATI = ? where rowid = ?", (round(nlon, 6), round(nlat, 6), rid))
c.commit()
print('changed', len(rows), 'GPS rows of', plate, 'between', lo, 'and', hi)
EOF
mkdir -p $R/work/manhattan_cf
rsync -a --delete $R/work/manhattan/GARLIC/ $R/work/manhattan_cf/GARLIC/
rm -rf $R/work/manhattan_cf/GARLIC/data/preprocess/0424 $R/work/manhattan_cf/GARLIC/data/hangzhou/*
cd $R/work/manhattan_cf/GARLIC/preprocess
ARGS=(${=$(cat $R/data/manhattan/preprocess_args.txt | sed "s#$R/data/manhattan/raw/manhattan.sqlite#$D/manhattan_changed.sqlite#")})
export PYTHONPATH=.. PYTHONDONTWRITEBYTECODE=1
for s in 00.taxi_id_file.py 03.data_filter.py 04.demand_data_selection.py 05.time_format_change.py 14.demand_graph.py 15.data_sample.py 16.sample_trajectory.py 17.sample_graph.py; do
  $R/envs/garlic/bin/python $s $ARGS --table taxi_run_20180424 > $D/${s%.py}.log 2>&1
done
$R/envs/garlic/bin/python 20.multi_days_data_combine.py $ARGS > $D/20.log 2>&1
$R/envs/garlic/bin/python $R/tools/leakage_test.py B $R/work/manhattan/GARLIC/data/hangzhou $R/work/manhattan_cf/GARLIC/data/hangzhou $CAR $T | tee $D/result.json
