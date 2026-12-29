# Columns of the two datasets: what is real, what is synthesized, and the assumption behind it

Both datasets use the same layout (written by `tools/gen/simulate_fleet.py` into `<city>.sqlite`):
- one GPS table per day `taxi_run_YYYYMMDD(PLA_NO, LONGI, LATI, GPS_TIME, RUN_STATUS, ORDER_ID, FARE)`;
  the first five columns are the ones the released preprocessing reads; ORDER_ID and FARE are added
  (FARE is read by preprocess/15 with `--fare-source column`);
- one `orders` table.

## Manhattan (semi-synthetic): real NYC TLC 2018 trips + synthesized vehicles
| Column | Source | How / assumption |
|---|---|---|
| orders.REQUEST_TIME | synthesized | real pick-up time minus 4 min: the moment a driver could see the hail (assumption) |
| orders.PICKUP_TIME, DROPOFF_TIME | **real** | tpep_pickup/dropoff_datetime of the trip (Tue 24 Apr 2018, 17:00-21:00) |
| orders.PU_ZONE, DO_ZONE | **real** | TLC zone IDs; only zones south of 60th St (38 zones, 23.0 km2) |
| orders.PU_LONGI/LATI, DO_LONGI/LATI | synthesized | uniform points inside the real zones; of 40 random pairs, the pair whose street-grid distance is closest to (and not above) the real trip distance |
| orders.ROUTE_KM | synthesized | street-grid route between the two points, stretched by a detour to the real taximeter distance when that is longer |
| orders.TRIP_DISTANCE_KM_REAL | **real** | trip_distance (miles x 1.609) |
| orders.FARE, TOTAL_AMOUNT, PASSENGER_COUNT | **real** | fare_amount, total_amount, passenger_count |
| orders.OFFERED | synthesized | a real trip is open to our 350 drivers with probability 0.6 (the real trips were served by the whole yellow-cab fleet, 13,587 cabs, Schaller 2017 p. 9, not by 350 taxis); tuned only on the occupancy target |
| orders.PLA_NO, SERVED | synthesized | the driver who took the trip in the simulation (trips chained into shifts) |
| GPS.PLA_NO | synthesized | 350 drivers NYT0001-NYT0350 (paper Table 2: 350 taxis) |
| GPS.GPS_TIME | synthesized | every 60 s while on duty (paper Table 2: 84,000 records / 350 taxis / 240 min) |
| GPS.LONGI, LATI | synthesized | loaded: along the trip route at the real trip's speed; empty: drive to a familiar place or towards recent demand, wait, drive to the next pick-up; Manhattan grid geometry (avenues 29 deg east of north); GPS noise 5 m |
| GPS.RUN_STATUS | synthesized | 2 between real pick-up and drop-off, 1 otherwise |
| GPS.ORDER_ID, FARE | synthesized link | the order in progress and its real fare |
| vehicles.json habits | synthesized | each driver: home place (a real pick-up place), 3 favourite places within 1.0 km of home, habit strength ~ Beta(8, 1.5) (mean 0.84); with that probability the driver returns to a favourite place when empty and passes on 99% x habit of requests away from it (within 500 m counts as familiar) |
| vehicles.json duty | synthesized | 50% on duty at 17:00, the others start uniformly by 18:30; 15% stop between 19:00 and 21:00 (night shift starting at the 17:00 shift change: assumption) |

## Hangzhou (fully synthetic)
| Column | How / assumption |
|---|---|
| area | 30 x 30 km (900 km2, paper Table 2) centred on the centre of the released config.py box (30.2615 N, 120.186 E) |
| vehicles | 1,000 (paper: 9,041; cut for disk and CPU), plates 浙AT + 4 characters, 30 days from 1 Sep 2017 (paper: 30 days; code tables taxi_run_201709DD) |
| orders.REQUEST_TIME | 44 requests per vehicle-day (paper 55.8 = 15,144,840 / 30 / 9,041; lowered because with 55.8 the vehicles were 71-75% occupied against the published 55-65%); weekday and weekend hourly profiles with morning and evening peaks (assumption); weekends 8% fewer |
| orders.PU / DO points | mixture of 8 demand centres (real district names only as anchors: Wulin/West Lake, Qianjiang New City, East Station, Binjiang, Xixi, Gongshu north, east, south) + 20% uniform background; mornings start more often in residential centres, evenings in business centres; straight-line length log-normal, median 4.2 km (assumption) |
| orders.ROUTE_KM | straight line x 1.35 (loaded circuity, Murashkin and Geroliminis 2015) |
| orders.PICKUP_TIME, DROPOFF_TIME | simulated: matching to the nearest willing empty vehicle within 1.2 km (paper App. E: nearest empty vehicle), requests expire after 10 min (assumption); trip time = route / speed of the hour |
| orders.FARE | released code's tariff on the route length: 13 yuan up to 3 km, +2.5/km to 10 km, +3.75/km after |
| GPS.GPS_TIME | every 30 s while on duty (paper Table 2) |
| GPS.LONGI, LATI | as Manhattan, with straight routes bent to the circuity (loaded 1.35, empty 1.77) instead of a street grid; speeds by hour 22-40 km/h (peak 22-23, assumption calibrated to the published peak speeds) |
| GPS.RUN_STATUS, ORDER_ID, FARE | as Manhattan |
| vehicles.json habits | home = a request place; 2 favourite places within 2 km of home; habit ~ Beta(8, 1.5); familiar = within 3 km of a favourite place; passes on 99% x habit of requests away from it and 90% x habit of trips ending away from it; waits about 40 min at a favourite place |
| vehicles.json duty | personal start time (60% day shift 5:30-8:00, 40% afternoon 13:00-16:30), 10-13.5 h, +-30 min a day, a 40-60 min meal break with the GPS off, about one day off in 12 (assumptions) |

## Realism rounds
Manhattan: rounds r1-r6b in `data/manhattan/rounds` (summary.txt); final = r6b settings.
Hangzhou: pilots p1-p7 (3 days each) in `data/hangzhou/rounds` (summary.txt); final = p6b settings over 30 days.
No setting was changed because of a model score: all rounds were run before any model was trained.
