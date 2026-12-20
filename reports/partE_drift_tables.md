Weather is missing in 193 of 9,568 reference training rows and 46 of 2,392 reference test rows (treated as its own category). Shifted copy: `distance_km` + 4 and heavy_rain raised from 184 to 598 of 2,392 rows (exactly 25 percent rounded to a whole row; 414 rows relabelled at random, seed 42).

**(a) Reference (data/train.csv) vs data/test.csv**

| feature | model feature? | bins used | KS statistic | KS p-value | PSI | status |
|---|---|---|---|---|---|---|
| items | yes | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | yes | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | yes | 10 | 0.0142 | 0.8471 | 0.0031 | no drift |
| prep_time_min | not a model feature | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | not a model feature | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | yes | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather (4 categories incl. missing) | yes | 4 |  |  | 0.0007 | no drift |

**(b) Reference vs the shifted test copy**

| feature | model feature? | bins used | KS statistic | KS p-value | PSI | status |
|---|---|---|---|---|---|---|
| items | yes | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | yes | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | yes | 10 | 0.6178 | 0.0000 | 4.8945 | SIGNIFICANT drift |
| prep_time_min | not a model feature | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | not a model feature | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | yes | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather (4 categories incl. missing) | yes | 4 |  |  | 0.2326 | SIGNIFICANT drift |

