# Model A explanations

## Global importance (mean |SHAP|)
```
                   feature  mean_abs_shap
            sched_dep_hour         0.2671
origin_hour_delay_rate_28d         0.2425
      route_delay_rate_30d         0.1764
      origin_delay_rate_1d         0.1614
    carrier_delay_rate_30d         0.1603
     network_delay_rate_1d         0.1250
            sched_arr_hour         0.1156
              carrier_code         0.1050
               day_of_week         0.0862
                     month         0.0840
```

## correct high-risk
WN ATL-LAS on 2026-07-20, scheduled hour 20; predicted risk 90.4%; actual: delayed 15+ min.
Top contributions: network_delay_rate_1d +0.64; carrier_delay_rate_30d +0.54; origin_delay_rate_1d +0.44; origin_hour_delay_rate_28d +0.34; route_delay_rate_30d +0.26; sched_dep_hour +0.23; carrier_code +0.22; month +0.20

## false alarm
WN DCA-DAL on 2026-08-04, scheduled hour 20; predicted risk 88.1%; actual: on time.
Top contributions: route_delay_rate_30d +0.58; origin_hour_delay_rate_28d +0.53; origin_delay_rate_1d +0.50; carrier_delay_rate_30d +0.45; network_delay_rate_1d +0.41; sched_dep_hour +0.28; origin_cancel_rate_7d +0.23; day_of_week -0.19

## missed delay
WN SJC-LGB on 2026-07-08, scheduled hour 6; predicted risk 4.1%; actual: delayed 15+ min.
Top contributions: sched_dep_hour -0.80; origin_hour_delay_rate_28d -0.49; sched_arr_hour -0.25; carrier_delay_rate_30d +0.17; origin_delay_rate_1d -0.14; day_of_month -0.11; carrier_code -0.10; month +0.09
