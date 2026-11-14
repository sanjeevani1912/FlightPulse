# Model B explanations

## Global importance (mean |SHAP|)
```
               feature  mean_abs_shap
             dep_delay         3.1217
              distance         0.6546
           crs_elapsed         0.6176
              taxi_out         0.4718
       taxi_out_excess         0.4485
             dest_code         0.1759
carrier_delay_rate_30d         0.1440
          carrier_code         0.1329
       wheels_off_hour         0.1236
     origin_flights_7d         0.1215
```

## correct high-risk
WN CLT-BNA on 2026-07-21, scheduled hour 20; predicted risk 100.0%; actual: delayed 15+ min.
Top contributions: dep_delay +8.36; taxi_out +3.69; crs_elapsed +2.75; taxi_out_excess +2.39; distance -0.96; carrier_delay_rate_30d +0.48; dest_code +0.26; origin_delay_rate_7d -0.16

## false alarm
DL MIA-JFK on 2026-07-25, scheduled hour 15; predicted risk 99.8%; actual: on time.
Top contributions: dep_delay +8.03; crs_elapsed -0.72; taxi_out_excess -0.40; distance +0.22; taxi_out -0.16; month +0.13; sched_dep_hour +0.12; origin_delay_rate_7d -0.08

## missed delay
AA CHS-CLT on 2026-08-26, scheduled hour 14; predicted risk 0.2%; actual: delayed 15+ min.
Top contributions: dep_delay -2.48; distance -1.25; crs_elapsed +0.68; taxi_out -0.67; taxi_out_excess -0.49; dest_code -0.38; origin_flights_7d +0.18; network_delay_rate_1d -0.18
