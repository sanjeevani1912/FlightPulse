# EDA: top insights (every number computed by scripts/03_eda.py)

1. Across all 13 carriers 23.6% of completed flights arrived 15+ minutes late and 2.2% of scheduled flights were cancelled; UA: 21.7% late, 1.2% cancelled.
2. A delayed flight arrives on average 74 minutes late but the median is 43: a few very long delays pull the mean up, so use medians for typical severity.
3. Departure delay rate rises from 11.0% for 05:00-09:59 departures to 37.5% at 20:00 (all carriers), and late-aircraft delay is 20% of delay minutes in the morning versus 48% in the evening: delays propagate down the aircraft's day.
4. Month 7 had the highest departure delay rate (29.3%) and month 2 the lowest (20.1%); Sun is the worst weekday.
5. UA's raw departure delay rate is 19.6% (rank 4 of 13 from best). Compared with what all carriers achieve at the same airports and hours it is 0.85x the expected rate, so raw rankings partly reflect where and when each carrier flies.
6. Among UA hubs, ORD has the lowest departure on-time share (75.2%) and LAX the highest (84.3%); EWR has the highest cancellation rate (2.81%); average taxi-out is longest at ORD (30.5 min).
7. Of 1448 routes with at least 1,000 flights, the worst is BUR-SFO (46.4% late arrivals) and the best is SGU-SLC (7.9%); small routes are excluded because 3 flights with 1 delay would look like 33%.
8. Late-arriving aircraft cause 40.0% of delay minutes, carrier issues 32.9%, airport/air-traffic (NAS) 20.5%, weather 6.4%, security 0.15%. Cause minutes exist only for flights that arrived 15+ minutes late.
9. Distance has no simple effect on departure delays: the rate is highest for distance group 5 (25.7%), lowest for group 10 (21.9%), and almost identical for the shortest (22.1%) and longest (22.1%) groups.
10. Arrival delay is almost the same thing as departure delay (correlation 0.97), which is why Model B, that knows the departure delay, is so much stronger than Model A.
11. 67% of 103,925 cancellations were coded 'B weather'. The worst single day was 2026-01-25 with 46.5% of flights cancelled (8,681 flights); NK has the highest cancellation rate (7.5%).

Charts are in `images/eda_*.png`, tables in `reports/eda_*.csv`.
Caveats: one year of data (Jan-Aug 2026), no weather data, correlation is not causation, and flights on the same day and airport are not independent observations.