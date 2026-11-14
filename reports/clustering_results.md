# Airport clustering (KMeans)

- 120 airports with at least 5,000 flights (about 20 departures a day); features: log_volume, avg_dep_delay, dep_delay_rate, avg_taxi_out, cancel_rate, late_aircraft_share, weather_share, standardised.
- k chosen = 5 by silhouette among 3-6 (elbow and silhouette charts in images/cluster_elbow_silhouette.png). Clusters are a thinking tool, not a truth: the silhouette scores are modest and a different k would also be defensible.
- The two PCA axes explain 66% of the variance (PCA is only used to draw the clusters in 2D).

| Cluster | Name | Airports | UA hubs | Avg dep delay rate | Avg taxi-out | Cancel rate | Typical action |
|---|---|---|---|---|---|---|---|
| 0 | small-volume / cancellation-prone | 43 | - | 21.4% | 16.5 | 2.82% | light-touch monitoring, keep spare aircraft and crew, decide cancellations early |
| 1 | punctual / stable | 41 | IAD, LAX | 19.0% | 15.8 | 1.30% | maintain; use as the benchmark, routine monitoring |
| 2 | high-delay / high-volume | 24 | IAH, DEN, SFO | 27.4% | 17.3 | 1.78% | add schedule buffers in the worst hours and monitor departure delay hourly, tight gate and turnaround management, protect the first wave of departures |
| 3 | long-taxi / cancellation-prone | 7 | ORD, EWR | 24.7% | 24.9 | 4.40% | ground-flow and departure sequencing work, watch taxi-out excess, keep spare aircraft and crew, decide cancellations early |
| 4 | weather-exposed / local-cause | 5 | - | 25.5% | 18.5 | 2.88% | pre-plan weather contingencies and recovery capacity, look at local causes first |