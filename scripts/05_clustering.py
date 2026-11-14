"""P4: cluster airports into operational profiles with KMeans (scaled features, elbow + silhouette, PCA view).

Reads  data/processed/flights_2026_clean.parquet
Writes reports/airport_clusters.csv, reports/cluster_profiles.csv, reports/clustering_results.md, images/cluster_*.png

Run:  .venv/Scripts/python.exe scripts/05_clustering.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import CLEAN_PARQUET, IMAGES, REPORTS, SEED
from src.utils import log, need, timed

need(CLEAN_PARQUET, "Run scripts/02_quality_and_clean.py first.")
HUBS = ["ORD", "EWR", "IAH", "DEN", "SFO", "IAD", "LAX"]
MIN_FLIGHTS = 5_000          # about 20 departures a day over 8 months: enough for stable averages, still ~half of airports

cols = ["Origin", "DepDelay", "DepDel15", "TaxiOut", "Cancelled", "status", "WeatherDelay", "LateAircraftDelay",
        "CarrierDelay", "NASDelay", "SecurityDelay"]
df = pd.read_parquet(CLEAN_PARQUET, columns=cols)

with timed("airport feature table"):
    comp = df[df.status == "Completed"]
    g = comp.groupby("Origin", observed=True)
    causes = ["CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay"]
    cause_sum = comp.groupby("Origin", observed=True)[causes].sum()
    feat = pd.DataFrame({
        "flights": df.groupby("Origin", observed=True).size(),
        "avg_dep_delay": g.DepDelay.apply(lambda s: s.clip(-30, 180).mean()),      # clipped so a few 70-hour delays do not dominate
        "dep_delay_rate": g.DepDel15.mean(),
        "avg_taxi_out": g.TaxiOut.mean(),
        "cancel_rate": df.groupby("Origin", observed=True).Cancelled.mean(),
        "late_aircraft_share": cause_sum["LateAircraftDelay"] / cause_sum.sum(axis=1),
        "weather_share": cause_sum["WeatherDelay"] / cause_sum.sum(axis=1),
    })
    feat["log_volume"] = np.log10(feat.flights)
    n_all = len(feat)
    feat = feat[feat.flights >= MIN_FLIGHTS].dropna()
    log(f"{len(feat)} of {n_all} origin airports have at least {MIN_FLIGHTS:,} flights and complete features")

use = ["log_volume", "avg_dep_delay", "dep_delay_rate", "avg_taxi_out", "cancel_rate", "late_aircraft_share", "weather_share"]
Z = StandardScaler().fit_transform(feat[use])         # scaling matters: otherwise big-number features dominate the distances

with timed("choose k"):
    ks = list(range(2, 11))
    inertia, sil = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(Z)
        inertia.append(km.inertia_); sil.append(silhouette_score(Z, km.labels_))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(ks, inertia, marker="o"); axes[0].set_title("Elbow: inertia vs k"); axes[0].set_xlabel("k")
    axes[1].plot(ks, sil, marker="o", color="#F2546B"); axes[1].set_title("Silhouette score vs k"); axes[1].set_xlabel("k")
    plt.tight_layout(); plt.savefig(IMAGES / "cluster_elbow_silhouette.png", dpi=130); plt.close()
    log("k: inertia, silhouette\n" + "\n".join(f"{k}: {i:,.0f}, {s:.3f}" for k, i, s in zip(ks, inertia, sil)))
    # Honest rule: prefer a small, interpretable k (4-6) whose silhouette is close to the best one.
    cand = [(k, s) for k, s in zip(ks, sil) if 3 <= k <= 6]
    K = max(cand, key=lambda t: t[1])[0]
    log(f"Chosen k = {K} (best silhouette among k = 3..6; the overall best is k = {ks[int(np.argmax(sil))]})")

km = KMeans(n_clusters=K, n_init=50, random_state=SEED).fit(Z)
feat["cluster_id"] = km.labels_
zc = pd.DataFrame(km.cluster_centers_, columns=use)

TAGS = {"log_volume": ("high-volume", "small-volume"), "avg_dep_delay": ("high-delay", "punctual"),
        "dep_delay_rate": ("high-delay", "punctual"), "avg_taxi_out": ("long-taxi", "short-taxi"),
        "cancel_rate": ("cancellation-prone", "stable"), "late_aircraft_share": ("propagation-heavy", "local-cause"),
        "weather_share": ("weather-exposed", "weather-light")}
ACTION = {"high-volume": "tight gate and turnaround management, protect the first wave of departures",
          "high-delay": "add schedule buffers in the worst hours and monitor departure delay hourly",
          "long-taxi": "ground-flow and departure sequencing work, watch taxi-out excess",
          "cancellation-prone": "keep spare aircraft and crew, decide cancellations early",
          "propagation-heavy": "break aircraft rotations earlier in the day, add buffer in tight turns",
          "weather-exposed": "pre-plan weather contingencies and recovery capacity",
          "punctual": "maintain; use as the benchmark", "small-volume": "light-touch monitoring",
          "stable": "routine monitoring", "short-taxi": "no ground congestion action", "local-cause": "look at local causes first",
          "weather-light": "weather is not the main driver"}


def name_cluster(row):
    """Name a cluster by its two most extreme features, skipping features that give the same tag twice."""
    tags = []
    for f in row.abs().sort_values(ascending=False).index:
        t = TAGS[f][0] if row[f] > 0 else TAGS[f][1]
        if t not in tags:
            tags.append(t)
        if len(tags) == 2:
            break
    return " / ".join(tags)


zc["cluster_name"] = zc[use].apply(name_cluster, axis=1)
feat["cluster_name"] = feat.cluster_id.map(zc.cluster_name)
raw_centres = feat.groupby("cluster_id")[use + ["flights"]].mean()
profile = raw_centres.join(zc.cluster_name).join(feat.groupby("cluster_id").size().rename("airports"))
profile["actions"] = [", ".join(dict.fromkeys(ACTION[t.strip()] for t in n.split("/"))) for n in profile.cluster_name]
profile["ua_hubs"] = [", ".join(h for h in HUBS if h in feat.index and feat.loc[h, "cluster_id"] == c) for c in profile.index]
profile.round(3).to_csv(REPORTS / "cluster_profiles.csv")
feat.round(4).to_csv(REPORTS / "airport_clusters.csv")

pca = PCA(n_components=2, random_state=SEED).fit(Z)
P = pca.transform(Z)
feat["pca_x"], feat["pca_y"] = P[:, 0], P[:, 1]
feat.round(4).to_csv(REPORTS / "airport_clusters.csv")
fig, ax = plt.subplots(figsize=(9, 7))
for c, grp in feat.groupby("cluster_id"):
    ax.scatter(grp.pca_x, grp.pca_y, s=40, label=f"{c}: {zc.cluster_name[c]} ({len(grp)})", alpha=0.8)
for h in HUBS:
    if h in feat.index:
        ax.annotate(h, (feat.loc[h, "pca_x"], feat.loc[h, "pca_y"]), fontsize=9, weight="bold")
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%} of variance)"); ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
ax.set_title("Airport operational profiles (KMeans clusters shown in PCA space; UA hubs labelled)"); ax.legend(fontsize=7, loc="best")
plt.tight_layout(); plt.savefig(IMAGES / "cluster_pca.png", dpi=130); plt.close()

md = ["# Airport clustering (KMeans)", "",
      f"- {len(feat)} airports with at least {MIN_FLIGHTS:,} flights (about 20 departures a day); features: {', '.join(use)}, standardised.",
      f"- k chosen = {K} by silhouette among 3-6 (elbow and silhouette charts in images/cluster_elbow_silhouette.png). "
      "Clusters are a thinking tool, not a truth: the silhouette scores are modest and a different k would also be defensible.",
      f"- The two PCA axes explain {pca.explained_variance_ratio_.sum():.0%} of the variance (PCA is only used to draw the clusters in 2D).", "",
      "| Cluster | Name | Airports | UA hubs | Avg dep delay rate | Avg taxi-out | Cancel rate | Typical action |", "|---|---|---|---|---|---|---|---|"]
for c, r in profile.iterrows():
    md.append(f"| {c} | {r.cluster_name} | {int(r.airports)} | {r.ua_hubs or '-'} | {r.dep_delay_rate:.1%} | {r.avg_taxi_out:.1f} | {r.cancel_rate:.2%} | {r.actions} |")
(REPORTS / "clustering_results.md").write_text("\n".join(md), encoding="utf-8")
log("\n".join(md))
