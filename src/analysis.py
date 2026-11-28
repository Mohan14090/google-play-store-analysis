"""Google Play Store analysis - runs the full pipeline end to end.

Usage (from anywhere inside the repo):  python src/analysis.py
Outputs: data/processed/, reports/figures/, reports/tables/
The same code, with narrative and outputs, lives in notebooks/google_play_store_analysis.ipynb
"""
import os
os.environ.setdefault("MPLBACKEND", "Agg")  # save figures without opening windows


# ==============================================================================
# App Insights Unlocked: Google Play Store Analytics
# ==============================================================================


# ==============================================================================
# 1. Setup
# ==============================================================================

import warnings; warnings.filterwarnings("ignore")
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from scipy import stats

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({"figure.dpi": 100, "axes.titleweight": "bold", "axes.titlesize": 12})
BLUE, ORANGE, GREY = "#3b6ea8", "#e07b39", "#9aa5b1"

# Find the repo root (works from the root, /notebooks or /src)
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data" / "raw").exists())
RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
FIG, TAB = ROOT / "reports" / "figures", ROOT / "reports" / "tables"
for p in (PROC, FIG, TAB): p.mkdir(parents=True, exist_ok=True)

def save_fig(name):
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.show()

def show(df, n=None, **kw):
    print((df if n is None else df.head(n)).round(kw.pop("dec", 2)).to_string(**kw))


# ==============================================================================
# 2. Data cleaning & preprocessing
# ==============================================================================

raw = pd.read_csv(RAW / "googleplaystore.csv")
reviews_raw = pd.read_csv(RAW / "googleplaystore_user_reviews.csv")
print(f"Apps file    : {raw.shape[0]:,} rows x {raw.shape[1]} columns")
print(f"Reviews file : {reviews_raw.shape[0]:,} rows x {reviews_raw.shape[1]} columns\n")
print("Missing values per column (apps file):")
print(raw.isna().sum()[lambda s: s > 0].to_string())
print("\nDtypes before cleaning:")
print(raw.dtypes.to_string())

df = raw.copy()
log = {}

# 1) One row is shifted by a column (Category = "1.9", Rating = 19). It is corrupt, so drop it.
malformed = ~df["Category"].str.fullmatch(r"[A-Z_]+")
log["Malformed rows dropped"] = int(malformed.sum())
df = df[~malformed].copy()

# 2) Missing Type: infer from Price (price 0 -> Free)
miss_type = df["Type"].isna()
df.loc[miss_type, "Type"] = np.where(df.loc[miss_type, "Price"].eq("0"), "Free", "Paid")
log["Missing Type inferred from Price"] = int(miss_type.sum())

# 3) Convert data types
df["Reviews"] = df["Reviews"].astype(int)
df["Installs"] = df["Installs"].str.replace(r"[+,]", "", regex=True).astype(int)
df["Price"] = df["Price"].str.replace("$", "", regex=False).astype(float)

def parse_size(s):
    s = str(s).strip()
    if s.endswith("M"): return float(s[:-1])
    if s.endswith("k"): return float(s[:-1]) / 1024
    return np.nan                       # "Varies with device"
df["Size_MB"] = df["Size"].map(parse_size)
log["Size 'Varies with device' -> NaN"] = int(df["Size_MB"].isna().sum())

# 4) Dates
df["Last Updated"] = pd.to_datetime(df["Last Updated"], format="%B %d, %Y")

# 5) Duplicates: exact copies first, then multiple rows of the same app (keep the row with the most reviews = latest scrape)
log["Exact duplicate rows removed"] = int(df.duplicated().sum())
df = df.drop_duplicates()
df_pre_dedupe = df.copy()
n_before = len(df)
df = df.sort_values(["Reviews", "Last Updated"], ascending=False).drop_duplicates("App", keep="first")
log["Repeated App rows removed (kept most reviews)"] = n_before - len(df)

# 6) Standardise text
for c in ["App", "Category", "Genres", "Type", "Content Rating"]:
    df[c] = df[c].str.strip()
df["Category"] = df["Category"].str.replace("_", " ").str.title().str.replace(" And ", " & ")
df["Primary_Genre"] = df["Genres"].str.split(";").str[0].str.strip()
df["Current Ver"] = df["Current Ver"].fillna("Unknown")
df["Android Ver"] = df["Android Ver"].fillna("Unknown")

# 7) Rating stays NaN where missing (not imputed: inventing ratings would bias every rating metric)
log["Apps without a rating (kept, excluded from rating maths)"] = int(df["Rating"].isna().sum())
df = df.reset_index(drop=True)
log["FINAL unique apps"] = len(df)

print(pd.Series(log).to_string())


# ==============================================================================
# 3. Metric development
# ==============================================================================

SNAPSHOT = df["Last Updated"].max()
df["Update_Year"] = df["Last Updated"].dt.year
df["Update_Month"] = df["Last Updated"].dt.month
df["Days_Since_Update"] = (SNAPSHOT - df["Last Updated"]).dt.days
df["Reviews_per_1k_Installs"] = np.where(df["Installs"] > 0, df["Reviews"] / df["Installs"].replace(0, np.nan) * 1000, np.nan)
df["High_Rated"] = df["Rating"] >= 4.0
df["Popular"] = df["Installs"] >= 1_000_000
df["Star_App"] = df["High_Rated"] & df["Popular"]

def compact(n):
    if n >= 1e9: return f"{n/1e9:g}B+"
    if n >= 1e6: return f"{n/1e6:g}M+"
    if n >= 1e3: return f"{n/1e3:g}K+"
    return "0" if n == 0 else f"{n}+"
order = [compact(n) for n in sorted(df["Installs"].unique())]
df["Install_Bucket"] = pd.Categorical(df["Installs"].map(compact), categories=order, ordered=True)

df.to_csv(PROC / "googleplaystore_clean.csv", index=False)
apps = df                                   # one row per app
rated = apps[apps["Rating"].notna()].copy() # apps with a rating
print(f"Snapshot date (latest 'Last Updated'): {SNAPSHOT.date()}")
print(f"{len(apps):,} unique apps | {len(rated):,} with a rating")
print(f"Highly rated: {apps.High_Rated.sum():,} | Popular (1M+): {apps.Popular.sum():,} | Star apps: {apps.Star_App.sum():,}")
print("\nCleaned dtypes:"); print(apps.dtypes.to_string())

def metrics_by(frame, col, min_apps=1):
    g = frame.groupby(col)
    out = pd.DataFrame({
        "Apps": g.size(),
        "Avg_Rating": g["Rating"].mean(),
        "Median_Rating": g["Rating"].median(),
        "Total_Installs_M": g["Installs"].sum() / 1e6,
        "Avg_Reviews": g["Reviews"].mean(),
        "Reviews_per_1k_Installs": g["Reviews"].sum() / g["Installs"].sum() * 1000,
        "Pct_High_Rated": g["High_Rated"].mean() * 100,
        "Pct_Popular_1M+": g["Popular"].mean() * 100,
        "Pct_Star_Apps": g["Star_App"].mean() * 100,
    })
    return out[out["Apps"] >= min_apps].sort_values("Total_Installs_M", ascending=False)

cat_metrics = metrics_by(apps, "Category")
cat_metrics.to_csv(TAB / "category_metrics.csv")
show(cat_metrics, 12)


# ==============================================================================
# ---
# ==============================================================================


# ==============================================================================
# B1. What is the average rating of apps?
# ==============================================================================

mean_r, med_r = rated["Rating"].mean(), rated["Rating"].median()
print(f"Average rating : {mean_r:.2f}")
print(f"Median rating  : {med_r:.1f}")
print(f"Rated apps     : {len(rated):,} (apps without a rating excluded)")

fig, ax = plt.subplots(figsize=(8, 4))
sns.histplot(rated["Rating"], bins=40, color=BLUE, ax=ax)
ax.axvline(mean_r, color=ORANGE, ls="--", lw=2, label=f"Mean {mean_r:.2f}")
ax.set(title="Distribution of app ratings", xlabel="Rating", ylabel="Apps"); ax.legend()
save_fig("b1_rating_distribution")


# ==============================================================================
# B2. How many unique categories are there?
# ==============================================================================

n_cat = apps["Category"].nunique()
print(f"Unique categories: {n_cat}")
cat_counts = apps["Category"].value_counts()
show(cat_counts.head(10).rename("Apps").to_frame())

fig, ax = plt.subplots(figsize=(8, 8))
cat_counts.sort_values().plot.barh(ax=ax, color=BLUE)
ax.set(title=f"Apps per category ({n_cat} categories)", xlabel="Apps", ylabel="")
save_fig("b2_apps_per_category")


# ==============================================================================
# B3. What is the distribution of app sizes?
# ==============================================================================

sz = apps["Size_MB"]
print(f"Apps with a known size : {sz.notna().sum():,} | 'Varies with device': {sz.isna().sum():,} ({sz.isna().mean():.1%})")
show(sz.describe().rename("Size_MB").to_frame())
print(f"\nShare of apps under 20 MB: {(sz < 20).sum() / sz.notna().sum():.1%} | over 50 MB: {(sz > 50).sum() / sz.notna().sum():.1%}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
sns.histplot(sz.dropna(), bins=50, color=BLUE, ax=ax[0])
ax[0].axvline(sz.median(), color=ORANGE, ls="--", label=f"Median {sz.median():.1f} MB"); ax[0].legend()
ax[0].set(title="App size distribution", xlabel="Size (MB)", ylabel="Apps")
sns.boxplot(x=sz.dropna(), color=BLUE, ax=ax[1], fliersize=2)
ax[1].set(title="Size spread (box plot)", xlabel="Size (MB)")
save_fig("b3_size_distribution")


# ==============================================================================
# B4. How many free vs paid apps?
# ==============================================================================

tc = apps["Type"].value_counts()
show(pd.DataFrame({"Apps": tc, "Share_%": tc / tc.sum() * 100}))
fig, ax = plt.subplots(figsize=(5, 4))
ax.bar(tc.index, tc.values, color=[BLUE, ORANGE])
for i, v in enumerate(tc.values): ax.text(i, v, f"{v:,}\n({v / tc.sum():.1%})", ha="center", va="bottom")
ax.set(title="Free vs paid apps", ylabel="Apps", ylim=(0, tc.max() * 1.15))
save_fig("b4_free_vs_paid")


# ==============================================================================
# B5. What is the most common content rating?
# ==============================================================================

cr = apps["Content Rating"].value_counts()
show(pd.DataFrame({"Apps": cr, "Share_%": cr / cr.sum() * 100}))
fig, ax = plt.subplots(figsize=(7, 3.8))
cr.sort_values().plot.barh(ax=ax, color=BLUE)
ax.set(title="Apps by content rating", xlabel="Apps", ylabel="")
save_fig("b5_content_rating")


# ==============================================================================
# B6. Top 5 most installed apps
# ==============================================================================

top5 = apps.sort_values(["Installs", "Reviews"], ascending=False).head(5)
show(top5[["App", "Category", "Installs", "Reviews", "Rating"]].reset_index(drop=True), dec=1)
print(f"\nApps in the top bucket (1B+ installs): {(apps.Installs >= 1e9).sum()}")
print("Full list:", ", ".join(apps[apps.Installs >= 1e9].sort_values("Reviews", ascending=False)["App"]))


# ==============================================================================
# B7. How many apps have a rating of 4.0 and above?
# ==============================================================================

n40 = (rated["Rating"] >= 4.0).sum()
print(f"Apps rated >= 4.0 : {n40:,} of {len(rated):,} rated apps ({n40 / len(rated):.1%})")
print(f"Apps rated >= 4.5 : {(rated.Rating >= 4.5).sum():,} ({(rated.Rating >= 4.5).mean():.1%})")
print(f"Apps rated <  3.0 : {(rated.Rating < 3.0).sum():,} ({(rated.Rating < 3.0).mean():.1%})")


# ==============================================================================
# B8. Average number of reviews: free vs paid
# ==============================================================================

t8 = apps.groupby("Type")["Reviews"].agg(Apps="size", Mean_Reviews="mean", Median_Reviews="median")
t8["Reviews_per_1k_Installs"] = apps.groupby("Type").apply(lambda g: g.Reviews.sum() / g.Installs.sum() * 1000)
show(t8, dec=1)
print(f"\nMean ratio free/paid: {t8.loc['Free','Mean_Reviews'] / t8.loc['Paid','Mean_Reviews']:.0f}x | median ratio: {t8.loc['Free','Median_Reviews'] / t8.loc['Paid','Median_Reviews']:.1f}x")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
t8["Mean_Reviews"].plot.bar(ax=ax[0], color=[BLUE, ORANGE], rot=0); ax[0].set(title="Mean reviews", xlabel="", ylabel="Reviews")
t8["Median_Reviews"].plot.bar(ax=ax[1], color=[BLUE, ORANGE], rot=0); ax[1].set(title="Median reviews", xlabel="", ylabel="Reviews")
save_fig("b8_reviews_free_vs_paid")


# ==============================================================================
# B9. Average app size per category
# ==============================================================================

t9 = apps.groupby("Category")["Size_MB"].agg(Avg_Size_MB="mean", Apps_with_size="count").sort_values("Avg_Size_MB", ascending=False)
show(pd.concat([t9.head(5), t9.tail(5)]))
fig, ax = plt.subplots(figsize=(8, 8))
t9["Avg_Size_MB"].sort_values().plot.barh(ax=ax, color=BLUE)
ax.axvline(apps.Size_MB.mean(), color=ORANGE, ls="--", label=f"Overall mean {apps.Size_MB.mean():.1f} MB"); ax.legend()
ax.set(title="Average app size by category", xlabel="MB", ylabel="")
save_fig("b9_avg_size_by_category")


# ==============================================================================
# B10. How many apps were last updated in 2018?
# ==============================================================================

y = apps["Update_Year"].value_counts().sort_index()
n18 = int(y.get(2018, 0))
print(f"Apps last updated in 2018: {n18:,} ({n18 / len(apps):.1%} of {len(apps):,})")
print(f"Data window: {apps['Last Updated'].min().date()} to {SNAPSHOT.date()}")
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(y.index.astype(str), y.values, color=[ORANGE if i == 2018 else BLUE for i in y.index])
ax.set(title="Apps by year of last update", xlabel="Year", ylabel="Apps")
save_fig("b10_updates_by_year")


# ==============================================================================
# ---
# ==============================================================================


# ==============================================================================
# M1. Correlation between installs and rating
# ==============================================================================

r = rated[rated.Installs > 0]
pear_raw = r["Installs"].corr(r["Rating"])
pear_log = np.log10(r["Installs"]).corr(r["Rating"])
sp, sp_p = stats.spearmanr(r["Installs"], r["Rating"])
print(f"Pearson (raw installs)   : {pear_raw:+.3f}")
print(f"Pearson (log10 installs) : {pear_log:+.3f}")
print(f"Spearman (rank)          : {sp:+.3f}  (p = {sp_p:.1e}, n = {len(r):,})")

fig, ax = plt.subplots(figsize=(8, 4.5))
rng = np.random.default_rng(0)
ax.scatter(np.log10(r["Installs"]) + rng.normal(0, 0.06, len(r)), r["Rating"] + rng.normal(0, 0.03, len(r)), s=6, alpha=0.25, color=BLUE)
sns.regplot(x=np.log10(r["Installs"]), y=r["Rating"], scatter=False, color=ORANGE, ax=ax)
ax.set(title="Rating vs installs (log scale, jittered)", xlabel="log10(installs)", ylabel="Rating", ylim=(0.8, 5.2))
save_fig("m1_installs_vs_rating")


# ==============================================================================
# M2. Which categories have the highest average rating?
# ==============================================================================

m2 = rated.groupby("Category")["Rating"].agg(Avg_Rating="mean", Median_Rating="median", Apps="size").sort_values("Avg_Rating", ascending=False)
print("Top 8:"); show(m2.head(8))
print("\nBottom 5:"); show(m2.tail(5))
fig, ax = plt.subplots(figsize=(8, 8))
m2["Avg_Rating"].sort_values().plot.barh(ax=ax, color=[ORANGE if v >= m2["Avg_Rating"].nlargest(5).min() else BLUE for v in m2["Avg_Rating"].sort_values()])
ax.axvline(rated.Rating.mean(), color="k", ls="--", lw=1, label=f"Overall {rated.Rating.mean():.2f}")
ax.set(xlim=(3.6, 4.6), title="Average rating by category (top 5 highlighted)", xlabel="Average rating", ylabel=""); ax.legend()
save_fig("m2_rating_by_category")


# ==============================================================================
# M3. How does price affect rating?
# ==============================================================================

paid = rated[rated.Type == "Paid"].copy()
price_tbl = paid.groupby("Price")["Rating"].agg(Avg_Rating="mean", Apps="size")
print("Most common exact prices (>= 10 rated apps):"); show(price_tbl[price_tbl.Apps >= 10])
paid["Price_Band"] = pd.cut(paid["Price"], [0, 1, 2, 5, 10, 1000], labels=["<= $1", "$1-2", "$2-5", "$5-10", "> $10"])
bands = paid.groupby("Price_Band", observed=True)["Rating"].agg(Avg_Rating="mean", Median_Rating="median", Apps="size")
print("\nBy price band:"); show(bands)
free_avg = rated[rated.Type == "Free"]["Rating"].mean()
sp3, p3 = stats.spearmanr(paid["Price"], paid["Rating"])
hi = paid[paid.Price > 10]
print(f"\n> $10 band: avg {hi.Rating.mean():.2f} (n={len(hi)}); excluding $399.99 novelty apps: {hi[hi.Price < 300].Rating.mean():.2f} (n={(hi.Price < 300).sum()})")
print(f"Free avg rating {free_avg:.2f} vs paid {paid.Rating.mean():.2f}")
print(f"Spearman price vs rating (paid only): {sp3:+.3f} (p = {p3:.2f}, n = {len(paid)})")
print("Welch t-test free vs paid: p = %.2g" % stats.ttest_ind(rated[rated.Type == "Free"]["Rating"], paid["Rating"], equal_var=False).pvalue)

fig, ax = plt.subplots(figsize=(7, 4))
x = ["Free"] + list(bands.index.astype(str)); yv = [free_avg] + list(bands["Avg_Rating"])
ax.bar(x, yv, color=[GREY] + [BLUE] * len(bands))
for i, (v, n) in enumerate(zip(yv, [len(rated[rated.Type == "Free"])] + list(bands["Apps"]))): ax.text(i, v + 0.01, f"{v:.2f}\n(n={n:,})", ha="center", fontsize=8)
ax.set(ylim=(3.6, 4.5), title="Average rating by price band", ylabel="Average rating")
save_fig("m3_rating_by_price")


# ==============================================================================
# M4. Rating distribution across content ratings
# ==============================================================================

m4 = rated.groupby("Content Rating")["Rating"].agg(Apps="size", Mean="mean", Median="median", Std="std")
show(m4)
groups = [g["Rating"].values for _, g in rated.groupby("Content Rating") if len(g) >= 30]
print(f"\nKruskal-Wallis across groups with >= 30 apps: p = {stats.kruskal(*groups).pvalue:.3f}")
fig, ax = plt.subplots(figsize=(8, 4.5))
order4 = [c for c in m4.sort_values("Apps", ascending=False).index if m4.loc[c, "Apps"] >= 30]
sns.boxplot(data=rated[rated["Content Rating"].isin(order4)], x="Content Rating", y="Rating", order=order4, color=BLUE, fliersize=2, ax=ax)
ax.set(title="Rating distribution by content rating (groups with >= 30 apps)", xlabel="")
save_fig("m4_rating_by_content_rating")


# ==============================================================================
# M5. Which genres have the most apps with 1M+ installs?
# ==============================================================================

pop = apps[apps.Installs >= 1_000_000]
m5 = pop.groupby("Primary_Genre").size().rename("Apps_1M+").to_frame()
m5["Genre_Apps"] = apps.groupby("Primary_Genre").size()
m5["Pct_of_Genre_1M+"] = m5["Apps_1M+"] / m5["Genre_Apps"] * 100
m5 = m5.sort_values("Apps_1M+", ascending=False)
show(m5.head(10))
print("\nHighest share of apps reaching 1M+ (genres with >= 30 apps):")
show(m5[m5.Genre_Apps >= 30].sort_values("Pct_of_Genre_1M+", ascending=False).head(6))
fig, ax = plt.subplots(figsize=(8, 4.5))
m5["Apps_1M+"].head(10).sort_values().plot.barh(ax=ax, color=BLUE)
ax.set(title="Top 10 genres by number of 1M+ install apps", xlabel="Apps", ylabel="")
save_fig("m5_genres_1m_installs")


# ==============================================================================
# M6. How frequently do apps get updated?
# ==============================================================================

multi = df_pre_dedupe.groupby("App")["Last Updated"].nunique()
print(f"Apps with more than one distinct update date in the raw file: {(multi > 1).sum()} (of {len(multi):,}) -> gap analysis not feasible\n")
d = apps["Days_Since_Update"]
show(d.describe().rename("Days_Since_Update").to_frame())
for k in (30, 90, 180, 365): print(f"Updated within {k:>3} days: {(d <= k).mean():.1%}")

apps["Recency"] = pd.cut(d, [-1, 30, 90, 180, 365, 10000], labels=["<= 1 month", "1-3 months", "3-6 months", "6-12 months", "> 1 year"])
m6 = apps.groupby("Recency", observed=True).agg(Apps=("App", "size"), Median_Installs=("Installs", "median"), Avg_Rating=("Rating", "mean"), Pct_Popular=("Popular", "mean"))
m6["Pct_Popular"] *= 100
print(); show(m6, dec=2)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
sns.histplot(d, bins=60, color=BLUE, ax=ax[0]); ax[0].set(title="Days since last update", xlabel="Days (before 8 Aug 2018)", ylabel="Apps")
m6["Pct_Popular"].plot.bar(ax=ax[1], color=BLUE, rot=20); ax[1].set(title="% of apps with 1M+ installs, by update recency", xlabel="", ylabel="% of apps")
save_fig("m6_update_recency")


# ==============================================================================
# M7. Impact of app size on installs
# ==============================================================================

s = apps[apps.Size_MB.notna() & (apps.Installs > 0)]
sp7, p7 = stats.spearmanr(s.Size_MB, s.Installs)
print(f"Spearman size vs installs: {sp7:+.3f} (p = {p7:.1e}, n = {len(s):,})")
apps["Size_Band"] = pd.cut(apps["Size_MB"], [0, 5, 10, 20, 50, 100.01], labels=["< 5 MB", "5-10 MB", "10-20 MB", "20-50 MB", "50-100 MB"])
apps["Size_Band"] = apps["Size_Band"].cat.add_categories("Varies with device").fillna("Varies with device")
m7 = apps.groupby("Size_Band", observed=True).agg(Apps=("App", "size"), Median_Installs=("Installs", "median"), Mean_Rating=("Rating", "mean"), Pct_Popular=("Popular", "mean"))
m7["Pct_Popular"] *= 100
show(m7, dec=2)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
m7["Median_Installs"].plot.bar(ax=ax[0], color=BLUE, rot=30); ax[0].set_yscale("log"); ax[0].set(title="Median installs by size band (log scale)", xlabel="", ylabel="Installs")
m7["Pct_Popular"].plot.bar(ax=ax[1], color=ORANGE, rot=30); ax[1].set(title="% of apps with 1M+ installs", xlabel="", ylabel="%")
save_fig("m7_size_vs_installs")


# ==============================================================================
# M8. Apps with the most reviews, and their ratings
# ==============================================================================

m8 = apps.sort_values("Reviews", ascending=False).head(10)[["App", "Category", "Reviews", "Rating", "Installs"]].reset_index(drop=True)
show(m8, dec=1)
print(f"\nAverage rating of these 10 apps: {m8.Rating.mean():.2f} (overall average {rated.Rating.mean():.2f}); min {m8.Rating.min()}, max {m8.Rating.max()}")
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.barh(m8["App"].str[:28][::-1], m8["Reviews"][::-1] / 1e6, color=BLUE)
for i, rt in enumerate(m8["Rating"][::-1]): ax.text(m8["Reviews"][::-1].iloc[i] / 1e6, i, f"  {rt}", va="center", fontsize=9)
ax.set(title="Top 10 apps by reviews (label = rating)", xlabel="Reviews (millions)")
save_fig("m8_top_reviewed_apps")


# ==============================================================================
# M9. Content-rating mix: free vs paid
# ==============================================================================

ct = pd.crosstab(apps["Type"], apps["Content Rating"])
pct = ct.div(ct.sum(axis=1), axis=0) * 100
show(ct); print(); show(pct)
chi = stats.chi2_contingency(ct.loc[:, ct.sum() >= 20])
print(f"\nChi-square (categories with >= 20 apps): chi2 = {chi[0]:.1f}, p = {chi[1]:.2g}")
ax = pct.loc[:, ["Everyone", "Everyone 10+", "Teen", "Mature 17+"]].plot.barh(stacked=True, figsize=(8, 3), color=[BLUE, "#7aa6d4", ORANGE, "#b5502a"])
ax.set(title="Content rating mix by app type", xlabel="% of apps", ylabel=""); ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
save_fig("m9_content_rating_free_vs_paid")


# ==============================================================================
# M10. Top 5 categories by total installs
# ==============================================================================

m10 = apps.groupby("Category")["Installs"].sum().sort_values(ascending=False)
t10 = pd.DataFrame({"Total_Installs_B": m10 / 1e9, "Share_%": m10 / m10.sum() * 100, "Apps": apps.groupby("Category").size()}).loc[m10.index]
show(t10.head(5))
print(f"\nTop 5 categories hold {t10['Share_%'].head(5).sum():.1f}% of all installs")
fig, ax = plt.subplots(figsize=(8, 4.5))
t10["Total_Installs_B"].head(10).sort_values().plot.barh(ax=ax, color=[BLUE] * 5 + [ORANGE] * 5)
ax.set(title="Total installs by category, top 10 (orange = top 5)", xlabel="Installs (billions, lower bound)", ylabel="")
save_fig("m10_top_categories_installs")


# ==============================================================================
# ---
# ==============================================================================


# ==============================================================================
# A1. Top 10 highest-rated apps: how do their reviews and installs compare?
# ==============================================================================

five = rated[rated.Rating == 5.0]
print(f"Apps with a perfect 5.0: {len(five)} | median reviews {five.Reviews.median():.0f} vs {rated.Reviews.median():.0f} for all rated apps")
print(f"Median installs of 5.0 apps: {five.Installs.median():,.0f} vs {rated.Installs.median():,.0f} overall\n")
naive = rated.sort_values(["Rating", "Reviews"], ascending=False).head(10)
cred = rated[rated.Reviews >= 1000].sort_values(["Rating", "Reviews"], ascending=False).head(10)
cols = ["App", "Category", "Rating", "Reviews", "Installs"]
print("Naive top 10 (rating, ties broken by reviews):"); show(naive[cols].reset_index(drop=True), dec=1)
print("\nCredible top 10 (>= 1,000 reviews):"); show(cred[cols].reset_index(drop=True), dec=1)

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), sharex=True)
for a, d, t in zip(ax, (naive, cred), ("Naive top 10 (rating only)", "Credible top 10 (>= 1,000 reviews)")):
    d = d.iloc[::-1]
    a.barh(d["App"].str[:26], d["Reviews"], color=BLUE); a.set_xscale("log"); a.set(title=t, xlabel="Reviews (log scale)")
    for i, (rv, rt) in enumerate(zip(d["Reviews"], d["Rating"])): a.text(rv, i, f" {rt}", va="center", fontsize=8)
save_fig("a1_top_rated_apps")


# ==============================================================================
# A2. Update trends and seasonality
# ==============================================================================

ts = apps.set_index("Last Updated").resample("MS").size()
ts_recent = ts["2016-01":]
print("Monthly updates, last 8 months of data:"); show(ts["2017-12":].rename("Apps").to_frame())
jul = ts["2018-07"].iloc[0]
print(f"\nJuly 2018 alone: {jul:,} apps = {jul / len(apps):.1%} of the dataset (the scrape happened days later)")

full = apps[apps.Update_Year.between(2015, 2017)]
season = full.groupby("Update_Month").size()
print("\nShare of 2015-2017 last-updates by calendar month (%) - biased toward late months, see note:"); show((season / season.sum() * 100).rename("Share_%").to_frame().T)
dow = apps["Last Updated"].dt.day_name().value_counts().reindex(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
print("\nUpdates by weekday (%):"); show((dow / dow.sum() * 100).rename("Share_%").to_frame().T, dec=1)

fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
ts_recent.plot(ax=ax[0], color=BLUE, lw=2); ax[0].set(title="Apps by month of last update (2016-2018)", xlabel="", ylabel="Apps")
heat = apps[apps.Update_Year >= 2016].pivot_table(index="Update_Year", columns="Update_Month", values="App", aggfunc="count")
sns.heatmap(heat, annot=True, fmt=".0f", cmap="Blues", cbar=False, ax=ax[1]); ax[1].set(title="Updates: year x month", xlabel="Month", ylabel="")
save_fig("a2_update_trends")


# ==============================================================================
# A3. Average rating by install bucket
# ==============================================================================

a3 = rated.groupby("Install_Bucket", observed=True)["Rating"].agg(Apps="size", Mean="mean", Median="median", Std="std")
a3["CI95"] = 1.96 * a3["Std"] / np.sqrt(a3["Apps"])
show(a3)
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.errorbar(range(len(a3)), a3["Mean"], yerr=a3["CI95"], fmt="o-", color=BLUE, capsize=3, lw=2)
ax.set_xticks(range(len(a3))); ax.set_xticklabels(a3.index, rotation=0)
ax.axhline(rated.Rating.mean(), color=ORANGE, ls="--", label="Overall mean"); ax.legend()
ax.set(title="Average rating by install bucket (95% CI)", xlabel="Installs", ylabel="Average rating")
save_fig("a3_rating_by_install_bucket")


# ==============================================================================
# A4. Sentiment analysis of user reviews
# ==============================================================================

rev = reviews_raw.dropna(subset=["Translated_Review", "Sentiment"]).drop_duplicates(["App", "Translated_Review"]).copy()
rev = rev.merge(apps[["App", "Category", "Rating", "Installs"]], on="App", how="inner")
print(f"Usable reviews: {len(rev):,} across {rev.App.nunique()} apps that match the app table")
mix = rev["Sentiment"].value_counts(normalize=True).mul(100)
print("Sentiment mix (%):"); show(mix.rename("Share_%").to_frame().T, dec=1)

app_sent = rev.groupby("App").agg(Reviews_used=("Sentiment", "size"), Mean_Polarity=("Sentiment_Polarity", "mean"),
                                 Pct_Negative=("Sentiment", lambda s: (s == "Negative").mean() * 100), Rating=("Rating", "first")).dropna()
app_sent = app_sent[app_sent.Reviews_used >= 10]
sp4, p4 = stats.spearmanr(app_sent["Mean_Polarity"], app_sent["Rating"])
print(f"\nApp-level Spearman (mean polarity vs store rating): {sp4:+.3f} (p = {p4:.2g}, n = {len(app_sent)} apps with >= 10 reviews)")

rev["Tier"] = pd.cut(rev["Rating"], [0, 4.0, 4.5, 5.1], right=False, labels=["Low (<4.0)", "Mid (4.0-4.4)", "High (4.5+)"])
tier = pd.crosstab(rev["Tier"], rev["Sentiment"], normalize="index").mul(100)
tier["Apps"] = rev.groupby("Tier", observed=True)["App"].nunique(); tier["Reviews"] = rev.groupby("Tier", observed=True).size()
print("\nReview sentiment by app rating tier (%):"); show(tier, dec=1)

from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
stop = list(ENGLISH_STOP_WORDS | {"app", "apps", "game", "games", "phone", "use", "using", "just", "really", "don", "ve", "ll", "doesn", "didn", "isn", "like", "ok"})
pos_txt = rev.loc[rev.Sentiment == "Positive", "Translated_Review"]
neg_txt = rev.loc[rev.Sentiment == "Negative", "Translated_Review"]

themes = {
    "Ads / pop-ups":          r"\bads?\b|advert|pop-?ups?|commercial",
    "Crashes / bugs":         r"crash|\bbugs?\b|glitch|freez|froze|force close|not working|doesn.?t work|stopped working|error",
    "Slow / battery / lag":   r"\bslow|\blag|battery|loading|takes (too )?long",
    "Updates / versions":     r"\bupdate|new version|latest version",
    "Money / paywall":        r"\bpay\b|paid|money|price|premium|subscription|purchase|expensive",
    "Login / account":        r"log ?in|sign ?in|account|password|verify|verification",
    "Support / service":      r"support|customer service|contact|response|refund",
    "Ease of use / design":   r"easy|simple|user.?friendly|interface|design|layout|clean|intuitive",
    "Fun / entertaining":     r"\bfun\b|entertain|addict|enjoy|amazing|awesome|love",
    "Useful / helpful":       r"useful|helpful|helps|handy|best|perfect|great|excellent",
}
rows = []
for name, pat in themes.items():
    pn = neg_txt.str.contains(pat, case=False, regex=True).mean() * 100
    pp = pos_txt.str.contains(pat, case=False, regex=True).mean() * 100
    rows.append((name, pn, pp, (pn + 0.01) / (pp + 0.01)))
th = pd.DataFrame(rows, columns=["Theme", "Pct_of_Negative", "Pct_of_Positive", "Neg_to_Pos_ratio"]).set_index("Theme").sort_values("Neg_to_Pos_ratio", ascending=False)
print("Share of reviews mentioning each theme:"); show(th, dec=1)

cv = CountVectorizer(stop_words=stop, binary=True, min_df=15, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]{2,}\b").fit(pd.concat([pos_txt, neg_txt]))
import scipy.sparse as sps
allX = cv.transform(rev["Translated_Review"])
codes = pd.factorize(rev["App"])[0]
A = sps.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))))
apps_with_word = np.asarray(((A @ allX) > 0).sum(axis=0)).ravel()
keep = apps_with_word >= 25                      # word must appear in reviews of >= 25 different apps (drops app-specific words)
vocab = np.array(cv.get_feature_names_out())
dn = np.asarray(cv.transform(neg_txt).sum(axis=0)).ravel() + 1; dp = np.asarray(cv.transform(pos_txt).sum(axis=0)).ravel() + 1
lo = np.log((dn / (len(neg_txt) + 2)) / (dp / (len(pos_txt) + 2)))
vocab_k, lo_k = vocab[keep], lo[keep]
print("\nMost distinctive words in NEGATIVE reviews:", ", ".join(vocab_k[np.argsort(-lo_k)[:15]]))
print("Most distinctive words in POSITIVE reviews:", ", ".join(vocab_k[np.argsort(lo_k)[:15]]))

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
t = th.sort_values("Neg_to_Pos_ratio")
y = np.arange(len(t)); ax[0].barh(y - 0.2, t["Pct_of_Negative"], 0.4, color=ORANGE, label="Negative reviews"); ax[0].barh(y + 0.2, t["Pct_of_Positive"], 0.4, color=BLUE, label="Positive reviews")
ax[0].set_yticks(y); ax[0].set_yticklabels(t.index); ax[0].set(title="Themes mentioned in reviews", xlabel="% of reviews"); ax[0].legend()
tier[["Negative", "Neutral", "Positive"]].plot.barh(stacked=True, ax=ax[1], color=[ORANGE, GREY, BLUE])
ax[1].set(title="Review sentiment by app rating tier", xlabel="% of reviews", ylabel=""); ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
save_fig("a4_sentiment_themes")


# ==============================================================================
# A5. Genre vs rating: are some genres consistently rated higher or lower?
# ==============================================================================

g = rated.groupby("Primary_Genre")["Rating"].agg(Apps="size", Mean="mean", Median="median", Std="std")
g["Pct_>=4.0"] = rated.groupby("Primary_Genre")["High_Rated"].mean() * 100
g = g[g.Apps >= 20].sort_values("Mean", ascending=False)
g.to_csv(TAB / "genre_ratings.csv")
print(f"{len(g)} genres with >= 20 rated apps. Top 8:"); show(g.head(8)); print("\nBottom 8:"); show(g.tail(8))
H, pH = stats.kruskal(*[x["Rating"].values for _, x in rated[rated.Primary_Genre.isin(g.index)].groupby("Primary_Genre")])
print(f"\nKruskal-Wallis across genres: H = {H:.1f}, p = {pH:.2g}")
print(f"Spread between best and worst genre mean: {g.Mean.max() - g.Mean.min():.2f} stars")

fig, ax = plt.subplots(figsize=(8, 9))
gs = g.sort_values("Mean")
ax.barh(gs.index, gs["Mean"], color=BLUE, label="Mean"); ax.scatter(gs["Median"], gs.index, color=ORANGE, zorder=3, s=25, label="Median")
ax.axvline(rated.Rating.mean(), color="k", ls="--", lw=1)
ax.set(xlim=(3.6, 4.7), title="Average & median rating by genre (>= 20 rated apps)", xlabel="Rating", ylabel=""); ax.legend(loc="lower right")
save_fig("a5_rating_by_genre")


# ==============================================================================
# ---
# ==============================================================================

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

m = apps.copy()
m["Min_Android"] = pd.to_numeric(m["Android Ver"].str.extract(r"^(\d+\.?\d*)")[0], errors="coerce")
m["Size_Unknown"] = m["Size_MB"].isna().astype(int)
m["Is_Paid"] = (m["Type"] == "Paid").astype(int)
num = ["Size_MB", "Price", "Days_Since_Update", "Min_Android", "Size_Unknown", "Is_Paid"]
cat = ["Category", "Content Rating"]
pre = ColumnTransformer([("n", SimpleImputer(strategy="median"), num), ("c", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cat)])

def drivers(frame, target, label):
    X, y = frame[num + cat], frame[target].astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    pipe = Pipeline([("pre", pre), ("rf", RandomForestClassifier(300, min_samples_leaf=5, random_state=42, n_jobs=-1))]).fit(Xtr, ytr)
    auc = roc_auc_score(yte, pipe.predict_proba(Xte)[:, 1])
    pi = permutation_importance(pipe, Xte, yte, scoring="roc_auc", n_repeats=8, random_state=42)
    imp = pd.Series(pi.importances_mean, index=num + cat).sort_values(ascending=False)
    print(f"{label}: test AUC = {auc:.3f} (0.5 = coin flip) | base rate = {y.mean():.1%}")
    return imp, auc

imp_pop, auc_pop = drivers(m, "Popular", "Target = 1M+ installs")
imp_rate, auc_rate = drivers(m[m["Rating"].notna()], "High_Rated", "Target = rating >= 4.0")
show(pd.DataFrame({"Popularity_importance": imp_pop, "HighRating_importance": imp_rate}), dec=4)

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
imp_pop.sort_values().plot.barh(ax=ax[0], color=BLUE); ax[0].set(title=f"Drivers of 1M+ installs (AUC {auc_pop:.2f})", xlabel="AUC drop when shuffled")
imp_rate.sort_values().plot.barh(ax=ax[1], color=ORANGE); ax[1].set(title=f"Drivers of rating >= 4.0 (AUC {auc_rate:.2f})", xlabel="AUC drop when shuffled")
save_fig("s1_success_drivers")

# Category scorecard: where do quality and reach coincide?
sc = cat_metrics[cat_metrics.Apps >= 50].copy()
fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(sc["Pct_Popular_1M+"], sc["Avg_Rating"], s=sc["Apps"] / 4, alpha=0.6, color=BLUE)
for n, rw in sc.iterrows(): ax.annotate(n, (rw["Pct_Popular_1M+"], rw["Avg_Rating"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.set(title="Category scorecard: reach vs satisfaction (bubble = number of apps)", xlabel="% of apps with 1M+ installs", ylabel="Average rating")
save_fig("s2_category_scorecard")
show(sc.sort_values("Pct_Star_Apps", ascending=False)[["Apps", "Avg_Rating", "Pct_Popular_1M+", "Pct_Star_Apps", "Reviews_per_1k_Installs"]], 8)
