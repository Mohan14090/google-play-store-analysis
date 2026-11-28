# App Insights Unlocked: Google Play Store Analytics

What makes an app succeed on the Google Play Store? This project cleans ~10.8K app listings and 64K user reviews, defines success metrics, answers **25 analytical questions** (10 basic, 10 medium, 5 advanced), and turns the results into recommendations for developers, product, marketing and leadership.

**Tools:** Python, pandas, NumPy, SciPy, scikit-learn, Matplotlib, Seaborn, Jupyter

> 📄 **Read the findings:** [`REPORT.md`](REPORT.md)  ·  📓 **Full analysis with code, outputs and charts:** [`notebooks/google_play_store_analysis.ipynb`](notebooks/google_play_store_analysis.ipynb)

## Headline findings

| # | Finding |
|---|---|
| 1 | The average app is rated **4.17** (median 4.3); **77%** of rated apps score 4.0+. Aim for 4.3+ at launch. |
| 2 | **92% of apps are free.** Paid apps are rated slightly higher (4.26 vs 4.17) and get ~4x more reviews per install, but far fewer total reviews. |
| 3 | **Staying maintained is the strongest success signal:** 57% of apps updated in the last month have 1M+ installs vs 18% of apps untouched for a year. |
| 4 | Rating and popularity are **not linearly related** (r ≈ 0.04). Ratings dip for apps with ~5K-50K installs and climb to 4.4 at 100M+. |
| 5 | Game, Communication, Tools, Family and Productivity hold **59% of installs**; Education and Photography combine strong ratings and reach. |
| 6 | Negative reviews are **2.3x more likely to cite lag, 2.1x crashes, 2.0x login problems, 1.7x ads**; positive reviews praise usefulness, ease of use and fun. |
| 7 | Metadata predicts popularity well (AUC 0.84) but ratings poorly (AUC 0.69): quality depends on execution, not on listing attributes. |

![Rating by install bucket](reports/figures/a3_rating_by_install_bucket.png)
![Success drivers](reports/figures/s1_success_drivers.png)
![Review themes](reports/figures/a4_sentiment_themes.png)

## Repository structure

```
.
├── README.md
├── REPORT.md                      # Final report: answers to all 25 questions + recommendations
├── requirements.txt
├── DATA_LICENSE.md                # CC BY 3.0 attribution for the dataset
├── data/
│   ├── raw/                       # Original Kaggle CSVs + licence
│   └── processed/                 # googleplaystore_clean.csv (9,659 unique apps)
├── notebooks/
│   └── google_play_store_analysis.ipynb   # Narrative + code + outputs
├── src/
│   └── analysis.py                # Same pipeline as a runnable script
└── reports/
    ├── figures/                   # 25 charts (PNG)
    └── tables/                    # category_metrics.csv, genre_ratings.csv
```

## How to run

```bash
git clone <your-repo-url>
cd <your-repo>
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

jupyter notebook notebooks/google_play_store_analysis.ipynb   # interactive
# or
python src/analysis.py                                         # regenerates data/processed, figures, tables
```

## Method in brief

1. **Cleaning:** removed 1 corrupt row, 483 exact duplicates and 698 repeated app listings (kept the row with the most reviews); converted `Installs`, `Price`, `Size`, `Reviews` and `Last Updated` to numeric/datetime types; standardised category and genre text; left missing ratings as missing (not imputed).
2. **Metrics:** average/median rating, installs, reviews, engagement (reviews per 1,000 installs), and flags for *highly rated* (4.0+), *popular* (1M+ installs) and *star app* (both).
3. **Analysis:** descriptive statistics, group comparisons with significance tests (Welch t, Kruskal-Wallis, chi-square, Spearman), binned analysis, keyword/word-level sentiment themes, and random-forest permutation importance for success drivers.

## Honest limitations

- Data is a **snapshot from August 2018**; validate on current data before acting.
- `Installs` is a bucket (lower bound), so totals are approximate.
- Each app has one update date, so true update frequency and seasonality can't be measured (the notebook says so and uses update *recency* instead).
- Findings are associations, not causal effects.

## Data & licence

Data: [Google Play Store Apps](https://www.kaggle.com/datasets/lava18/google-play-store-apps) by Lava, **CC BY 3.0** (see `DATA_LICENSE.md`). Add a licence of your choice for the code (e.g. MIT) before publishing.
