# Final Report: What Drives App Success on the Google Play Store?

*Analysis of 9,659 unique apps and 28,250 usable user reviews (Kaggle "Google Play Store Apps", scraped August 2018). Full code, outputs and charts: [`notebooks/google_play_store_analysis.ipynb`](notebooks/google_play_store_analysis.ipynb).*

## 1. Executive summary

- **Quality bar is high.** The average app scores **4.17** (median 4.3) and 77% of rated apps are 4.0+. A new app should target **4.3+**.
- **Staying maintained is the strongest success signal.** 57% of apps updated within the last month have 1M+ installs, against 18% of apps not updated for over a year. Update recency was also the top driver in the predictive model for both reach and rating.
- **Popularity and rating are different games.** Their correlation is near zero (Pearson +0.04). Ratings dip for mid-sized apps (~5K-50K installs, 4.02) and rise to 4.39 at 100M+ installs, where ratings are also far more consistent.
- **Free dominates (92%)**, but paid users are more engaged: ~4x more reviews per install and slightly higher ratings (4.26 vs 4.17). Price level itself does not lift ratings.
- **Where to play:** Game, Communication, Tools, Family and Productivity hold 59% of installs. Education, Photography and game genres (Racing, Action, Arcade) combine reach and satisfaction; Tools and Family are crowded; Dating and Navigation are rated lowest.
- **What users say:** negative reviews cite lag/battery, crashes, login problems and ads far more than positive ones; positive reviews praise usefulness, ease of use and fun.

## 2. Data and approach

| Step | Detail |
|---|---|
| Raw data | 10,841 app rows, 64,295 review rows |
| Cleaning | 1 corrupt row, 483 exact duplicates and 698 repeated app listings removed, leaving **9,659 unique apps** (8,196 with a rating). Types converted, text standardised, dates parsed. Ratings not imputed. |
| Metrics | Average/median rating, installs, reviews, reviews per 1,000 installs, *highly rated* (>= 4.0), *popular* (>= 1M installs), *star app* (both) |
| Methods | Descriptive stats, Welch t-test, Kruskal-Wallis, chi-square, Spearman, binned analysis with 95% CIs, keyword/word-level text analysis, random-forest permutation importance |

## 3. Answers to the 25 questions

### Basic

| # | Question | Answer |
|---|---|---|
| B1 | Average rating | **4.17** (median 4.3, n = 8,196 rated apps) |
| B2 | Unique categories | **33**. Largest: Family (1,874), Game (946), Tools (829) |
| B3 | Size distribution | Right-skewed; **median 12 MB, mean 20.4 MB**; 63% under 20 MB; 12.7% "varies with device" |
| B4 | Free vs paid | **8,905 free (92.2%)**, 754 paid (7.8%) |
| B5 | Most common content rating | **Everyone (81.8%)**, then Teen (10.7%) |
| B6 | Top 5 installed | Facebook, WhatsApp, Instagram, Messenger, Subway Surfers (20 apps tie in the 1B+ bucket; ties broken by reviews) |
| B7 | Apps rated 4.0+ | **6,287** (76.7% of rated apps) |
| B8 | Avg reviews, free vs paid | Free **234,421**, paid **8,748** (medians 1,379 vs 88.5). Paid apps get ~4x more reviews per install |
| B9 | Avg size by category | Game 41.7 MB, Family 27.3, Travel & Local 24.2 ... Tools 8.8 |
| B10 | Apps last updated in 2018 | **6,287** (65.1%) |

### Medium

| # | Question | Answer |
|---|---|---|
| M1 | Installs vs rating correlation | **~0** (Pearson +0.04; log-installs +0.08; Spearman +0.03) |
| M2 | Highest-rated categories | Events 4.44, Art & Design 4.36, Education 4.35, Books & Reference 4.34, Personalization 4.33 (lowest: Dating 3.98) |
| M3 | Price vs rating | Paid 4.26 vs free 4.17; within paid, ratings flat up to $10 (4.26-4.30), small negative price correlation (-0.10), > $10 lower (4.13; 4.21 without $399.99 novelty apps) |
| M4 | Ratings by content rating | Small differences: Teen/10+ 4.23, Everyone 4.17, Mature 17+ 4.12 (significant, p = 0.022, but ~0.1 star) |
| M5 | Genres with most 1M+ apps | Tools 275, Action 189, Entertainment 179, Photography 173, Productivity 147. Best hit rates: Racing 69%, Photography 62%, Action 61% |
| M6 | Update frequency | Gaps cannot be computed (one date per app). Median recency 96 days; 30% updated within a month, 75% within a year; recent updates strongly linked to success |
| M7 | Size vs installs | Moderate positive link (Spearman +0.31): 59% of 50-100 MB apps pass 1M installs vs 14% of < 5 MB apps; ratings barely differ |
| M8 | Most-reviewed apps | Facebook (78M), WhatsApp (69M), Instagram (67M), Messenger (57M), Clash of Clans (45M); average rating **4.44**, none below 4.0 |
| M9 | Content rating, free vs paid | Paid skew "Everyone" (86.6% vs 81.4%); fewer Teen/Mature (chi-square p = 0.0001) |
| M10 | Top 5 categories by installs | Game 13.5B, Communication 11.0B, Tools 8.1B, Family 6.2B, Productivity 5.8B (59% of all installs; lower-bound estimates) |

### Advanced

| # | Question | Answer |
|---|---|---|
| A1 | Top 10 highest-rated | 271 apps have a perfect 5.0 but with a median of 4 reviews and 100 installs, so the naive ranking is noise. With >= 1,000 reviews, the top 10 are all **4.9** (JW Library, Six Pack in 30 Days, ...) with 37K-923K reviews |
| A2 | Update trends / seasonality | Updates accelerating: 448 (2015), 779 (2016), 1,792 (2017), 6,287 (Jan-Aug 2018). Weekdays carry 16-18% each, weekends 6-7%. Month-of-year seasonality can't be concluded (survivorship bias) |
| A3 | Rating by install bin | Non-linear: ~4.4-4.6 below 100 installs (unreliable), dip to ~4.02 at 5K-50K, rise to 4.39 at 100M+; spread shrinks from std 0.8 to 0.19 |
| A4 | Review sentiment & themes | 64% positive / 21% negative / 14% neutral. Sentiment tracks rating (ρ = +0.30). Negatives: lag 2.3x, crashes 2.1x, login 2.0x, ads 1.7x, support 1.5x. Positives: usefulness 5.6x, ease of use 2.4x, fun 2.3x |
| A5 | Genre vs rating | 0.46-star spread (p < 1e-40). High: Events 4.44, Puzzle 4.37, Art & Design 4.35. Low: Dating 3.98, Maps & Navigation 4.04, Tools 4.04. Puzzle/Personalization consistently high; Tools large, low and inconsistent |

## 4. What predicts success?

A random forest on pre-launch/metadata attributes (excluding reviews and rating, which are outcomes) predicts **1M+ installs with AUC 0.84** and **rating >= 4.0 with AUC 0.69**. By permutation importance:

- **Popularity:** update recency (0.084) > category (0.069) > size (0.062; +0.033 for unknown size) >> price, paid/free, content rating (all <= 0.013).
- **High rating:** update recency (0.087) > category (0.067) > minimum Android version (0.027) > size (0.021).

Ratings are only weakly predictable from metadata, which suggests they depend mostly on execution quality (stability, speed, usefulness). These are associations, not causal effects.

## 5. Recommendations

| Team | Recommendations |
|---|---|
| **App developers** | Make crash-free, fast, low-friction sign-in a release gate. Ship at least monthly, midweek. Keep app size in line with the category norm instead of cutting features to shrink it. |
| **Product managers** | Set the launch target at 4.3+. Protect ratings through the 1K-50K install "valley" with staged rollouts and fast bug fixes. Prefer free-with-monetisation for reach; if paid, price around $1-5. |
| **Marketing** | Lead with usefulness, ease of use and fun. Prompt satisfied users for reviews early. Use paid-app audiences' higher engagement for social proof. |
| **Senior management** | Prioritise categories that balance quality and reach (Education, Photography, Racing/Action/Arcade games). Treat Family and Tools as crowded, high-risk bets. Re-validate with current data before committing budget. |
| **External stakeholders** | Users reward utility and punish ads and instability, so ad load is a rating risk. Advertisers find the reach in Game, Communication and Tools; partners may target Education and Photography audiences for high satisfaction. |

## 6. Limitations and ethics

- Data is an **August 2018 snapshot**; behaviour and market share have likely changed.
- **Installs are lower-bound buckets**; totals are approximate.
- **One update date per app** and survivorship bias prevent true cadence/seasonality analysis.
- **Associations only**: recency, size and installs are tangled with team size and budget.
- **15% of apps have no rating** (excluded, not imputed). Reviews cover only 816 apps, so text findings are directional; themes are keyword groups.
- **Privacy:** review text is public and unidentified; analysis stays at app/theme level and does not attempt to identify reviewers. The brief's closing notes about patient/loan data are template carry-over and do not apply here.

## 7. Next steps

Refresh with current Play Store data, collect update history to measure real cadence, expand review coverage, and test the recommendations with staged-rollout or A/B experiments.
