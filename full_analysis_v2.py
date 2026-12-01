"""
================================================================================
 THE EFFECT OF E-COMMERCE LOGISTICS PERFORMANCE ON CUSTOMER SENTIMENT
 Single script reproducing ALL analyses, tables and figures of the REVISED paper
 (version 2 - major revision)
================================================================================

WHAT IS NEW IN VERSION 2 (reviewer requests)
--------------------------------------------
* Hyperparameters of all six models are selected by grid search
  (3-fold stratified CV on the training set, ROC-AUC). Set RUN_SEARCH = True
  to repeat the search (slow); otherwise the selected values are used.   [R2-4]
* Ablation F1 values use the same validation-calibrated threshold as the main
  model tables (no fixed 0.5 threshold any more).                         [R1-4]
* Sensitivity of Task B to the dissatisfaction definition
  (score <= 3, score <= 2, score 3 excluded).                             [R1-1]
* Timing of each rating relative to delivery (review-solicitation design),
  by delay interval and by delay day; 2017/2018 and regional robustness. [R2-1, R1-6]
* Selection bias of the comment subset: theme rates within star ratings,
  Mantel-Haenszel odds ratios and inverse-probability weighting.         [R1-3]
* Lexicon description and validation: size, coverage, AUC against star
  ratings, negation-aware variant.                                       [R1-2]
* Effect sizes for all tests (epsilon-squared, eta-squared, rank-biserial r)
  and adjacent-interval Mann-Whitney tests with Holm correction.         [R2-3]

USAGE
-----
1) Python 3.9+ with: pandas numpy scipy scikit-learn matplotlib
   (results in the paper were produced with Python 3.13, pandas 3.0.5,
    numpy 2.5.3, scipy 1.18.1, scikit-learn 1.9.1, matplotlib 3.11.2;
    other versions can change the third decimal of tree-based models)
2) Put the 6 Olist CSV files next to this script or in a "data" subfolder.
3) python full_analysis_v2.py

OUTPUTS ("output" folder; numbering follows the revised paper)
---------------------------------------------------------------
figure1.png ... figure12.png
table03_preprocessing.csv, table06_hyperparameters.csv, table07_descriptive.csv,
table08_score_distribution.csv, table09_tests.csv, table10_delay_intervals.csv,
table11_rating_timing.csv, table12_states.csv, table13_model_A.csv,
table14_model_B.csv, table15_sensitivity.csv, table16_ablation.csv,
table17_themes.csv  (Tables 1, 2, 4 and 5 contain no computed data)
plus JSON files with all intermediate results.
================================================================================
"""

import json
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
pd.set_option("display.width", 200)

RUN_SEARCH = False   # True: repeat the grid search (about 45 minutes on 2 CPU cores)


def find_data_folder():
    for candidate in [Path("."), Path("data"), Path("veri")]:
        if (candidate / "olist_orders_dataset.csv").exists():
            return candidate
    sys.exit("ERROR: olist_orders_dataset.csv not found. Put the CSV files in "
             "the same folder as this script or in a 'data' subfolder.")


U = find_data_folder()
OUT = Path("output"); OUT.mkdir(exist_ok=True)
BLUES = ["#2b3a55", "#4a6fa5", "#7f9ec4", "#b9c9dd", "#d9d9d9"]
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 9, "axes.grid": True, "grid.alpha": .3, "grid.linestyle": ":",
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 300, "savefig.bbox": "tight"})


def section(no, title):
    print(f"\n{'=' * 70}\nSECTION {no}: {title}\n{'=' * 70}", flush=True)


def dump(obj, name):
    json.dump(obj, open(OUT / name, "w", encoding="utf-8"), indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))


# ==========================================================================
# SECTION 1 - DATA LOADING, MERGING AND FILTERING (Table 3)
# ==========================================================================
section(1, "Data loading, merging and filtering")
orders    = pd.read_csv(U / "olist_orders_dataset.csv")
items     = pd.read_csv(U / "olist_order_items_dataset.csv")
reviews   = pd.read_csv(U / "olist_order_reviews_dataset.csv")
products  = pd.read_csv(U / "olist_products_dataset.csv")
customers = pd.read_csv(U / "olist_customers_dataset.csv")
sellers   = pd.read_csv(U / "olist_sellers_dataset.csv")
log = {"raw_orders": len(orders)}
o = orders[orders.order_status == "delivered"].copy()
log["delivered_only"] = len(o)
date_cols = ["order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
             "order_delivered_customer_date", "order_estimated_delivery_date"]
for c in date_cols:
    o[c] = pd.to_datetime(o[c], errors="coerce")
o = o.dropna(subset=date_cols)
log["complete_dates"] = len(o)
o["delivery_time"]  = (o.order_delivered_customer_date - o.order_purchase_timestamp).dt.total_seconds() / 86400
o["estimated_time"] = (o.order_estimated_delivery_date - o.order_purchase_timestamp).dt.total_seconds() / 86400
o["delay_days"]     = (o.order_delivered_customer_date - o.order_estimated_delivery_date).dt.total_seconds() / 86400
o["approval_hours"] = (o.order_approved_at - o.order_purchase_timestamp).dt.total_seconds() / 3600
o["handling_time"]  = (o.order_delivered_carrier_date - o.order_approved_at).dt.total_seconds() / 86400
o["transit_time"]   = (o.order_delivered_customer_date - o.order_delivered_carrier_date).dt.total_seconds() / 86400
o["purchase_month"] = o.order_purchase_timestamp.dt.month
o["purchase_dow"]   = o.order_purchase_timestamp.dt.dayofweek
o["purchase_hour"]  = o.order_purchase_timestamp.dt.hour
o["weekend"] = (o.purchase_dow >= 5).astype(int)
o["year"] = o.order_purchase_timestamp.dt.year
bad = (o.delivery_time <= 0) | (o.estimated_time <= 0) | (o.approval_hours < 0) | (o.transit_time < 0)
log["inconsistent_removed"] = int(bad.sum())
o = o[~bad]
log["durations_clean"] = len(o)
it = items.merge(products, on="product_id", how="left")
it["volume_cm3"] = it.product_length_cm * it.product_height_cm * it.product_width_cm
agg = it.groupby("order_id").agg(
    n_items=("order_item_id", "max"), n_sellers=("seller_id", "nunique"),
    basket_value=("price", "sum"), freight_value=("freight_value", "sum"),
    mean_weight=("product_weight_g", "mean"), mean_volume=("volume_cm3", "mean"),
    mean_photos=("product_photos_qty", "mean")).reset_index()
first_item = it.sort_values(["order_id", "order_item_id"]).groupby("order_id").first().reset_index()[
    ["order_id", "seller_id", "product_category_name"]]
agg = agg.merge(first_item, on="order_id", how="left")
o = o.merge(agg, on="order_id", how="inner")
log["item_matched"] = len(o)
o = o.merge(customers[["customer_id", "customer_state", "customer_city"]], on="customer_id", how="left")
o = o.merge(sellers[["seller_id", "seller_state"]], on="seller_id", how="left")
o["same_state"] = (o.customer_state == o.seller_state).astype(int)
region = {"AC": "North", "AP": "North", "AM": "North", "PA": "North", "RO": "North", "RR": "North",
          "TO": "North", "AL": "Northeast", "BA": "Northeast", "CE": "Northeast", "MA": "Northeast",
          "PB": "Northeast", "PE": "Northeast", "PI": "Northeast", "RN": "Northeast", "SE": "Northeast",
          "DF": "Center-West", "GO": "Center-West", "MT": "Center-West", "MS": "Center-West",
          "ES": "Southeast", "MG": "Southeast", "RJ": "Southeast", "SP": "Southeast",
          "PR": "South", "RS": "South", "SC": "South"}
o["customer_region"] = o.customer_state.map(region)
o["seller_region"] = o.seller_state.map(region)
o["same_region"] = (o.customer_region == o.seller_region).astype(int)
# reviews: keep the most recent record per order; survey dates kept for the timing analysis (v2)
reviews["review_creation_date"] = pd.to_datetime(reviews.review_creation_date, errors="coerce")
reviews["review_answer_timestamp"] = pd.to_datetime(reviews.review_answer_timestamp, errors="coerce")
reviews = reviews.sort_values("review_creation_date").drop_duplicates(subset="order_id", keep="last")
o = o.merge(reviews[["order_id", "review_score", "review_comment_message", "review_comment_title",
                     "review_creation_date", "review_answer_timestamp"]], on="order_id", how="inner")
log["review_matched"] = len(o)
o["freight_ratio"] = o.freight_value / o.basket_value.replace(0, np.nan)
o["delayed"] = (o.delay_days > 0).astype(int)
o["satisfied"] = (o.review_score >= 4).astype(int)
o["estimate_ratio"] = o.delivery_time / o.estimated_time
o["has_review"] = o.review_comment_message.notna().astype(int)
o["review_length"] = o.review_comment_message.fillna("").str.len()
o["product_category_name"] = o.product_category_name.fillna("unknown")
for c in ["mean_weight", "mean_volume", "mean_photos", "freight_ratio"]:
    o[c] = o[c].fillna(o[c].median())
log["final_sample"] = len(o)
print(json.dumps(log, indent=1))
t3 = pd.DataFrame([
    ["0", "Raw order records", log["raw_orders"]],
    ["1", "Orders with delivered status only", log["delivered_only"]],
    ["2", "Records with all five date fields complete", log["complete_dates"]],
    ["3", "Logically inconsistent durations removed", log["durations_clean"]],
    ["4", "Matched with order item information", log["item_matched"]],
    ["5", "Matched with review records (final sample)", log["review_matched"]],
], columns=["Step", "Operation", "Remaining records"])
t3.to_csv(OUT / "table03_preprocessing.csv", index=False, encoding="utf-8-sig")

# ==========================================================================
# SECTION 2 - DESCRIPTIVE AND STATISTICAL ANALYSIS (Tables 7-10, 12)
# ==========================================================================
section(2, "Descriptive statistics and hypothesis tests")
R = {"n": len(o)}
num_vars = ["delivery_time", "estimated_time", "delay_days", "handling_time", "transit_time",
            "approval_hours", "basket_value", "freight_value", "freight_ratio", "n_items",
            "mean_weight", "review_score"]
desc = o[num_vars].describe(percentiles=[.25, .5, .75]).T[["mean", "std", "min", "25%", "50%", "75%", "max"]]
desc["skewness"] = o[num_vars].skew()
desc.round(2).to_csv(OUT / "table07_descriptive.csv", encoding="utf-8-sig")
late, ontime = o[o.delayed == 1], o[o.delayed == 0]
R["late_n"], R["ontime_n"] = len(late), len(ontime)
R["late_mean_score"], R["ontime_mean_score"] = float(late.review_score.mean()), float(ontime.review_score.mean())
R["late_satisfied"], R["ontime_satisfied"] = float(late.satisfied.mean()), float(ontime.satisfied.mean())
t8 = pd.DataFrame({
    "On time (%)": (ontime.review_score.value_counts(normalize=True).sort_index() * 100).round(2),
    "Delayed (%)": (late.review_score.value_counts(normalize=True).sort_index() * 100).round(2)})
t8.loc["Mean rating"] = [round(R["ontime_mean_score"], 2), round(R["late_mean_score"], 2)]
t8.loc["Satisfaction (%)"] = [round(100 * R["ontime_satisfied"], 2), round(100 * R["late_satisfied"], 2)]
t8.to_csv(OUT / "table08_score_distribution.csv", encoding="utf-8-sig")

# RQ2: chi-square + Cramer's V
ct = pd.crosstab(o.review_score, o.delayed)
chi2, p_chi, dof, _ = stats.chi2_contingency(ct)
R["chi2"] = float(chi2)
R["cramers_v"] = float(np.sqrt(chi2 / (len(o) * min(ct.shape[0] - 1, ct.shape[1] - 1))))


def mwu_with_z(a, b):
    """Mann-Whitney U (two-sided), tie-corrected z and rank-biserial r = 1 - 2U/(n1 n2)."""
    res = stats.mannwhitneyu(a, b, alternative="two-sided", method="asymptotic")
    n1, n2 = len(a), len(b)
    _, cnt = np.unique(np.concatenate([a, b]), return_counts=True)
    sigma = np.sqrt(n1 * n2 / 12 * ((n1 + n2 + 1) - (cnt ** 3 - cnt).sum() / ((n1 + n2) * (n1 + n2 - 1))))
    return float(res.statistic), float((res.statistic - n1 * n2 / 2) / sigma), float(res.pvalue), \
        float(1 - 2 * res.statistic / (n1 * n2))


# RQ1: Mann-Whitney U (primary) + rank-biserial; Cohen's d supplementary
u_stat, z_u, p_u, R["rank_biserial"] = mwu_with_z(late.review_score.values, ontime.review_score.values)
pooled_sd = np.sqrt(((len(late) - 1) * late.review_score.var() + (len(ontime) - 1) * ontime.review_score.var())
                    / (len(late) + len(ontime) - 2))
R["cohens_d"] = float((ontime.review_score.mean() - late.review_score.mean()) / pooled_sd)

# RQ3: eight intervals, Kruskal-Wallis (epsilon^2), ANOVA (eta^2), adjacent MWU with Holm
cuts = [-1000, -20, -10, -5, 0, 3, 7, 15, 1000]
labels = [">20 days early", "10-20 days early", "5-10 days early", "0-5 days early",
          "1-3 days late", "4-7 days late", "8-15 days late", ">15 days late"]
o["delay_group"] = pd.cut(o.delay_days, bins=cuts, labels=labels)
grp = o.groupby("delay_group", observed=True).agg(
    n=("review_score", "size"), mean_rating=("review_score", "mean"), satisfaction=("satisfied", "mean"),
    score1_rate=("review_score", lambda s: (s == 1).mean())).reset_index()
group_scores = [g.review_score.values for _, g in o.groupby("delay_group", observed=True)]
f_stat, p_f = stats.f_oneway(*group_scores)
h_stat, p_h = stats.kruskal(*group_scores)
n_all, k_groups = len(o), len(group_scores)
R["anova_F"], R["kruskal_H"] = float(f_stat), float(h_stat)
R["kw_epsilon2"] = float(h_stat / (n_all - 1))
R["anova_eta2"] = float(f_stat * (k_groups - 1) / (f_stat * (k_groups - 1) + (n_all - k_groups)))
pairs = []
for i in range(k_groups - 1):
    uu, pp = stats.mannwhitneyu(group_scores[i], group_scores[i + 1], alternative="two-sided")
    pairs.append({"pair": f"{labels[i]} vs {labels[i + 1]}", "p": float(pp),
                  "r": float(1 - 2 * uu / (len(group_scores[i]) * len(group_scores[i + 1])))})
ps = np.array([q["p"] for q in pairs]); order_ = np.argsort(ps); running = 0.0
for rank, idx in enumerate(order_):                       # Holm step-down adjustment
    running = max(running, min(1.0, (len(ps) - rank) * ps[idx]))
    pairs[idx]["p_holm"] = running
R["adjacent_pairs"] = pairs
grp["share_%"] = (100 * grp.n / len(o)).round(1)
grp[["satisfaction", "score1_rate"]] = (100 * grp[["satisfaction", "score1_rate"]]).round(1)
grp["mean_rating"] = grp.mean_rating.round(2)
grp["abs_r_vs_previous"] = [None] + [f"{abs(q['r']):.3f}" + (" (n.s.)" if q["p_holm"] >= 0.05 else "") for q in pairs]
grp.to_csv(OUT / "table10_delay_intervals.csv", index=False, encoding="utf-8-sig")

# RQ4: state level and same-state comparison
st = o.groupby("customer_state").agg(
    n=("review_score", "size"), mean_delivery=("delivery_time", "mean"), delay_rate=("delayed", "mean"),
    mean_rating=("review_score", "mean"), satisfaction=("satisfied", "mean"),
    mean_freight=("freight_value", "mean")).reset_index()
st = st[st.n >= 200].sort_values("mean_delivery")
rho_st, p_st = stats.spearmanr(st.mean_delivery, st.mean_rating)
rho_st2, p_st2 = stats.spearmanr(st.delay_rate, st.satisfaction)
R["state_rho"], R["state_rho_delay"], R["n_states"] = float(rho_st), float(rho_st2), int(len(st))
st.round(3).to_csv(OUT / "table12_states.csv", index=False, encoding="utf-8-sig")
ss_u, ss_z, ss_p, ss_r = mwu_with_z(o[o.same_state == 1].review_score.values, o[o.same_state == 0].review_score.values)
R["same_state"] = {"U": ss_u, "z": ss_z, "p": ss_p, "abs_r": abs(ss_r),
                   "mean_score_same": float(o[o.same_state == 1].review_score.mean()),
                   "mean_score_diff": float(o[o.same_state == 0].review_score.mean())}

t9 = pd.DataFrame([
    ["RQ2", "Chi-square independence (score x delay)", f"chi2(4) = {chi2:,.2f}", f"{p_chi:.3g}", f"Cramer's V = {R['cramers_v']:.3f}"],
    ["RQ1", "Mann-Whitney U (score; delayed vs. on time)", f"U = {u_stat:,.0f}; z = {z_u:.2f}", f"{p_u:.3g}",
     f"Rank-biserial r = {R['rank_biserial']:.3f}"],
    ["RQ1", "Independent-groups mean difference (supplementary)", "-", "< 0.001", f"Cohen's d = {R['cohens_d']:.3f}"],
    ["RQ3", "Kruskal-Wallis (eight intervals)", f"H = {h_stat:,.2f}", f"{p_h:.3g}", f"epsilon2 = {R['kw_epsilon2']:.3f}"],
    ["RQ3", "One-way ANOVA (eight intervals; robustness check)", f"F(7) = {f_stat:,.2f}", f"{p_f:.3g}", f"eta2 = {R['anova_eta2']:.3f}"],
    ["RQ4", "Mann-Whitney U (same state vs. different state)", f"U = {ss_u:,.0f}; z = {ss_z:.2f}", f"{ss_p:.3g}",
     f"Rank-biserial r = {abs(ss_r):.3f}"],
    ["RQ4", f"Spearman (state level: delivery time vs. rating; n = {len(st)})", f"rho = {rho_st:.3f}", f"{p_st:.3g}", "-"],
    ["RQ4", f"Spearman (state level: delay rate vs. satisfaction; n = {len(st)})", f"rho = {rho_st2:.3f}", f"{p_st2:.3g}", "-"],
], columns=["RQ", "Test", "Statistic", "p-value", "Effect size"])
t9.to_csv(OUT / "table09_tests.csv", index=False, encoding="utf-8-sig")
print(t9.to_string(index=False))
corr_vars = ["delay_days", "delivery_time", "estimated_time", "handling_time", "transit_time",
             "approval_hours", "freight_value", "freight_ratio", "basket_value", "n_items", "mean_weight"]
R["spearman_with_score"] = {c: round(float(stats.spearmanr(o[c], o.review_score)[0]), 4) for c in corr_vars}
corr_mat = o[["review_score", "delay_days", "delivery_time", "estimated_time", "handling_time",
              "transit_time", "freight_value", "basket_value", "n_items"]].corr(method="spearman")

# ---------------------------------------------------------------- SECTION 2b - timing of the rating (Table 11)
section("2b", "Timing of the rating relative to delivery (review-solicitation design)")
o["answered_before_delivery"] = (o.review_answer_timestamp < o.order_delivered_customer_date).astype(int)
o["survey_minus_deliv"] = (o.review_creation_date - o.order_delivered_customer_date.dt.normalize()).dt.days
o["survey_minus_est"] = (o.review_creation_date - o.order_estimated_delivery_date.dt.normalize()).dt.days
TM = {"ontime_survey_day_after_share": float((o[o.delayed == 0].survey_minus_deliv == 1).mean()),
      "delayed_survey_minus_est_median": float(o[o.delayed == 1].survey_minus_est.median()),
      "delayed_survey_minus_deliv_median": float(o[o.delayed == 1].survey_minus_deliv.median()),
      "answer_lag_median_days": float(((o.review_answer_timestamp - o.review_creation_date).dt.total_seconds() / 86400).median()),
      "answered_before_delivery_by_delay": o.groupby("delayed").answered_before_delivery.mean().round(4).to_dict()}
rows = []
for g, dg in o.groupby("delay_group", observed=True):
    post, pre = dg[dg.answered_before_delivery == 0], dg[dg.answered_before_delivery == 1]
    rows.append({"delay_interval": g, "n": len(dg), "rated_before_delivery_%": round(100 * dg.answered_before_delivery.mean(), 1),
                 "satisfaction_rated_after_%": round(100 * post.satisfied.mean(), 1), "n_after": len(post),
                 "satisfaction_rated_before_%": round(100 * pre.satisfied.mean(), 1) if len(pre) else None, "n_before": len(pre)})
pd.DataFrame(rows).to_csv(OUT / "table11_rating_timing.csv", index=False, encoding="utf-8-sig")
o["late_day"] = np.where(o.delay_days > 0, np.ceil(o.delay_days), 0).clip(max=11)


def day_profile(dd):
    t = dd.groupby("late_day").agg(n=("satisfied", "size"), share_rated_before=("answered_before_delivery", "mean"),
                                   satisfaction=("satisfied", "mean"))
    t["satisfaction_rated_after"] = dd[dd.answered_before_delivery == 0].groupby("late_day").satisfied.mean()
    return t.round(4)


profiles = {"all": day_profile(o), "2017": day_profile(o[o.year == 2017]), "2018": day_profile(o[o.year == 2018]),
            "southeast": day_profile(o[o.customer_region == "Southeast"]),
            "other_regions": day_profile(o[o.customer_region != "Southeast"])}
for k, v in profiles.items():
    v.to_csv(OUT / f"timing_by_delay_day_{k}.csv", encoding="utf-8-sig")
    s_ = v.satisfaction.values; idx = v.index.values
    drops = {int(idx[i + 1]): float(s_[i] - s_[i + 1]) for i in range(len(s_) - 1) if idx[i + 1] <= 10}
    TM[f"largest_single_day_drop_{k}"] = max(drops.items(), key=lambda t: t[1])
post_all = o[o.answered_before_delivery == 0]
lt_, ot_ = post_all[post_all.delayed == 1], post_all[post_all.delayed == 0]
psd = np.sqrt(((len(lt_) - 1) * lt_.review_score.var() + (len(ot_) - 1) * ot_.review_score.var()) / (len(post_all) - 2))
TM["rated_after_delivery_only"] = {"mean_ontime": float(ot_.review_score.mean()), "mean_delayed": float(lt_.review_score.mean()),
                                   "sat_ontime": float(ot_.satisfied.mean()), "sat_delayed": float(lt_.satisfied.mean()),
                                   "cohens_d": float((ot_.review_score.mean() - lt_.review_score.mean()) / psd)}
TM["delayed_rated_before_satisfaction"] = float(o[(o.delayed == 1) & (o.answered_before_delivery == 1)].satisfied.mean())
print(pd.DataFrame(rows).to_string(index=False)); print(json.dumps(TM, indent=1, default=str))
R["timing"] = TM
R["delay_groups"] = grp.to_dict("records")
R["states"] = st.round(4).to_dict("records")
R["review_coverage_of_clean_orders"] = log["review_matched"] / log["item_matched"]
dump(R, "descriptive.json")

# ==========================================================================
# SECTION 3 - FEATURE ENGINEERING
# ==========================================================================
section(3, "Feature engineering")
top_cat = o.product_category_name.value_counts().head(20).index
o["cat"] = np.where(o.product_category_name.isin(top_cat), o.product_category_name, "other")
top_sst = o.seller_state.value_counts().head(10).index
o["seller_st"] = np.where(o.seller_state.isin(top_sst), o.seller_state, "other")
top_cst = o.customer_state.value_counts().head(15).index
o["cust_st"] = np.where(o.customer_state.isin(top_cst), o.customer_state, "other")
cat_vars = ["cat", "seller_st", "cust_st"]
A_num = ["estimated_time", "approval_hours", "basket_value", "freight_value", "freight_ratio",
         "n_items", "n_sellers", "mean_weight", "mean_volume", "mean_photos",
         "same_state", "same_region", "purchase_month", "purchase_dow", "purchase_hour", "weekend", "year"]
B_logistics = ["delay_days", "delayed", "delivery_time", "estimated_time", "handling_time",
               "transit_time", "approval_hours", "estimate_ratio"]
B_other = ["basket_value", "freight_value", "freight_ratio", "n_items", "n_sellers",
           "mean_weight", "mean_volume", "mean_photos", "same_state", "same_region",
           "purchase_month", "purchase_dow", "purchase_hour", "weekend", "year"]
B_num = B_logistics + B_other
for c in ["delivery_time", "estimated_time", "handling_time", "transit_time", "approval_hours",
          "basket_value", "freight_value", "freight_ratio", "mean_weight", "mean_volume", "estimate_ratio"]:
    lo, hi = o[c].quantile([0.01, 0.99])
    o[c] = o[c].clip(lo, hi)
X_A, y_A = o[A_num + cat_vars].copy(), o.delayed.values
X_B, y_B = o[B_num + cat_vars].copy(), (1 - o.satisfied).values   # positive class = dissatisfied (score <= 3)

# ==========================================================================
# SECTION 4 - HYPERPARAMETER SEARCH AND MODEL COMPARISON (Tables 6, 13, 14)
# ==========================================================================
section(4, "Hyperparameter search and model comparison")
NAMES = ["Logistic Regression", "Decision Tree (CART)", "Random Forest", "Extra Trees",
         "Gradient Boosting (HGB)", "Multilayer Perceptron (MLP)"]
BASE = {"Logistic Regression": lambda **p: LogisticRegression(max_iter=400, class_weight="balanced", random_state=42, **p),
        "Decision Tree (CART)": lambda **p: DecisionTreeClassifier(class_weight="balanced", random_state=42, **p),
        "Random Forest": lambda **p: RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1, **p),
        "Extra Trees": lambda **p: ExtraTreesClassifier(class_weight="balanced", random_state=42, n_jobs=-1, **p),
        "Gradient Boosting (HGB)": lambda **p: HistGradientBoostingClassifier(max_iter=300, class_weight="balanced",
                                                                             random_state=42, **p),
        "Multilayer Perceptron (MLP)": lambda **p: MLPClassifier(max_iter=200, early_stopping=True, n_iter_no_change=5,
                                                                 random_state=42, **p)}
GRIDS = {"Logistic Regression": ({"C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]}, 2),
         "Decision Tree (CART)": ({"max_depth": [6, 8, 10, 12, 15, None], "min_samples_leaf": [20, 50, 100]}, 2),
         "Random Forest": ({"n_estimators": [150, 300], "max_depth": [12, 18, 24], "min_samples_leaf": [1, 5, 10]}, 1),
         "Extra Trees": ({"n_estimators": [150, 300], "max_depth": [14, 20, 26], "min_samples_leaf": [1, 5, 10]}, 1),
         "Gradient Boosting (HGB)": ({"learning_rate": [0.05, 0.08, 0.12], "max_depth": [6, 8, 10],
                                      "l2_regularization": [0.0, 1.0]}, 1),
         "Multilayer Perceptron (MLP)": ({"hidden_layer_sizes": [(32,), (64, 32), (128, 64)], "alpha": [1e-4, 1e-3, 1e-2],
                                          "learning_rate_init": [0.001, 0.01]}, 2)}
# values selected by the grid search reported in the paper (used when RUN_SEARCH = False)
TUNED = {"A": {"Logistic Regression": {"C": 0.1},
               "Decision Tree (CART)": {"max_depth": 8, "min_samples_leaf": 100},
               "Random Forest": {"max_depth": 24, "min_samples_leaf": 5, "n_estimators": 300},
               "Extra Trees": {"max_depth": 26, "min_samples_leaf": 10, "n_estimators": 300},
               "Gradient Boosting (HGB)": {"l2_regularization": 0.0, "learning_rate": 0.05, "max_depth": 8},
               "Multilayer Perceptron (MLP)": {"alpha": 0.001, "hidden_layer_sizes": (64, 32), "learning_rate_init": 0.01}},
         "B": {"Logistic Regression": {"C": 1.0},
               "Decision Tree (CART)": {"max_depth": 8, "min_samples_leaf": 100},
               "Random Forest": {"max_depth": 18, "min_samples_leaf": 10, "n_estimators": 300},
               "Extra Trees": {"max_depth": 26, "min_samples_leaf": 10, "n_estimators": 300},
               "Gradient Boosting (HGB)": {"l2_regularization": 1.0, "learning_rate": 0.05, "max_depth": 10},
               "Multilayer Perceptron (MLP)": {"alpha": 0.001, "hidden_layer_sizes": (128, 64), "learning_rate_init": 0.001}}}


def preprocessor(num_vars_, cat_vars_=None):
    cat_vars_ = cat_vars if cat_vars_ is None else cat_vars_
    return ColumnTransformer([("num", StandardScaler(), num_vars_),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_vars_)])


TASKS = {"A": (X_A, y_A, A_num), "B": (X_B, y_B, B_num)}
if RUN_SEARCH:
    search_out = {}
    for task, (X, y, nv) in TASKS.items():
        Xtr, _, ytr, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        search_out[task] = {}
        for name in NAMES:
            grid, nj = GRIDS[name]
            gs = GridSearchCV(Pipeline([("pre", preprocessor(nv)), ("m", BASE[name]())]),
                              {f"m__{k}": v for k, v in grid.items()}, scoring="roc_auc",
                              cv=StratifiedKFold(3, shuffle=True, random_state=42), n_jobs=nj, refit=False)
            gs.fit(Xtr, ytr)
            best = {k.replace("m__", ""): v for k, v in gs.best_params_.items()}
            TUNED[task][name] = best
            search_out[task][name] = {"best_params": best, "best_cv_auc": float(gs.best_score_)}
            print(f"  search {task} {name:28s} best CV AUC = {gs.best_score_:.4f} {best}", flush=True)
    dump(search_out, "hyperparameter_search.json")
pd.DataFrame([{"model": n, "grid": str(GRIDS[n][0]), "selected_task_A": str(TUNED["A"][n]),
               "selected_task_B": str(TUNED["B"][n])} for n in NAMES]).to_csv(
    OUT / "table06_hyperparameters.csv", index=False, encoding="utf-8-sig")


def make_model(task, name):
    return BASE[name](**TUNED[task][name])


def calibrate_threshold(make, Xtr, ytr):
    """F1-maximizing decision threshold on an inner validation split of the training set."""
    Xf, Xv, yf, yv = train_test_split(Xtr, ytr, test_size=0.2, random_state=7, stratify=ytr)
    p1 = make(); p1.fit(Xf, yf); sv = p1.predict_proba(Xv)[:, 1]
    pr, rc, th = precision_recall_curve(yv, sv)
    f1s = np.divide(2 * pr * rc, pr + rc, out=np.zeros_like(pr), where=(pr + rc) > 0)
    return float(th[max(0, int(np.nanargmax(f1s)) - 1)]) if len(th) else 0.5


def evaluate(make, X, y, cv_folds=True):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    thr = calibrate_threshold(make, Xtr, ytr)
    p2 = make(); p2.fit(Xtr, ytr); ys = p2.predict_proba(Xte)[:, 1]; yp = (ys >= thr).astype(int)
    r = {"threshold": thr, "accuracy": accuracy_score(yte, yp), "precision": precision_score(yte, yp, zero_division=0),
         "recall": recall_score(yte, yp), "f1": f1_score(yte, yp), "mcc": matthews_corrcoef(yte, yp),
         "auc": roc_auc_score(yte, ys), "pr_auc": average_precision_score(yte, ys),
         "cm": confusion_matrix(yte, yp).tolist(), "pos_share": float(np.mean(y)), "n": int(len(y))}
    if cv_folds:
        cv = cross_val_score(make(), Xtr, ytr, cv=StratifiedKFold(5, shuffle=True, random_state=42),
                             scoring="roc_auc", n_jobs=1)
        r["cv_auc"], r["cv_std"] = float(cv.mean()), float(cv.std())
    fpr, tpr, _ = roc_curve(yte, ys); idx = np.linspace(0, len(fpr) - 1, 250).astype(int)
    return r, {"fpr": fpr[idx].tolist(), "tpr": tpr[idx].tolist(), "auc": r["auc"]}


results, rocs = {}, {}
for task, (X, y, nv) in TASKS.items():
    results[task], rocs[task] = {}, {}
    for name in NAMES:
        t0 = time.time()
        r, roc = evaluate(lambda: Pipeline([("pre", preprocessor(nv)), ("m", make_model(task, name))]), X, y)
        results[task][name], rocs[task][name] = r, roc
        print(f"  {task} {name:28s} thr={r['threshold']:.3f} auc={r['auc']:.4f} f1={r['f1']:.4f} "
              f"cv={r['cv_auc']:.4f}±{r['cv_std']:.4f} ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(results[task]).T[["threshold", "accuracy", "precision", "recall", "f1", "mcc", "auc", "pr_auc",
                                        "cv_auc", "cv_std"]].astype(float).round(4)
    df.to_csv(OUT / f"table{'13' if task == 'A' else '14'}_model_{task}.csv", encoding="utf-8-sig")
    dump(results[task], f"model_{task}.json"); dump(rocs[task], f"roc_{task}.json")
results_A, results_B, roc_A, roc_B = results["A"], results["B"], rocs["A"], rocs["B"]

# ==========================================================================
# SECTION 5 - ABLATION, SENSITIVITY, IMPORTANCE, TEMPORAL VALIDATION (Tables 15, 16)
# ==========================================================================
section(5, "Ablation, sensitivity, variable importance and temporal validation")


def hgb(task, nv, cv_):
    return lambda: Pipeline([("pre", preprocessor(nv, cv_)), ("m", make_model(task, "Gradient Boosting (HGB)"))])


AB = {"ablation": {}}
sets = {"A": {"Estimated delivery window only": (["estimated_time"], []),
              "Product and basket variables only": (["basket_value", "freight_value", "freight_ratio", "n_items",
                                                     "n_sellers", "mean_weight", "mean_volume", "mean_photos"], ["cat"]),
              "Distance and location variables only": (["same_state", "same_region"], ["seller_st", "cust_st"]),
              "All variables": (A_num, cat_vars)},
        "B": {"Delay indicators only": (["delay_days", "delayed"], []),
              "Non-logistics variables only": (B_other, cat_vars),
              "Logistics variables only": (B_logistics, []),
              "All variables": (B_num, cat_vars)}}
for task, dct in sets.items():
    X, y, _ = TASKS[task]; AB["ablation"][task] = {}
    for name, (nv, cv_) in dct.items():
        r, _ = evaluate(hgb(task, nv, cv_), X[nv + cv_], y, cv_folds=False)   # same threshold procedure as Tables 13-14
        AB["ablation"][task][name] = {"n_vars": len(nv) + len(cv_), "threshold": r["threshold"], "auc": r["auc"], "f1": r["f1"]}
        print("  ablation", task, name, {k: round(v, 3) for k, v in AB["ablation"][task][name].items()}, flush=True)
pd.DataFrame([[t, n, v["n_vars"], round(v["auc"], 3), round(v["f1"], 3)] for t in "AB" for n, v in AB["ablation"][t].items()],
             columns=["Task", "Variable set", "n_vars", "AUC", "F1"]).to_csv(OUT / "table16_ablation.csv", index=False,
                                                                             encoding="utf-8-sig")
abl_B = AB["ablation"]["B"]

# sensitivity of Task B to the dissatisfaction definition (Table 15)
AB["sensitivity"] = {}
defs = {"Score <= 3 (main definition)": (np.ones(len(o), bool), (o.review_score <= 3).values),
        "Score <= 2": (np.ones(len(o), bool), (o.review_score <= 2).values),
        "Score 3 excluded (1-2 vs. 4-5)": ((o.review_score != 3).values, (o.review_score <= 2).values)}
sens_rows = []
for name, (mask, yy) in defs.items():
    row = {"n": int(mask.sum()), "pos_share": float(yy[mask].mean())}
    for sname, (nv, cv_) in {"all": (B_num, cat_vars), "logistics": (B_logistics, []),
                             "nonlogistics": (B_other, cat_vars)}.items():
        r, _ = evaluate(hgb("B", nv, cv_), X_B.loc[mask, nv + cv_], yy[mask].astype(int), cv_folds=False)
        row[sname] = {k: r[k] for k in ["threshold", "auc", "pr_auc", "f1"]}
    AB["sensitivity"][name] = row
    sens_rows.append([name, row["n"], round(100 * row["pos_share"], 1), round(row["all"]["auc"], 3),
                      round(row["all"]["pr_auc"], 3), round(row["all"]["f1"], 3), round(row["logistics"]["auc"], 3),
                      round(row["nonlogistics"]["auc"], 3)])
    print("  sensitivity", sens_rows[-1], flush=True)
pd.DataFrame(sens_rows, columns=["Definition", "n", "Positive share (%)", "AUC", "PR-AUC", "F1", "AUC logistics only",
                                 "AUC non-logistics only"]).to_csv(OUT / "table15_sensitivity.csv", index=False,
                                                                   encoding="utf-8-sig")
# permutation importance and temporal validation (tuned gradient boosting)
for task, (X, y, nv) in TASKS.items():
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    p = hgb(task, nv, cat_vars)(); p.fit(Xtr, ytr)
    pi = permutation_importance(p, Xte, yte, n_repeats=5, random_state=42, scoring="roc_auc", n_jobs=1)
    AB[f"importance_{task}"] = [{"variable": a, "mean": float(b), "std": float(c)} for a, b, c in
                                sorted(zip(nv + cat_vars, pi.importances_mean, pi.importances_std), key=lambda t: -t[1])]
    print(f"  importance_{task}:", [(d['variable'], round(d['mean'], 3)) for d in AB[f'importance_{task}'][:5]])
cutoff = pd.Timestamp("2018-05-01")
m_train = (o.order_purchase_timestamp < cutoff).values
for task, (X, y, nv) in TASKS.items():
    p = hgb(task, nv, cat_vars)(); p.fit(X[m_train], y[m_train])
    AB[f"temporal_{task}"] = {"train_n": int(m_train.sum()), "test_n": int((~m_train).sum()),
                              "auc": float(roc_auc_score(y[~m_train], p.predict_proba(X[~m_train])[:, 1]))}
    print(f"  temporal {task}:", AB[f"temporal_{task}"])
dump(AB, "ablation.json")

# ==========================================================================
# SECTION 6 - TEXT AND SENTIMENT ANALYSIS (Table 17)
# ==========================================================================
section(6, "Sentiment and theme analysis of review texts")
TX = {}
rev = o[o.review_comment_message.notna()].copy()
TX["review_share"] = float(len(rev) / len(o))
TX["review_rate_by_score"] = o.groupby("review_score").has_review.mean().round(4).to_dict()
TX["review_length_by_score"] = rev.groupby("review_score").review_length.mean().round(1).to_dict()


def tokenize(t):
    return re.sub(r"[^a-zà-ú\s]", " ", t.lower()).split()


themes = {
    "delay": r"atras|demor|fora do prazo|ainda nao cheg|ainda não cheg|nao chegou|não chegou|nao recebi|não recebi|esperando ate|esperando até",
    "not_delivered": r"nao recebi|não recebi|nao chegou|não chegou|nao entregue|não entregue",
    "speed_praise": r"antes do prazo|chegou antes|rapid|agil|ágil|super rapid",
    "product_quality": r"qualidade|quebrad|defeit|danific|estragad",
    "wrong_item": r"errad|diferente|nao era|não era|troca"}
for name, pat in themes.items():
    rev[name] = rev.review_comment_message.str.lower().str.contains(pat, regex=True, na=False).astype(int)
    TX[f"theme_{name}_delayed"] = float(rev[rev.delayed == 1][name].mean())
    TX[f"theme_{name}_ontime"] = float(rev[rev.delayed == 0][name].mean())

# compact domain-specific Portuguese polarity lexicon (34 positive / 36 negative word forms)
pos_words = """bom bons boa boas otimo ótimo otima ótima excelente excelentes perfeito perfeita
recomendo adorei amei gostei satisfeito satisfeita maravilhoso maravilhosa lindo linda
rapido rápido rapida rápida agil ágil parabens parabéns confiavel confiável correto otimos"""
neg_words = """ruim ruins pessimo péssimo pessima péssima horrivel horrível terrivel terrível
atraso atrasado atrasada atrasou demorou demora decepcao decepção decepcionado quebrado
quebrada defeito danificado estragado errado errada faltando falta cancelar cancelado
insatisfeito arrependido lixo pior fraude enganado"""
POS, NEG = set(pos_words.split()), set(neg_words.split())
NEGATORS = {"não", "nao", "nem", "nunca", "jamais"}


def sentiment(t):
    """(positive tokens - negative tokens) / sqrt(number of tokens); all tokens, no stop-word removal."""
    w = tokenize(t)
    if not w:
        return 0.0
    return (sum(1 for x in w if x in POS) - sum(1 for x in w if x in NEG)) / np.sqrt(len(w))


def sentiment_negation(t, window=3):
    """Robustness variant: polarity reversed if a negator occurs among the three preceding tokens."""
    w = tokenize(t)
    if not w:
        return 0.0
    s = 0
    for i, x in enumerate(w):
        pol = 1 if x in POS else (-1 if x in NEG else 0)
        if pol and any(v in NEGATORS for v in w[max(0, i - window):i]):
            pol = -pol
        s += pol
    return s / np.sqrt(len(w))


rev["sentiment"] = rev.review_comment_message.map(sentiment)
rev["sentiment_neg"] = rev.review_comment_message.map(sentiment_negation)
tokens = rev.review_comment_message.map(tokenize)
TX["lexicon_size"] = {"positive": len(POS), "negative": len(NEG)}
TX["sentiment_by_score"] = rev.groupby("review_score").sentiment.mean().round(4).to_dict()
TX["share_positive_sentiment_by_score"] = rev.groupby("review_score").sentiment.apply(lambda s: (s > 0).mean()).round(4).to_dict()
TX["sentiment_score_rho"] = float(stats.spearmanr(rev.sentiment, rev.review_score)[0])
TX["sentiment_delayed"] = float(rev[rev.delayed == 1].sentiment.mean())
TX["sentiment_ontime"] = float(rev[rev.delayed == 0].sentiment.mean())
TX["sentiment_delay_rho"] = float(stats.spearmanr(rev.sentiment, rev.delay_days)[0])
u_s, _, p_s, r_s = mwu_with_z(rev[rev.delayed == 1].sentiment.values, rev[rev.delayed == 0].sentiment.values)
TX["sentiment_mwu"] = {"p": p_s, "r": r_s}
# lexicon validation
polar = rev[rev.review_score != 3]
TX["lexicon_auc_12_vs_45"] = float(roc_auc_score((polar.review_score >= 4).astype(int), polar.sentiment))
TX["lexicon_coverage_any_term"] = float(tokens.map(lambda w: any(x in POS or x in NEG for x in w)).mean())
TX["negation_variant"] = {"rho": float(stats.spearmanr(rev.sentiment_neg, rev.review_score)[0]),
                          "auc_12_vs_45": float(roc_auc_score((polar.review_score >= 4).astype(int), polar.sentiment_neg)),
                          "mean_delayed": float(rev[rev.delayed == 1].sentiment_neg.mean()),
                          "mean_ontime": float(rev[rev.delayed == 0].sentiment_neg.mean())}
vocab = pd.Series([w for s_ in tokens.map(set) for w in s_]).value_counts()
rank = {w: i + 1 for i, w in enumerate(vocab.index)}
TX["lexicon_forms_in_top500"] = int(sum(rank.get(w, 10 ** 9) <= 500 for w in POS | NEG))
TX["vocabulary_size"] = int(len(vocab))
# selection bias of the comment subset
TX["comment_rate_by_score_and_delay"] = o.groupby(["review_score", "delayed"]).has_review.mean().round(4).unstack().to_dict()
TX["delay_theme_within_score"] = {int(s_): float(g[g.delayed == 1].delay.mean() / g[g.delayed == 0].delay.mean())
                                  for s_, g in rev.groupby("review_score")}


def mantel_haenszel(df, col):
    num = den = 0.0
    for _, g in df.groupby("review_score"):
        a = ((g.delayed == 1) & (g[col] == 1)).sum(); b = ((g.delayed == 1) & (g[col] == 0)).sum()
        c = ((g.delayed == 0) & (g[col] == 1)).sum(); d = ((g.delayed == 0) & (g[col] == 0)).sum()
        n = a + b + c + d; num += a * d / n; den += b * c / n
    return float(num / den)


p_comment = o.groupby(["review_score", "delayed"]).has_review.mean().rename("p_comment")
rev = rev.join(p_comment, on=["review_score", "delayed"])
rev["ipw"] = 1 / rev.p_comment
for name in themes:
    a_ = float(np.average(rev[rev.delayed == 1][name], weights=rev[rev.delayed == 1].ipw))
    b_ = float(np.average(rev[rev.delayed == 0][name], weights=rev[rev.delayed == 0].ipw))
    TX[f"ipw_ratio_{name}"] = a_ / b_
    TX[f"mh_or_{name}"] = mantel_haenszel(rev, name)
TX["not_delivered_theme_delayed_by_timing"] = rev[rev.delayed == 1].groupby("answered_before_delivery").not_delivered.mean().round(4).to_dict()
cuts2 = [-1000, -10, -5, 0, 3, 7, 1000]
labels2 = ["10+ early", "5-10 early", "0-5 early", "1-3 late", "4-7 late", "7+ late"]
rev["dg"] = pd.cut(rev.delay_days, bins=cuts2, labels=labels2)
TX["sentiment_by_delay_group"] = rev.groupby("dg", observed=True).agg(
    n=("sentiment", "size"), sentiment=("sentiment", "mean")).round(4).to_dict("index")
dump(TX, "text.json")
t17 = pd.DataFrame([
    ["Review-writing rate (%)", round(100 * o[o.delayed == 1].has_review.mean(), 1),
     round(100 * o[o.delayed == 0].has_review.mean(), 1), None, None, None]] + [
    [f"Theme: {n} (%)", round(100 * TX[f"theme_{n}_delayed"], 1), round(100 * TX[f"theme_{n}_ontime"], 1),
     round(TX[f"theme_{n}_delayed"] / TX[f"theme_{n}_ontime"], 2), round(TX[f"ipw_ratio_{n}"], 2),
     round(TX[f"mh_or_{n}"], 2)] for n in themes] + [
    ["Mean sentiment score", round(TX["sentiment_delayed"], 3), round(TX["sentiment_ontime"], 3), None, None, None]],
    columns=["Indicator", "Delayed", "On time", "Ratio", "IPW-adjusted ratio", "Score-stratified OR (MH)"])
t17.to_csv(OUT / "table17_themes.csv", index=False, encoding="utf-8-sig")
print(t17.to_string(index=False))

# ==========================================================================
# SECTION 7 - FIGURES (figure1 ... figure12, numbered as in the paper)
# ==========================================================================
section(7, "Producing the figures")
fig, ax = plt.subplots(figsize=(7.8, 3.3)); ax.axis("off"); ax.grid(False)
top_boxes = [("Raw data\n(6 tables)", 0.09), ("Merging and\nfiltering", 0.295), ("Feature\nengineering", 0.50),
             ("Exploratory and\nstatistical analysis", 0.705), ("Machine learning\nmodels", 0.91)]
BW, BH = 0.19, 0.30
for text, x in top_boxes:
    ax.add_patch(FancyBboxPatch((x - BW / 2, 0.54), BW, BH, boxstyle="round,pad=0.010", fc=BLUES[3], ec=BLUES[0], lw=1.1))
    ax.text(x, 0.69, text, ha="center", va="center", fontsize=7.9)
for i in range(len(top_boxes) - 1):
    ax.add_patch(FancyArrowPatch((top_boxes[i][1] + BW / 2 + 0.006, 0.69), (top_boxes[i + 1][1] - BW / 2 - 0.006, 0.69),
                                 arrowstyle="-|>", mutation_scale=11, lw=1.1, color=BLUES[0]))
bottom_boxes = [(f"{len(o):,} orders\n(delivered)", 0.295), ("17 + 23 numeric and\n3 categorical features", 0.53),
                ("Task A: delay\nTask B: dissatisfaction", 0.815)]
BW2, BH2 = 0.25, 0.26
for text, x in bottom_boxes:
    ax.add_patch(FancyBboxPatch((x - BW2 / 2, 0.13), BW2, BH2, boxstyle="round,pad=0.010", fc="white", ec=BLUES[1],
                                lw=.9, ls="--"))
    ax.text(x, 0.26, text, ha="center", va="center", fontsize=7.5, color=BLUES[0])
for x0, x1 in [(0.295, 0.295), (0.50, 0.53), (0.91, 0.815)]:
    ax.add_patch(FancyArrowPatch((x0, 0.54), (x1, 0.39), arrowstyle="-|>", mutation_scale=8, lw=.8, color=BLUES[1], ls="--"))
ax.set_xlim(-0.01, 1.01); ax.set_ylim(0.05, 0.95)
plt.savefig(OUT / "figure1.png"); plt.close()

fig, ax = plt.subplots(figsize=(4.8, 3.0))
d = o.review_score.value_counts().sort_index()
ax.bar(d.index, d.values / 1000, color=BLUES[1], edgecolor="white", width=.62)
for i, v in zip(d.index, d.values):
    ax.text(i, v / 1000 + 1.2, f"{100 * v / len(o):.1f}%", ha="center", fontsize=8.5)
ax.set_xlabel("Review score"); ax.set_ylabel("Number of orders (thousands)"); ax.set_ylim(0, 66); ax.set_xticks([1, 2, 3, 4, 5])
plt.tight_layout(); plt.savefig(OUT / "figure2.png"); plt.close()

fig, ax = plt.subplots(figsize=(4.8, 3.0))
ax.hist(o.delay_days.clip(-45, 45), bins=60, color=BLUES[2], edgecolor="white", lw=.3)
ax.axvline(0, color="#8b1a1a", lw=1.3)
ax.text(1.5, ax.get_ylim()[1] * .86, "promised\ndate", fontsize=8.5, color="#8b1a1a")
ax.set_xlabel("Deviation from promised date (days)"); ax.set_ylabel("Number of orders")
plt.tight_layout(); plt.savefig(OUT / "figure3.png"); plt.close()

fig, ax = plt.subplots(figsize=(4.8, 3.0))
ax.hist(o.delivery_time.clip(0, 60), bins=50, color=BLUES[1], edgecolor="white", lw=.3)
med = o.delivery_time.median()
ax.axvline(med, color="#8b1a1a", lw=1.3, ls="--")
ax.text(med + 1.2, ax.get_ylim()[1] * .88, f"median = {med:.1f} days", fontsize=8.5, color="#8b1a1a")
ax.set_xlabel("Delivery time (days)"); ax.set_ylabel("Number of orders")
plt.tight_layout(); plt.savefig(OUT / "figure4.png"); plt.close()

fig, ax1 = plt.subplots(figsize=(6.4, 3.3))
x = np.arange(len(grp))
ax1.bar(x, grp.mean_rating, color=BLUES[2], edgecolor=BLUES[0], lw=.6, width=.62, label="Mean rating")
ax1.set_ylabel("Mean review score"); ax1.set_ylim(0, 5)
ax1.set_xticks(x); ax1.set_xticklabels(grp.delay_group, rotation=28, ha="right", fontsize=7.5)
for i, v in enumerate(grp.mean_rating):
    ax1.text(i, v + .08, f"{v:.2f}", ha="center", fontsize=7)
ax2 = ax1.twinx(); ax2.grid(False)
ax2.plot(x, grp.satisfaction, "o-", color="#8b1a1a", lw=1.4, ms=4, label="Satisfaction rate")
ax2.plot(x, grp.score1_rate, "s--", color="#4a4a4a", lw=1.1, ms=3.4, label="Score-1 rate")
ax2.set_ylabel("Rate (%)"); ax2.set_ylim(0, 100)
h1_, l1_ = ax1.get_legend_handles_labels(); h2_, l2_ = ax2.get_legend_handles_labels()
ax1.legend(h1_ + h2_, l1_ + l2_, fontsize=7.6, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.02), framealpha=1,
           borderaxespad=0)
ax1.axvline(3.5, color="k", lw=.8, ls=":")
plt.tight_layout(); plt.savefig(OUT / "figure5.png"); plt.close()

names = {"review_score": "Score", "delay_days": "Delay", "delivery_time": "Delivery time", "estimated_time": "Estimated time",
         "handling_time": "Handling", "transit_time": "Transit", "freight_value": "Freight", "basket_value": "Basket value",
         "n_items": "No. of items"}
m = corr_mat.copy(); m.index = [names[i] for i in m.index]; m.columns = [names[i] for i in m.columns]
fig, ax = plt.subplots(figsize=(4.9, 4.2)); ax.grid(False)
im = ax.imshow(m.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(m))); ax.set_xticklabels(m.columns, rotation=45, ha="right", fontsize=7.5)
ax.set_yticks(range(len(m))); ax.set_yticklabels(m.index, fontsize=7.5)
for i in range(len(m)):
    for j in range(len(m)):
        v = m.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.6, color="white" if abs(v) > .55 else "black")
plt.colorbar(im, fraction=.045, pad=.03).ax.tick_params(labelsize=7)
plt.tight_layout(); plt.savefig(OUT / "figure6.png"); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
ax[0].scatter(st.mean_delivery, st.mean_rating, s=np.sqrt(st.n) * 1.7, color=BLUES[1], edgecolor=BLUES[0], alpha=.8, lw=.6)
z = np.polyfit(st.mean_delivery, st.mean_rating, 1); xs = np.linspace(st.mean_delivery.min(), st.mean_delivery.max(), 10)
ax[0].plot(xs, np.polyval(z, xs), "--", color="#8b1a1a", lw=1.1)
for _, row in st.iterrows():
    if row.n > 3000 or row.mean_delivery > 20 or row.mean_rating < 3.95:
        ax[0].annotate(row.customer_state, (row.mean_delivery, row.mean_rating), fontsize=6.4, xytext=(3, 3),
                       textcoords="offset points")
ax[0].set_xlabel("Mean delivery time (days)"); ax[0].set_ylabel("Mean rating")
ax[0].set_title(f"(a) State level (ρ = {R['state_rho']:.2f})", fontsize=9)
ax[1].scatter(100 * st.delay_rate, 100 * st.satisfaction, s=np.sqrt(st.n) * 1.7, color=BLUES[2], edgecolor=BLUES[0],
              alpha=.85, lw=.6)
z2 = np.polyfit(100 * st.delay_rate, 100 * st.satisfaction, 1)
xs2 = np.linspace(100 * st.delay_rate.min(), 100 * st.delay_rate.max(), 10)
ax[1].plot(xs2, np.polyval(z2, xs2), "--", color="#8b1a1a", lw=1.1)
ax[1].set_xlabel("Delay rate (%)"); ax[1].set_ylabel("Satisfaction rate (%)")
ax[1].set_title(f"(b) State level (ρ = {R['state_rho_delay']:.2f})", fontsize=9)
plt.tight_layout(); plt.savefig(OUT / "figure7.png"); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2))
for k, (rocd, title) in enumerate([(roc_A, "(a) Task A: delivery delay"), (roc_B, "(b) Task B: dissatisfaction")]):
    for i, (nm, dd) in enumerate(sorted(rocd.items(), key=lambda t: -t[1]["auc"])):
        ax[k].plot(dd["fpr"], dd["tpr"], lw=1.15, color=plt.cm.viridis(i / 6), label=f"{nm} ({dd['auc']:.3f})")
    ax[k].plot([0, 1], [0, 1], color="#444444", ls="--", lw=1.4, label="Random guess (AUC = 0.5)")
    ax[k].set_xlabel("False positive rate"); ax[k].set_ylabel("True positive rate"); ax[k].set_title(title, fontsize=9)
    ax[k].legend(fontsize=5.8, loc="lower right", framealpha=.92)
plt.tight_layout(); plt.savefig(OUT / "figure8.png"); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.9))
for k, (res, title, ticks) in enumerate([(results_A, "(a) Task A: delay", ["On time", "Delayed"]),
                                         (results_B, "(b) Task B: satisfaction", ["Satisfied", "Dissatisfied"])]):
    cm = np.array(res["Gradient Boosting (HGB)"]["cm"]); ax[k].grid(False)
    ax[k].imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax[k].text(j, i, f"{cm[i, j]:,}\n({100 * cm[i, j] / cm[i].sum():.1f}%)", ha="center", va="center",
                       fontsize=7.6, color="white" if cm[i, j] / cm[i].sum() > .55 else "black")
    ax[k].set_xticks([0, 1]); ax[k].set_xticklabels(ticks, fontsize=7.6)
    ax[k].set_yticks([0, 1]); ax[k].set_yticklabels(ticks, fontsize=7.6, rotation=90, va="center")
    ax[k].set_xlabel("Predicted"); ax[k].set_ylabel("Actual"); ax[k].set_title(title, fontsize=9)
plt.tight_layout(); plt.savefig(OUT / "figure9.png"); plt.close()

PRETTY = {"n_items": "Number of items", "delivery_time": "Delivery time", "delay_days": "Delay (days)",
          "cat": "Product category", "mean_volume": "Mean volume", "handling_time": "Handling time",
          "estimate_ratio": "Estimate ratio", "n_sellers": "Number of sellers", "seller_st": "Seller state",
          "mean_weight": "Mean weight", "cust_st": "Customer state", "basket_value": "Basket value",
          "purchase_month": "Purchase month", "estimated_time": "Estimated delivery time", "year": "Year",
          "same_state": "Same state", "freight_value": "Freight value", "approval_hours": "Approval time",
          "transit_time": "Transit time", "freight_ratio": "Freight ratio", "delayed": "Delayed (binary)",
          "same_region": "Same region", "purchase_dow": "Day of week", "purchase_hour": "Hour",
          "weekend": "Weekend", "mean_photos": "Photo count"}
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.3))
for k, (key, title) in enumerate([("importance_A", "(a) Task A"), ("importance_B", "(b) Task B")]):
    dfi = pd.DataFrame(AB[key]).head(10)[::-1]
    ax[k].barh([PRETTY.get(v, v) for v in dfi.variable], dfi["mean"], xerr=dfi["std"], color=BLUES[1],
               edgecolor=BLUES[0], lw=.5, height=.66, error_kw={"lw": .7, "ecolor": "#555"})
    ax[k].set_xlabel("AUC loss (permutation)"); ax[k].set_title(title, fontsize=9); ax[k].tick_params(labelsize=7.4)
plt.tight_layout(); plt.savefig(OUT / "figure10.png"); plt.close()

fig, ax = plt.subplots(figsize=(6.4, 2.7))
dfa = pd.DataFrame(abl_B).T.reset_index().rename(columns={"index": "set"})
short = {"Logistics variables only": "Logistics\nvariables only", "Non-logistics variables only": "Non-logistics\nvariables only",
         "Delay indicators only": "Delay indicators\nonly", "All variables": "All variables"}
dfa["label"] = dfa["set"].map(short); dfa = dfa.sort_values("auc")
ax.barh(dfa.label, dfa.auc, color=[BLUES[2]] * 3 + [BLUES[0]], edgecolor="k", lw=.5, height=.6)
for i, (v, f_) in enumerate(zip(dfa.auc, dfa.f1)):
    ax.text(v + .004, i, f"AUC = {v:.3f} | F1 = {f_:.3f}", va="center", fontsize=7)
ax.set_xlim(.5, .82); ax.set_xlabel("Test-set AUC"); ax.axvline(.5, color="k", lw=.7, ls=":"); ax.tick_params(labelsize=7.4)
plt.tight_layout(); plt.savefig(OUT / "figure11.png"); plt.close()

dg = pd.DataFrame(TX["sentiment_by_delay_group"]).T.reset_index().rename(columns={"index": "group"})
dg[["sentiment", "n"]] = dg[["sentiment", "n"]].astype(float)
fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.6))
ax[0].bar(range(len(dg)), dg.sentiment, color=[BLUES[1] if v > .1 else "#8b1a1a" for v in dg.sentiment],
          edgecolor="white", width=.66)
ax[0].axhline(0, color="k", lw=.7)
ax[0].set_xticks(range(len(dg))); ax[0].set_xticklabels(dg.group, rotation=32, ha="right", fontsize=7)
ax[0].set_ylabel("Mean sentiment score"); ax[0].set_title("(a) Sentiment by delay", fontsize=9)
sc = {int(k): v for k, v in TX["sentiment_by_score"].items()}
ax[1].bar(list(sc.keys()), list(sc.values()), color=BLUES[2], edgecolor=BLUES[0], lw=.6, width=.62)
ax[1].axhline(0, color="k", lw=.7)
ax[1].set_xlabel("Review score"); ax[1].set_ylabel("Mean sentiment score"); ax[1].set_title("(b) Score-sentiment agreement", fontsize=9)
theme_keys = ["delay", "not_delivered", "product_quality", "wrong_item", "speed_praise"]
theme_lab = ["Delay", "Not\ndelivered", "Product\nquality", "Wrong\nitem", "Speed\npraise"]
late_v = [100 * TX[f"theme_{t}_delayed"] for t in theme_keys]
ontime_v = [100 * TX[f"theme_{t}_ontime"] for t in theme_keys]
w = .36; xx = np.arange(len(theme_keys))
ax[2].bar(xx - w / 2, late_v, w, label="Delayed", color="#8b1a1a", edgecolor="white")
ax[2].bar(xx + w / 2, ontime_v, w, label="On time", color=BLUES[2], edgecolor="white")
ax[2].set_xticks(xx); ax[2].set_xticklabels(theme_lab, fontsize=6.6)
ax[2].set_ylabel("Share of reviews (%)"); ax[2].legend(fontsize=7); ax[2].set_title("(c) Thematic term frequency", fontsize=9)
plt.tight_layout(); plt.savefig(OUT / "figure12.png"); plt.close()
print("  12 figures produced.")

section(8, "Summary")
print(f"""Analysis sample              : {len(o):,} orders
Delay rate                   : {100 * o.delayed.mean():.1f}%
Mean rating (on time/late)   : {R['ontime_mean_score']:.2f} / {R['late_mean_score']:.2f}
Rated before delivery (late) : {100 * TM['answered_before_delivery_by_delay'][1]:.1f}%
Task A AUC (tuned HGB)       : {results_A['Gradient Boosting (HGB)']['auc']:.4f}
Task B AUC (tuned HGB)       : {results_B['Gradient Boosting (HGB)']['auc']:.4f}
All outputs written to the "output" folder.""")
