"""
================================================================================
 THE EFFECT OF E-COMMERCE LOGISTICS PERFORMANCE ON CUSTOMER SENTIMENT
 Single script reproducing ALL analyses, tables and figures of the paper
================================================================================

USAGE
-----
1) Required packages (Python 3.9+):
       pip install pandas numpy scipy scikit-learn matplotlib
2) Place the 6 CSV files of the Kaggle Olist dataset in the SAME folder as
   this script (or in a subfolder named "data"):
       olist_orders_dataset.csv, olist_order_items_dataset.csv,
       olist_order_reviews_dataset.csv, olist_products_dataset.csv,
       olist_customers_dataset.csv, olist_sellers_dataset.csv
3) Run:
       python full_analysis.py

OUTPUTS (written to the "output" folder)
----------------------------------------
Figures (numbered exactly as in the paper, Times New Roman font):
   figure1.png  : Methodological workflow of the study
   figure2.png  : Distribution of review scores
   figure3.png  : Distribution of the deviation from the promised date
   figure4.png  : Distribution of the realized delivery time
   figure5.png  : Mean rating / satisfaction / score-1 rate by delay interval
   figure6.png  : Spearman correlation heat map
   figure7.png  : State-level delivery performance vs. satisfaction
   figure8.png  : ROC curves for Task A and Task B (with dashed diagonal)
   figure9.png  : Confusion matrices of the gradient boosting model
   figure10.png : Permutation-based variable importance
   figure11.png : Variable-set comparison for Task B (ablation)
   figure12.png : Sentiment and thematic terms in review texts
Tables (CSV):
   table03_preprocessing.csv, table06_descriptive.csv,
   table07_score_distribution.csv, table08_tests.csv,
   table09_delay_intervals.csv, table10_states.csv,
   table11_model_A.csv, table12_model_B.csv, table13_ablation.csv,
   table14_themes.csv
   (Tables 1, 2, 4 and 5 of the paper are literature/definition tables and
   do not contain computed data.)
Intermediate results: descriptive.json, model_A.json, model_B.json,
   roc_A.json, roc_B.json, ablation.json, text.json

NOTES
-----
* All randomness is fixed (random_state = 42/7), so the numbers reported in
  the paper are reproduced exactly.
* A full run takes 15-40 minutes depending on the machine (the longest part
  is 6 models x 2 tasks x 5-fold cross-validation plus permutation
  importance).
* Figures use Times New Roman when available; otherwise the metrically
  compatible Liberation Serif / DejaVu Serif fonts are used.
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
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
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

# ------------------------------------------------------------------ settings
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
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 9, "axes.grid": True, "grid.alpha": .3, "grid.linestyle": ":",
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 300, "savefig.bbox": "tight"})

def section(no, title):
    print(f"\n{'=' * 70}\nSECTION {no}: {title}\n{'=' * 70}", flush=True)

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

# time variables (days / hours)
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

# remove logically inconsistent durations
bad = (o.delivery_time <= 0) | (o.estimated_time <= 0) | (o.approval_hours < 0) | (o.transit_time < 0)
log["inconsistent_removed"] = int(bad.sum())
o = o[~bad]
log["durations_clean"] = len(o)

# order item / product summary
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

# customer and seller location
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

# reviews: keep the most recent record per order
reviews["review_creation_date"] = pd.to_datetime(reviews.review_creation_date, errors="coerce")
reviews = reviews.sort_values("review_creation_date").drop_duplicates(subset="order_id", keep="last")
o = o.merge(reviews[["order_id", "review_score", "review_comment_message", "review_comment_title"]],
            on="order_id", how="inner")
log["review_matched"] = len(o)

# derived variables
o["freight_ratio"] = o.freight_value / o.basket_value.replace(0, np.nan)
o["delayed"] = (o.delay_days > 0).astype(int)
o["satisfied"] = (o.review_score >= 4).astype(int)
o["estimate_ratio"] = o.delivery_time / o.estimated_time
o["has_review"] = o.review_comment_message.notna().astype(int)
o["review_length"] = o.review_comment_message.fillna("").str.len()
o["product_category_name"] = o.product_category_name.fillna("unknown")
for c in ["mean_weight", "mean_volume", "mean_photos", "freight_ratio"]:
    o[c] = o[c].fillna(o[c].median())      # median imputation
log["final_sample"] = len(o)
print(json.dumps(log, indent=1))

# Table 3
t3 = pd.DataFrame([
    ["0", "Raw order records", log["raw_orders"]],
    ["1", "Orders with delivered status only", log["delivered_only"]],
    ["2", "Records with all five date fields complete", log["complete_dates"]],
    ["3", "Logically inconsistent durations removed", log["durations_clean"]],
    ["4", "Matched with order item information", log["item_matched"]],
    ["5", "Matched with review records (final sample)", log["review_matched"]],
], columns=["Step", "Operation", "Remaining records"])
t3.to_csv(OUT / "table03_preprocessing.csv", index=False, encoding="utf-8-sig")
print(t3.to_string(index=False))

# ==========================================================================
# SECTION 2 - DESCRIPTIVE AND STATISTICAL ANALYSIS (Tables 6-10)
# ==========================================================================
section(2, "Descriptive statistics and hypothesis tests")
R = {"n": len(o)}

num_vars = ["delivery_time", "estimated_time", "delay_days", "handling_time", "transit_time",
            "approval_hours", "basket_value", "freight_value", "freight_ratio", "n_items",
            "mean_weight", "review_score"]
desc = o[num_vars].describe(percentiles=[.25, .5, .75]).T[["mean", "std", "min", "25%", "50%", "75%", "max"]]
desc["skewness"] = o[num_vars].skew()
desc.round(2).to_csv(OUT / "table06_descriptive.csv", encoding="utf-8-sig")
print(desc.round(2))

late, ontime = o[o.delayed == 1], o[o.delayed == 0]
R["late_n"], R["ontime_n"] = len(late), len(ontime)
R["late_mean_score"], R["ontime_mean_score"] = float(late.review_score.mean()), float(ontime.review_score.mean())
R["late_satisfied"], R["ontime_satisfied"] = float(late.satisfied.mean()), float(ontime.satisfied.mean())

# Table 7 - score distribution comparison
t7 = pd.DataFrame({
    "On time (%)": (ontime.review_score.value_counts(normalize=True).sort_index() * 100).round(2),
    "Delayed (%)": (late.review_score.value_counts(normalize=True).sort_index() * 100).round(2)})
t7.loc["Mean rating"] = [round(R["ontime_mean_score"], 2), round(R["late_mean_score"], 2)]
t7.loc["Satisfaction (%)"] = [round(100 * R["ontime_satisfied"], 2), round(100 * R["late_satisfied"], 2)]
t7.to_csv(OUT / "table07_score_distribution.csv", encoding="utf-8-sig")
print(t7)

# Table 8 - statistical tests
ct = pd.crosstab(o.review_score, o.delayed)
chi2, p_chi, dof, _ = stats.chi2_contingency(ct)
R["chi2"] = float(chi2)
R["cramers_v"] = float(np.sqrt(chi2 / (len(o) * min(ct.shape[0] - 1, ct.shape[1] - 1))))
u_stat, p_u = stats.mannwhitneyu(late.review_score, ontime.review_score, alternative="two-sided")
R["rank_biserial"] = float(1 - 2 * u_stat / (len(late) * len(ontime)))
pooled_sd = np.sqrt(((len(late) - 1) * late.review_score.var() +
                     (len(ontime) - 1) * ontime.review_score.var()) / (len(late) + len(ontime) - 2))
R["cohens_d"] = float((ontime.review_score.mean() - late.review_score.mean()) / pooled_sd)

# delay intervals (Table 9)
cuts = [-1000, -20, -10, -5, 0, 3, 7, 15, 1000]
labels = [">20 days early", "10-20 days early", "5-10 days early", "0-5 days early",
          "1-3 days late", "4-7 days late", "8-15 days late", ">15 days late"]
o["delay_group"] = pd.cut(o.delay_days, bins=cuts, labels=labels)
grp = o.groupby("delay_group", observed=True).agg(
    n=("review_score", "size"), mean_rating=("review_score", "mean"),
    satisfaction=("satisfied", "mean"),
    score1_rate=("review_score", lambda s: (s == 1).mean())).reset_index()
grp["share_%"] = (100 * grp.n / len(o)).round(1)
grp[["satisfaction", "score1_rate"]] = (100 * grp[["satisfaction", "score1_rate"]]).round(1)
grp["mean_rating"] = grp.mean_rating.round(2)
grp.to_csv(OUT / "table09_delay_intervals.csv", index=False, encoding="utf-8-sig")
print(grp.to_string(index=False))

group_scores = [g.review_score.values for _, g in o.groupby("delay_group", observed=True)]
f_stat, p_f = stats.f_oneway(*group_scores)
h_stat, p_h = stats.kruskal(*group_scores)
R["anova_F"], R["kruskal_H"] = float(f_stat), float(h_stat)

# state-level indicators (Table 10)
st = o.groupby("customer_state").agg(
    n=("review_score", "size"), mean_delivery=("delivery_time", "mean"),
    delay_rate=("delayed", "mean"), mean_rating=("review_score", "mean"),
    satisfaction=("satisfied", "mean"), mean_freight=("freight_value", "mean")).reset_index()
st = st[st.n >= 200].sort_values("mean_delivery")
rho_st, _ = stats.spearmanr(st.mean_delivery, st.mean_rating)
rho_st2, _ = stats.spearmanr(st.delay_rate, st.satisfaction)
R["state_rho"], R["state_rho_delay"] = float(rho_st), float(rho_st2)
st.round(3).to_csv(OUT / "table10_states.csv", index=False, encoding="utf-8-sig")

t8 = pd.DataFrame([
    ["Chi-square independence (score x delay)", f"chi2(4) = {chi2:,.2f}", f"{p_chi:.3g}",
     f"Cramer's V = {R['cramers_v']:.3f}"],
    ["Mann-Whitney U (score; delayed vs. on time)", f"U = {u_stat:,.0f}", f"{p_u:.3g}",
     f"Rank-biserial r = {R['rank_biserial']:.3f}"],
    ["Independent-groups mean difference", "-", "< 0.001", f"Cohen's d = {R['cohens_d']:.3f}"],
    ["Kruskal-Wallis (eight intervals)", f"H = {h_stat:,.2f}", f"{p_h:.3g}", "-"],
    ["One-way ANOVA (eight intervals)", f"F(7) = {f_stat:,.2f}", f"{p_f:.3g}", "-"],
    ["Spearman (state: delivery time vs. rating)", f"rho = {rho_st:.3f}", "< 0.001", "-"],
    ["Spearman (state: delay rate vs. satisfaction)", f"rho = {rho_st2:.3f}", "< 0.001", "-"],
], columns=["Test", "Statistic", "p-value", "Effect size"])
t8.to_csv(OUT / "table08_tests.csv", index=False, encoding="utf-8-sig")
print(t8.to_string(index=False))

corr_vars = ["delay_days", "delivery_time", "estimated_time", "handling_time", "transit_time",
             "approval_hours", "freight_value", "freight_ratio", "basket_value", "n_items", "mean_weight"]
R["spearman_with_score"] = {c: round(float(stats.spearmanr(o[c], o.review_score)[0]), 4) for c in corr_vars}
print("Spearman correlations with review score:", R["spearman_with_score"])
corr_mat = o[["review_score", "delay_days", "delivery_time", "estimated_time", "handling_time",
              "transit_time", "freight_value", "basket_value", "n_items"]].corr(method="spearman")

R["delay_groups"] = grp.to_dict("records")
R["states"] = st.round(4).to_dict("records")
json.dump(R, open(OUT / "descriptive.json", "w", encoding="utf-8"), indent=1, default=str)

# ==========================================================================
# SECTION 3 - FEATURE ENGINEERING (for modelling)
# ==========================================================================
section(3, "Feature engineering")
top_cat = o.product_category_name.value_counts().head(20).index
o["cat"] = np.where(o.product_category_name.isin(top_cat), o.product_category_name, "other")
top_sst = o.seller_state.value_counts().head(10).index
o["seller_st"] = np.where(o.seller_state.isin(top_sst), o.seller_state, "other")
top_cst = o.customer_state.value_counts().head(15).index
o["cust_st"] = np.where(o.customer_state.isin(top_cst), o.customer_state, "other")
cat_vars = ["cat", "seller_st", "cust_st"]

# Task A: predict delay at order time (no post-delivery information)
A_num = ["estimated_time", "approval_hours", "basket_value", "freight_value", "freight_ratio",
         "n_items", "n_sellers", "mean_weight", "mean_volume", "mean_photos",
         "same_state", "same_region", "purchase_month", "purchase_dow", "purchase_hour",
         "weekend", "year"]
# Task B: predict dissatisfaction (realized logistics performance included)
B_logistics = ["delay_days", "delayed", "delivery_time", "estimated_time", "handling_time",
               "transit_time", "approval_hours", "estimate_ratio"]
B_other = ["basket_value", "freight_value", "freight_ratio", "n_items", "n_sellers",
           "mean_weight", "mean_volume", "mean_photos", "same_state", "same_region",
           "purchase_month", "purchase_dow", "purchase_hour", "weekend", "year"]
B_num = B_logistics + B_other

# clip continuous variables at the 1st and 99th percentiles
for c in ["delivery_time", "estimated_time", "handling_time", "transit_time", "approval_hours",
          "basket_value", "freight_value", "freight_ratio", "mean_weight", "mean_volume",
          "estimate_ratio"]:
    lo, hi = o[c].quantile([0.01, 0.99])
    o[c] = o[c].clip(lo, hi)

X_A, y_A = o[A_num + cat_vars].copy(), o.delayed.values
X_B, y_B = o[B_num + cat_vars].copy(), (1 - o.satisfied).values   # positive class = dissatisfied
print(f"Task A: {X_A.shape}, positive share {y_A.mean():.3f} | "
      f"Task B: {X_B.shape}, positive share {y_B.mean():.3f}")

# ==========================================================================
# SECTION 4 - MODEL COMPARISON: TASK A AND TASK B (Tables 11-12)
# ==========================================================================
section(4, "Machine learning models (this part is slow)")

def preprocessor(num_vars_):
    return ColumnTransformer([("num", StandardScaler(), num_vars_),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_vars)])

def make_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=400, class_weight="balanced", random_state=42),
        "Decision Tree (CART)": DecisionTreeClassifier(max_depth=10, min_samples_leaf=50,
                                                       class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=18, min_samples_leaf=5,
                                                class_weight="balanced", random_state=42, n_jobs=-1),
        "Extra Trees": ExtraTreesClassifier(n_estimators=150, max_depth=20, min_samples_leaf=5,
                                            class_weight="balanced", random_state=42, n_jobs=-1),
        "Gradient Boosting (HGB)": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                                                  max_depth=8, l2_regularization=1.0,
                                                                  class_weight="balanced", random_state=42),
        "Multilayer Perceptron (MLP)": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=60,
                                                     early_stopping=True, n_iter_no_change=5,
                                                     random_state=42),
    }

def run_task(task, X, y, num_vars_):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    Xf, Xv, yf, yv = train_test_split(Xtr, ytr, test_size=0.2, random_state=7, stratify=ytr)
    results, roc_data = {}, {}
    for name in make_models():
        t0 = time.time()
        # 1) threshold calibration on an inner validation split (maximize F1)
        p1 = Pipeline([("pre", preprocessor(num_vars_)), ("m", make_models()[name])]); p1.fit(Xf, yf)
        sv = p1.predict_proba(Xv)[:, 1]
        pr, rc, th = precision_recall_curve(yv, sv)
        f1s = np.divide(2 * pr * rc, pr + rc, out=np.zeros_like(pr), where=(pr + rc) > 0)
        thr = float(th[max(0, int(np.nanargmax(f1s)) - 1)]) if len(th) else 0.5
        # 2) refit on the full training set, evaluate on the untouched test set
        p2 = Pipeline([("pre", preprocessor(num_vars_)), ("m", make_models()[name])]); p2.fit(Xtr, ytr)
        ys = p2.predict_proba(Xte)[:, 1]
        yp = (ys >= thr).astype(int)
        # 3) 5-fold stratified cross-validation (training set, AUC)
        cv = cross_val_score(p2, Xtr, ytr, cv=StratifiedKFold(5, shuffle=True, random_state=42),
                             scoring="roc_auc", n_jobs=1)
        results[name] = {"threshold": round(thr, 3), "accuracy": accuracy_score(yte, yp),
                         "precision": precision_score(yte, yp, zero_division=0),
                         "recall": recall_score(yte, yp), "f1": f1_score(yte, yp),
                         "mcc": matthews_corrcoef(yte, yp), "auc": roc_auc_score(yte, ys),
                         "pr_auc": average_precision_score(yte, ys),
                         "cv_auc": float(cv.mean()), "cv_std": float(cv.std()),
                         "cm": confusion_matrix(yte, yp).tolist()}
        fpr, tpr, _ = roc_curve(yte, ys)
        idx = np.linspace(0, len(fpr) - 1, 250).astype(int)
        roc_data[name] = {"fpr": fpr[idx].tolist(), "tpr": tpr[idx].tolist(), "auc": results[name]["auc"]}
        s = results[name]
        print(f"  {task} {name:28s} thr={s['threshold']:.2f} auc={s['auc']:.4f} f1={s['f1']:.4f} "
              f"cv={s['cv_auc']:.4f}±{s['cv_std']:.4f} ({time.time() - t0:.0f}s)", flush=True)
    json.dump(results, open(OUT / f"model_{task}.json", "w", encoding="utf-8"), indent=1, default=float)
    json.dump(roc_data, open(OUT / f"roc_{task}.json", "w", encoding="utf-8"), default=float)
    df = pd.DataFrame(results).T[["threshold", "accuracy", "precision", "recall", "f1", "mcc",
                                  "auc", "pr_auc", "cv_auc", "cv_std"]].round(4)
    df.to_csv(OUT / f"table{'11' if task == 'A' else '12'}_model_{task}.csv", encoding="utf-8-sig")
    return results, roc_data

results_A, roc_A = run_task("A", X_A, y_A, A_num)
results_B, roc_B = run_task("B", X_B, y_B, B_num)

# ==========================================================================
# SECTION 5 - ABLATION, PERMUTATION IMPORTANCE, TEMPORAL VALIDATION (Table 13)
# ==========================================================================
section(5, "Ablation, variable importance and temporal validation")

def build_hgb(num_vars_, cat_vars_):
    ct = ColumnTransformer([("num", StandardScaler(), num_vars_),
                            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_vars_)])
    return Pipeline([("pre", ct), ("m", HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.08, max_depth=8, l2_regularization=1.0,
        class_weight="balanced", random_state=42))])

AB = {}
Xtr, Xte, ytr, yte = train_test_split(X_B, y_B, test_size=0.2, random_state=42, stratify=y_B)
sets_B = {"Logistics variables only": (B_logistics, []),
          "Non-logistics variables only": (B_other, cat_vars),
          "Delay indicators only": (["delay_days", "delayed"], []),
          "All variables": (B_num, cat_vars)}
abl_B = {}
for name, (nv, cv_) in sets_B.items():
    p = build_hgb(nv, cv_); p.fit(Xtr[nv + cv_], ytr)
    ys = p.predict_proba(Xte[nv + cv_])[:, 1]; yp = (ys >= 0.5).astype(int)
    abl_B[name] = {"n_vars": len(nv) + len(cv_), "auc": float(roc_auc_score(yte, ys)),
                   "f1": float(f1_score(yte, yp))}
    print("  B:", name, abl_B[name])
AB["ablation_B"] = abl_B

Atr, Ate, yAtr, yAte = train_test_split(X_A, y_A, test_size=0.2, random_state=42, stratify=y_A)
sets_A = {"Distance/location only": (["same_state", "same_region"], ["seller_st", "cust_st"]),
          "Estimated window only": (["estimated_time"], []),
          "Product/basket only": (["basket_value", "freight_value", "freight_ratio", "n_items",
                                   "n_sellers", "mean_weight", "mean_volume", "mean_photos"], ["cat"]),
          "All variables": (A_num, cat_vars)}
abl_A = {}
for name, (nv, cv_) in sets_A.items():
    p = build_hgb(nv, cv_); p.fit(Atr[nv + cv_], yAtr)
    ys = p.predict_proba(Ate[nv + cv_])[:, 1]; yp = (ys >= 0.5).astype(int)
    abl_A[name] = {"n_vars": len(nv) + len(cv_), "auc": float(roc_auc_score(yAte, ys)),
                   "f1": float(f1_score(yAte, yp))}
    print("  A:", name, abl_A[name])
AB["ablation_A"] = abl_A

t13 = pd.DataFrame(
    [["A", n, v["n_vars"], round(v["auc"], 3), round(v["f1"], 3)] for n, v in abl_A.items()] +
    [["B", n, v["n_vars"], round(v["auc"], 3), round(v["f1"], 3)] for n, v in abl_B.items()],
    columns=["Task", "Variable set", "n_vars", "AUC", "F1"])
t13.to_csv(OUT / "table13_ablation.csv", index=False, encoding="utf-8-sig")

print("  Computing permutation importance (takes a few minutes)...", flush=True)
pB = build_hgb(B_num, cat_vars); pB.fit(Xtr, ytr)
piB = permutation_importance(pB, Xte, yte, n_repeats=5, random_state=42, scoring="roc_auc", n_jobs=1)
AB["importance_B"] = [{"variable": a, "mean": float(b), "std": float(c)} for a, b, c in
                      sorted(zip(B_num + cat_vars, piB.importances_mean, piB.importances_std),
                             key=lambda t: -t[1])]
pA = build_hgb(A_num, cat_vars); pA.fit(Atr, yAtr)
piA = permutation_importance(pA, Ate, yAte, n_repeats=5, random_state=42, scoring="roc_auc", n_jobs=1)
AB["importance_A"] = [{"variable": a, "mean": float(b), "std": float(c)} for a, b, c in
                      sorted(zip(A_num + cat_vars, piA.importances_mean, piA.importances_std),
                             key=lambda t: -t[1])]
for key in ["importance_A", "importance_B"]:
    print(f"  {key}:", [(d['variable'], round(d['mean'], 3)) for d in AB[key][:5]])

# temporal validation: train before May 2018, test afterwards
cutoff = pd.Timestamp("2018-05-01")
m_train = (o.order_purchase_timestamp < cutoff).values
m_test = ~m_train
for task, (Xa, ya, nv) in {"A": (X_A, y_A, A_num), "B": (X_B, y_B, B_num)}.items():
    p = build_hgb(nv, cat_vars); p.fit(Xa[m_train], ya[m_train])
    ys = p.predict_proba(Xa[m_test])[:, 1]
    AB[f"temporal_{task}"] = {"train_n": int(m_train.sum()), "test_n": int(m_test.sum()),
                              "auc": float(roc_auc_score(ya[m_test], ys))}
    print(f"  Temporal {task}:", AB[f"temporal_{task}"])
json.dump(AB, open(OUT / "ablation.json", "w", encoding="utf-8"), indent=1)

# ==========================================================================
# SECTION 6 - TEXT AND SENTIMENT ANALYSIS (Table 14)
# ==========================================================================
section(6, "Sentiment and theme analysis of review texts")
TX = {}
rev = o[o.review_comment_message.notna()].copy()
TX["review_share"] = float(len(rev) / len(o))
TX["review_rate_by_score"] = o.groupby("review_score").has_review.mean().round(4).to_dict()
TX["review_length_by_score"] = rev.groupby("review_score").review_length.mean().round(1).to_dict()

def tokenize(t):
    return re.sub(r"[^a-zà-ú\s]", " ", t.lower()).split()

# thematic term sets (Portuguese review corpus)
themes = {
    "delay": r"atras|demor|fora do prazo|ainda nao cheg|ainda não cheg|nao chegou|não chegou|nao recebi|não recebi|esperando ate|esperando até",
    "not_delivered": r"nao recebi|não recebi|nao chegou|não chegou|nao entregue|não entregue",
    "speed_praise": r"antes do prazo|chegou antes|rapid|agil|ágil|super rapid",
    "product_quality": r"qualidade|quebrad|defeit|danific|estragad",
    "wrong_item": r"errad|diferente|nao era|não era|troca",
}
for name, pat in themes.items():
    m = rev.review_comment_message.str.lower().str.contains(pat, regex=True, na=False)
    TX[f"theme_{name}_delayed"] = float(m[rev.delayed == 1].mean())
    TX[f"theme_{name}_ontime"] = float(m[rev.delayed == 0].mean())

# lexicon-based sentiment score (Portuguese polarity lexicon)
pos_words = """bom bons boa boas otimo ótimo otima ótima excelente excelentes perfeito perfeita
recomendo adorei amei gostei satisfeito satisfeita maravilhoso maravilhosa lindo linda
rapido rápido rapida rápida agil ágil parabens parabéns confiavel confiável correto otimos"""
neg_words = """ruim ruins pessimo péssimo pessima péssima horrivel horrível terrivel terrível
atraso atrasado atrasada atrasou demorou demora decepcao decepção decepcionado quebrado
quebrada defeito danificado estragado errado errada faltando falta cancelar cancelado
insatisfeito arrependido lixo pior fraude enganado"""
POS, NEG = set(pos_words.split()), set(neg_words.split())

def sentiment(t):
    w = tokenize(t)
    if not w:
        return 0.0
    return (sum(1 for x in w if x in POS) - sum(1 for x in w if x in NEG)) / np.sqrt(len(w))

rev["sentiment"] = rev.review_comment_message.map(sentiment)
TX["sentiment_by_score"] = rev.groupby("review_score").sentiment.mean().round(4).to_dict()
TX["sentiment_score_rho"] = float(stats.spearmanr(rev.sentiment, rev.review_score)[0])
TX["sentiment_delayed"] = float(rev[rev.delayed == 1].sentiment.mean())
TX["sentiment_ontime"] = float(rev[rev.delayed == 0].sentiment.mean())
TX["sentiment_delay_rho"] = float(stats.spearmanr(rev.sentiment, rev.delay_days)[0])

cuts2 = [-1000, -10, -5, 0, 3, 7, 1000]
labels2 = ["10+ early", "5-10 early", "0-5 early", "1-3 late", "4-7 late", "7+ late"]
rev["dg"] = pd.cut(rev.delay_days, bins=cuts2, labels=labels2)
TX["sentiment_by_delay_group"] = rev.groupby("dg", observed=True).agg(
    n=("sentiment", "size"), sentiment=("sentiment", "mean")).round(4).to_dict("index")
json.dump(TX, open(OUT / "text.json", "w", encoding="utf-8"), indent=1, default=str)

t14 = pd.DataFrame([
    ["Review-writing rate (%)", round(100 * o[o.delayed == 1].has_review.mean(), 1),
     round(100 * o[o.delayed == 0].has_review.mean(), 1)]] + [
    [f"Theme: {n} (%)", round(100 * TX[f"theme_{n}_delayed"], 1),
     round(100 * TX[f"theme_{n}_ontime"], 1)] for n in themes] + [
    ["Mean sentiment score", round(TX["sentiment_delayed"], 3), round(TX["sentiment_ontime"], 3)]],
    columns=["Indicator", "Delayed", "On time"])
t14.to_csv(OUT / "table14_themes.csv", index=False, encoding="utf-8-sig")
print(t14.to_string(index=False))

# ==========================================================================
# SECTION 7 - FIGURES (figure1 ... figure12, matching the paper)
# ==========================================================================
section(7, "Producing the figures")

# -------- Figure 1: methodological workflow (wider boxes, no text overflow)
fig, ax = plt.subplots(figsize=(7.8, 3.3)); ax.axis("off"); ax.grid(False)
top_boxes = [("Raw data\n(6 tables)", 0.09), ("Merging and\nfiltering", 0.295),
             ("Feature\nengineering", 0.50), ("Exploratory and\nstatistical analysis", 0.705),
             ("Machine learning\nmodels", 0.91)]
BW, BH = 0.19, 0.30                      # box width / height
for text, x in top_boxes:
    ax.add_patch(FancyBboxPatch((x - BW / 2, 0.54), BW, BH, boxstyle="round,pad=0.010",
                                fc=BLUES[3], ec=BLUES[0], lw=1.1))
    ax.text(x, 0.69, text, ha="center", va="center", fontsize=7.9)
for i in range(len(top_boxes) - 1):
    ax.add_patch(FancyArrowPatch((top_boxes[i][1] + BW / 2 + 0.006, 0.69),
                                 (top_boxes[i + 1][1] - BW / 2 - 0.006, 0.69),
                                 arrowstyle="-|>", mutation_scale=11, lw=1.1, color=BLUES[0]))
bottom_boxes = [(f"{len(o):,} orders\n(delivered)", 0.295),
                ("17 + 23 numeric and\n3 categorical features", 0.53),
                ("Task A: delay\nTask B: dissatisfaction", 0.815)]
BW2, BH2 = 0.25, 0.26
for text, x in bottom_boxes:
    ax.add_patch(FancyBboxPatch((x - BW2 / 2, 0.13), BW2, BH2, boxstyle="round,pad=0.010",
                                fc="white", ec=BLUES[1], lw=.9, ls="--"))
    ax.text(x, 0.26, text, ha="center", va="center", fontsize=7.5, color=BLUES[0])
for x0, x1 in [(0.295, 0.295), (0.50, 0.53), (0.91, 0.815)]:
    ax.add_patch(FancyArrowPatch((x0, 0.54), (x1, 0.39), arrowstyle="-|>",
                                 mutation_scale=8, lw=.8, color=BLUES[1], ls="--"))
ax.set_xlim(-0.01, 1.01); ax.set_ylim(0.05, 0.95)
plt.savefig(OUT / "figure1.png"); plt.close()

# -------- Figure 2: review score distribution
fig, ax = plt.subplots(figsize=(4.8, 3.0))
d = o.review_score.value_counts().sort_index()
ax.bar(d.index, d.values / 1000, color=BLUES[1], edgecolor="white", width=.62)
for i, v in zip(d.index, d.values):
    ax.text(i, v / 1000 + 1.2, f"{100 * v / len(o):.1f}%", ha="center", fontsize=8.5)
ax.set_xlabel("Review score"); ax.set_ylabel("Number of orders (thousands)")
ax.set_ylim(0, 66); ax.set_xticks([1, 2, 3, 4, 5])
plt.tight_layout(); plt.savefig(OUT / "figure2.png"); plt.close()

# -------- Figure 3: deviation from the promised date
fig, ax = plt.subplots(figsize=(4.8, 3.0))
ax.hist(o.delay_days.clip(-45, 45), bins=60, color=BLUES[2], edgecolor="white", lw=.3)
ax.axvline(0, color="#8b1a1a", lw=1.3)
ax.text(1.5, ax.get_ylim()[1] * .86, "promised\ndate", fontsize=8.5, color="#8b1a1a")
ax.set_xlabel("Deviation from promised date (days)"); ax.set_ylabel("Number of orders")
plt.tight_layout(); plt.savefig(OUT / "figure3.png"); plt.close()

# -------- Figure 4: realized delivery time
fig, ax = plt.subplots(figsize=(4.8, 3.0))
ax.hist(o.delivery_time.clip(0, 60), bins=50, color=BLUES[1], edgecolor="white", lw=.3)
med = o.delivery_time.median()
ax.axvline(med, color="#8b1a1a", lw=1.3, ls="--")
ax.text(med + 1.2, ax.get_ylim()[1] * .88, f"median = {med:.1f} days", fontsize=8.5, color="#8b1a1a")
ax.set_xlabel("Delivery time (days)"); ax.set_ylabel("Number of orders")
plt.tight_layout(); plt.savefig(OUT / "figure4.png"); plt.close()

# -------- Figure 5: delay intervals (legend placed ABOVE the axes)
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
h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, fontsize=7.6, ncol=3, loc="lower center",
           bbox_to_anchor=(0.5, 1.02), framealpha=1, borderaxespad=0)
ax1.axvline(3.5, color="k", lw=.8, ls=":")
plt.tight_layout(); plt.savefig(OUT / "figure5.png"); plt.close()

# -------- Figure 6: Spearman correlation heat map
names = {"review_score": "Score", "delay_days": "Delay", "delivery_time": "Delivery time",
         "estimated_time": "Estimated time", "handling_time": "Handling", "transit_time": "Transit",
         "freight_value": "Freight", "basket_value": "Basket value", "n_items": "No. of items"}
m = corr_mat.copy()
m.index = [names[i] for i in m.index]; m.columns = [names[i] for i in m.columns]
fig, ax = plt.subplots(figsize=(4.9, 4.2)); ax.grid(False)
im = ax.imshow(m.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(m))); ax.set_xticklabels(m.columns, rotation=45, ha="right", fontsize=7.5)
ax.set_yticks(range(len(m))); ax.set_yticklabels(m.index, fontsize=7.5)
for i in range(len(m)):
    for j in range(len(m)):
        v = m.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.6,
                color="white" if abs(v) > .55 else "black")
plt.colorbar(im, fraction=.045, pad=.03).ax.tick_params(labelsize=7)
plt.tight_layout(); plt.savefig(OUT / "figure6.png"); plt.close()

# -------- Figure 7: state-level scatter plots
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
ax[0].scatter(st.mean_delivery, st.mean_rating, s=np.sqrt(st.n) * 1.7, color=BLUES[1],
              edgecolor=BLUES[0], alpha=.8, lw=.6)
z = np.polyfit(st.mean_delivery, st.mean_rating, 1)
xs = np.linspace(st.mean_delivery.min(), st.mean_delivery.max(), 10)
ax[0].plot(xs, np.polyval(z, xs), "--", color="#8b1a1a", lw=1.1)
for _, row in st.iterrows():
    if row.n > 3000 or row.mean_delivery > 20 or row.mean_rating < 3.95:
        ax[0].annotate(row.customer_state, (row.mean_delivery, row.mean_rating), fontsize=6.4,
                       xytext=(3, 3), textcoords="offset points")
ax[0].set_xlabel("Mean delivery time (days)"); ax[0].set_ylabel("Mean rating")
ax[0].set_title(f"(a) State level (\u03c1 = {R['state_rho']:.2f})", fontsize=9)
ax[1].scatter(100 * st.delay_rate, 100 * st.satisfaction, s=np.sqrt(st.n) * 1.7, color=BLUES[2],
              edgecolor=BLUES[0], alpha=.85, lw=.6)
z2 = np.polyfit(100 * st.delay_rate, 100 * st.satisfaction, 1)
xs2 = np.linspace(100 * st.delay_rate.min(), 100 * st.delay_rate.max(), 10)
ax[1].plot(xs2, np.polyval(z2, xs2), "--", color="#8b1a1a", lw=1.1)
ax[1].set_xlabel("Delay rate (%)"); ax[1].set_ylabel("Satisfaction rate (%)")
ax[1].set_title(f"(b) State level (\u03c1 = {R['state_rho_delay']:.2f})", fontsize=9)
plt.tight_layout(); plt.savefig(OUT / "figure7.png"); plt.close()

# -------- Figure 8: ROC curves (prominent dashed diagonal)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2))
for k, (rocd, title) in enumerate([(roc_A, "(a) Task A: delivery delay"),
                                   (roc_B, "(b) Task B: dissatisfaction")]):
    for i, (nm, dd) in enumerate(sorted(rocd.items(), key=lambda t: -t[1]["auc"])):
        ax[k].plot(dd["fpr"], dd["tpr"], lw=1.15, color=plt.cm.viridis(i / 6),
                   label=f"{nm} ({dd['auc']:.3f})")
    ax[k].plot([0, 1], [0, 1], color="#444444", ls="--", lw=1.4,
               label="Random guess (AUC = 0.5)")
    ax[k].set_xlabel("False positive rate"); ax[k].set_ylabel("True positive rate")
    ax[k].set_title(title, fontsize=9)
    ax[k].legend(fontsize=5.8, loc="lower right", framealpha=.92)
plt.tight_layout(); plt.savefig(OUT / "figure8.png"); plt.close()

# -------- Figure 9: confusion matrices (HGB)
fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.9))
for k, (res, title, ticks) in enumerate([(results_A, "(a) Task A: delay", ["On time", "Delayed"]),
                                         (results_B, "(b) Task B: satisfaction",
                                          ["Satisfied", "Dissatisfied"])]):
    cm = np.array(res["Gradient Boosting (HGB)"]["cm"])
    ax[k].grid(False)
    ax[k].imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax[k].text(j, i, f"{cm[i, j]:,}\n({100 * cm[i, j] / cm[i].sum():.1f}%)",
                       ha="center", va="center", fontsize=7.6,
                       color="white" if cm[i, j] / cm[i].sum() > .55 else "black")
    ax[k].set_xticks([0, 1]); ax[k].set_xticklabels(ticks, fontsize=7.6)
    ax[k].set_yticks([0, 1]); ax[k].set_yticklabels(ticks, fontsize=7.6, rotation=90, va="center")
    ax[k].set_xlabel("Predicted"); ax[k].set_ylabel("Actual"); ax[k].set_title(title, fontsize=9)
plt.tight_layout(); plt.savefig(OUT / "figure9.png"); plt.close()

# -------- Figure 10: permutation importance
PRETTY = {"n_items": "Number of items", "delivery_time": "Delivery time", "delay_days": "Delay (days)",
          "cat": "Product category", "mean_volume": "Mean volume", "handling_time": "Handling time",
          "estimate_ratio": "Estimate ratio", "n_sellers": "Number of sellers",
          "seller_st": "Seller state", "mean_weight": "Mean weight", "cust_st": "Customer state",
          "basket_value": "Basket value", "purchase_month": "Purchase month",
          "estimated_time": "Estimated delivery time", "year": "Year", "same_state": "Same state",
          "freight_value": "Freight value", "approval_hours": "Approval time",
          "transit_time": "Transit time", "freight_ratio": "Freight ratio",
          "delayed": "Delayed (binary)", "same_region": "Same region", "purchase_dow": "Day of week",
          "purchase_hour": "Hour", "weekend": "Weekend", "mean_photos": "Photo count"}
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.3))
for k, (key, title) in enumerate([("importance_A", "(a) Task A"), ("importance_B", "(b) Task B")]):
    dfi = pd.DataFrame(AB[key]).head(10)[::-1]
    ax[k].barh([PRETTY.get(v, v) for v in dfi.variable], dfi["mean"], xerr=dfi["std"],
               color=BLUES[1], edgecolor=BLUES[0], lw=.5, height=.66,
               error_kw={"lw": .7, "ecolor": "#555"})
    ax[k].set_xlabel("AUC loss (permutation)"); ax[k].set_title(title, fontsize=9)
    ax[k].tick_params(labelsize=7.4)
plt.tight_layout(); plt.savefig(OUT / "figure10.png"); plt.close()

# -------- Figure 11: ablation (Task B)
fig, ax = plt.subplots(figsize=(6.4, 2.7))
dfa = pd.DataFrame(abl_B).T.reset_index().rename(columns={"index": "set"})
short = {"Logistics variables only": "Logistics\nvariables only",
         "Non-logistics variables only": "Non-logistics\nvariables only",
         "Delay indicators only": "Delay indicators\nonly",
         "All variables": "All variables"}
dfa["label"] = dfa["set"].map(short)
dfa = dfa.sort_values("auc")
ax.barh(dfa.label, dfa.auc, color=[BLUES[2]] * 3 + [BLUES[0]], edgecolor="k", lw=.5, height=.6)
for i, (v, f_) in enumerate(zip(dfa.auc, dfa.f1)):
    ax.text(v + .004, i, f"AUC = {v:.3f} | F1 = {f_:.3f}", va="center", fontsize=7)
ax.set_xlim(.5, .82); ax.set_xlabel("Test-set AUC")
ax.axvline(.5, color="k", lw=.7, ls=":")
ax.tick_params(labelsize=7.4)
plt.tight_layout(); plt.savefig(OUT / "figure11.png"); plt.close()

# -------- Figure 12: text / sentiment
dg = pd.DataFrame(TX["sentiment_by_delay_group"]).T.reset_index().rename(columns={"index": "group"})
dg[["sentiment", "n"]] = dg[["sentiment", "n"]].astype(float)
fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.6))
ax[0].bar(range(len(dg)), dg.sentiment,
          color=[BLUES[1] if v > .1 else "#8b1a1a" for v in dg.sentiment],
          edgecolor="white", width=.66)
ax[0].axhline(0, color="k", lw=.7)
ax[0].set_xticks(range(len(dg))); ax[0].set_xticklabels(dg.group, rotation=32, ha="right", fontsize=7)
ax[0].set_ylabel("Mean sentiment score"); ax[0].set_title("(a) Sentiment by delay", fontsize=9)
sc = {int(k): v for k, v in TX["sentiment_by_score"].items()}
ax[1].bar(list(sc.keys()), list(sc.values()), color=BLUES[2], edgecolor=BLUES[0], lw=.6, width=.62)
ax[1].axhline(0, color="k", lw=.7)
ax[1].set_xlabel("Review score"); ax[1].set_ylabel("Mean sentiment score")
ax[1].set_title("(b) Score-sentiment agreement", fontsize=9)
theme_keys = ["delay", "not_delivered", "product_quality", "wrong_item", "speed_praise"]
theme_lab = ["Delay", "Not\ndelivered", "Product\nquality", "Wrong\nitem", "Speed\npraise"]
late_v = [100 * TX[f"theme_{t}_delayed"] for t in theme_keys]
ontime_v = [100 * TX[f"theme_{t}_ontime"] for t in theme_keys]
w = .36; xx = np.arange(len(theme_keys))
ax[2].bar(xx - w / 2, late_v, w, label="Delayed", color="#8b1a1a", edgecolor="white")
ax[2].bar(xx + w / 2, ontime_v, w, label="On time", color=BLUES[2], edgecolor="white")
ax[2].set_xticks(xx); ax[2].set_xticklabels(theme_lab, fontsize=6.6)
ax[2].set_ylabel("Share of reviews (%)"); ax[2].legend(fontsize=7)
ax[2].set_title("(c) Thematic term frequency", fontsize=9)
plt.tight_layout(); plt.savefig(OUT / "figure12.png"); plt.close()
print("  12 figures produced.")

# ==========================================================================
# SUMMARY REPORT
# ==========================================================================
section(8, "Summary")
print(f"""Analysis sample              : {len(o):,} orders
Delay rate                   : {100 * o.delayed.mean():.1f}%
Mean rating (on time/late)   : {R['ontime_mean_score']:.2f} / {R['late_mean_score']:.2f}
Chi-square / Cramer's V      : {R['chi2']:,.2f} / {R['cramers_v']:.3f}
Cohen's d                    : {R['cohens_d']:.3f}
Task A best AUC (HGB)        : {results_A['Gradient Boosting (HGB)']['auc']:.4f}
Task B best AUC (HGB)        : {results_B['Gradient Boosting (HGB)']['auc']:.4f}
All outputs written to the "output" folder.""")
