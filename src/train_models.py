#!/usr/bin/env python3
"""
PawFund AI — End-to-End Training, Rigorous Validation, Error Analysis,
Browser-Native JSON Export (<100 KB), Sample Pet Extraction, and Editorial Charts.
Datasets:
  1. PetFinder.my Adoption Prediction (14,993 profiles)
  2. PetFinder.my Pawpularity Score (9,912 photos x 12 composition flags)
"""
import os, json, math, zipfile, warnings, io
import numpy as np
import pandas as pd
from scipy import stats
from PIL import Image

from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    log_loss, mean_squared_error, mean_absolute_error, r2_score
)
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

BASE_DIR = os.environ.get("PAWFUND_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(BASE_DIR, "data")
SITE_DIR = os.path.join(BASE_DIR, "web")
ENTREGA_DIR = os.path.join(BASE_DIR, "figures")
PETS_IMG_DIR = os.path.join(SITE_DIR, "assets", "pets")
os.makedirs(PETS_IMG_DIR, exist_ok=True)
os.makedirs(ENTREGA_DIR, exist_ok=True)

# ---------------------------------------------------------
# 1. LOAD OFFICIAL DATASETS
# ---------------------------------------------------------
adopt_path = os.path.join(DATA_DIR, "petfinder-adoption-prediction/train/train.csv")
paw_path = os.path.join(DATA_DIR, "petfinder-pawpularity-score/train.csv")
breed_path = os.path.join(DATA_DIR, "petfinder-adoption-prediction/breed_labels.csv")
state_path = os.path.join(DATA_DIR, "petfinder-adoption-prediction/state_labels.csv")
color_path = os.path.join(DATA_DIR, "petfinder-adoption-prediction/color_labels.csv")

df_adopt = pd.read_csv(adopt_path)
df_paw = pd.read_csv(paw_path)
df_breeds = pd.read_csv(breed_path)
df_states = pd.read_csv(state_path)
df_colors = pd.read_csv(color_path)

breed_map = dict(zip(df_breeds["BreedID"], df_breeds["BreedName"]))
state_map = dict(zip(df_states["StateID"], df_states["StateName"]))
color_map = dict(zip(df_colors["ColorID"], df_colors["ColorName"]))

print(f"Loaded Adoption dataset: {len(df_adopt):,} rows, {df_adopt['RescuerID'].nunique():,} unique rescuers")
print(f"Loaded Pawpularity dataset: {len(df_paw):,} rows, mean={df_paw['Pawpularity'].mean():.2f}, std={df_paw['Pawpularity'].std():.2f}")

# ---------------------------------------------------------
# 2. FEATURE ENGINEERING — MODEL A (ADOPTION URGENCY >100 DAYS)
# ---------------------------------------------------------
def build_adopt_features(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["is_dog"] = (df["Type"] == 1).astype(float)
    age = df["Age"].fillna(0).clip(lower=0, upper=240).astype(float)
    X["age_months"] = age
    X["log_age"] = np.log1p(age)
    X["is_baby"] = (age <= 3).astype(float)
    X["is_adult"] = (age >= 12).astype(float)
    X["is_senior"] = (age >= 48).astype(float)

    X["is_mixed_breed"] = ((df["Breed1"] == 307) | (df["Breed2"] > 0)).astype(float)
    X["has_breed2"] = (df["Breed2"] > 0).astype(float)
    X["is_pure_pedigree"] = ((df["Breed1"] != 307) & (df["Breed1"] != 266) & (df["Breed2"] == 0)).astype(float)

    X["gender_female"] = (df["Gender"] == 2).astype(float)
    X["gender_mixed"] = (df["Gender"] == 3).astype(float)
    X["maturity_size"] = df["MaturitySize"].fillna(2).astype(float)
    X["fur_length"] = df["FurLength"].fillna(1).astype(float)
    X["is_dark_color"] = (df["Color1"].isin([1, 2])).astype(float)
    X["n_colors"] = ((df["Color1"] > 0).astype(int) + (df["Color2"] > 0).astype(int) + (df["Color3"] > 0).astype(int)).astype(float)

    # Medical readiness (1=Yes, 2=No, 3=Not Sure)
    X["vac_yes"] = (df["Vaccinated"] == 1).astype(float)
    X["deworm_yes"] = (df["Dewormed"] == 1).astype(float)
    X["sterilized_yes"] = (df["Sterilized"] == 1).astype(float)
    X["medical_unknown_cnt"] = ((df["Vaccinated"] == 3).astype(int) + (df["Dewormed"] == 3).astype(int) + (df["Sterilized"] == 3).astype(int)).astype(float)
    X["health_issue"] = (df["Health"] > 1).astype(float)

    # Listing & fundraising attributes
    qty = df["Quantity"].fillna(1).clip(lower=1, upper=20).astype(float)
    X["log_quantity"] = np.log1p(qty)
    X["is_litter"] = (qty > 1).astype(float)

    fee = df["Fee"].fillna(0).clip(lower=0, upper=3000).astype(float)
    X["log_fee"] = np.log1p(fee)
    X["has_fee"] = (fee > 0).astype(float)

    photos = df["PhotoAmt"].fillna(0).clip(lower=0, upper=30).astype(float)
    X["photo_amt"] = photos
    X["log_photos"] = np.log1p(photos)
    X["zero_photos"] = (photos == 0).astype(float)
    X["has_video"] = (df["VideoAmt"].fillna(0) > 0).astype(float)

    # Profile completeness & text signals (100% browser-reproducible)
    name_str = df["Name"].fillna("").astype(str).str.strip().str.lower()
    bad_names = name_str.isin(["", "no name", "no name yet", "unnamed", "none", "puppy", "kitten", "puppies", "kittens"])
    X["has_proper_name"] = (~bad_names).astype(float)

    desc = df["Description"].fillna("").astype(str)
    desc_len = desc.str.len().clip(upper=3000).astype(float)
    X["log_desc_len"] = np.log1p(desc_len)
    X["short_desc"] = (desc_len < 60).astype(float)
    desc_lower = desc.str.lower()
    X["desc_mentions_urgent"] = desc_lower.str.contains(r"urgent|rescue|stray|abandon|shelter|foster|help", regex=True).astype(float)

    # Geography
    X["state_selangor"] = (df["State"] == 41326).astype(float)
    X["state_kl"] = (df["State"] == 41401).astype(float)
    X["state_penang"] = (df["State"] == 41327).astype(float)
    X["state_johor"] = (df["State"] == 41336).astype(float)
    return X

X_adopt = build_adopt_features(df_adopt)
y_adopt = (df_adopt["AdoptionSpeed"] == 4).astype(int).values
groups_adopt = df_adopt["RescuerID"].values
feature_names_adopt = list(X_adopt.columns)
base_rate = float(y_adopt.mean())
print(f"Adoption target (Long Stay >100 days, Speed==4): {y_adopt.sum():,} / {len(y_adopt):,} ({base_rate*100:.2f}%)")

def compute_ece(y_true, y_prob, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i+1] if i < n_bins - 1 else y_prob <= bins[i+1])
        if mask.sum() > 0:
            ece += (mask.sum() / len(y_true)) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)

def eval_binary(y_true, y_prob, name):
    auc = roc_auc_score(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    brier = brier_score_loss(y_true, y_prob)
    ll = log_loss(y_true, np.clip(y_prob, 1e-6, 1 - 1e-6))
    ece = compute_ece(y_true, y_prob)
    k = int(len(y_true) * 0.20)
    top_idx = np.argsort(-y_prob)[:k]
    top20_prec = float(y_true[top_idx].mean())
    top20_recall = float(y_true[top_idx].sum() / y_true.sum())
    lift20 = top20_prec / y_true.mean()
    return {
        "model": name,
        "roc_auc": round(float(auc), 4),
        "pr_auc": round(float(ap), 4),
        "brier": round(float(brier), 4),
        "log_loss": round(float(ll), 4),
        "ece": round(float(ece), 4),
        "top20_precision": round(top20_prec, 4),
        "top20_recall": round(top20_recall, 4),
        "top20_lift": round(float(lift20), 2),
    }

# 5-Fold StratifiedGroupKFold by RescuerID (zero rescuer leakage!)
sgkf = StratifiedGroupKFold(n_splits=5)
oof_dummy = np.full(len(y_adopt), base_rate)
oof_heur = np.zeros(len(y_adopt))
oof_lr = np.zeros(len(y_adopt))
oof_lgb_full = np.zeros(len(y_adopt))
oof_lgb_compact = np.zeros(len(y_adopt))

heur_cols = ["log_age", "log_photos", "zero_photos"]

for fold, (tr, va) in enumerate(sgkf.split(X_adopt, y_adopt, groups_adopt)):
    X_tr, X_va = X_adopt.iloc[tr], X_adopt.iloc[va]
    y_tr, y_va = y_adopt[tr], y_adopt[va]

    sc_h = StandardScaler()
    lr_h = LogisticRegression(C=1.0, max_iter=500, random_state=SEED)
    lr_h.fit(sc_h.fit_transform(X_tr[heur_cols]), y_tr)
    oof_heur[va] = lr_h.predict_proba(sc_h.transform(X_va[heur_cols]))[:, 1]

    sc = StandardScaler()
    lr = LogisticRegression(C=0.3, max_iter=1000, random_state=SEED)
    lr.fit(sc.fit_transform(X_tr), y_tr)
    oof_lr[va] = lr.predict_proba(sc.transform(X_va))[:, 1]

    lgb_full = lgb.LGBMClassifier(
        n_estimators=220, learning_rate=0.03, max_depth=4, num_leaves=15,
        min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=1.0, reg_lambda=2.0, random_state=SEED + fold, verbose=-1
    )
    lgb_full.fit(X_tr, y_tr)
    oof_lgb_full[va] = lgb_full.predict_proba(X_va)[:, 1]

    lgb_cmp = lgb.LGBMClassifier(
        n_estimators=45, learning_rate=0.06, max_depth=3, num_leaves=7,
        min_child_samples=50, subsample=0.85, colsample_bytree=0.85,
        reg_alpha=1.0, reg_lambda=2.0, random_state=SEED + fold, verbose=-1
    )
    lgb_cmp.fit(X_tr, y_tr)
    oof_lgb_compact[va] = lgb_cmp.predict_proba(X_va)[:, 1]

oof_ens_full = 0.35 * oof_lr + 0.65 * oof_lgb_full
oof_ens_browser = 0.40 * oof_lr + 0.60 * oof_lgb_compact

# Leakage check with ungrouped StratifiedKFold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
oof_ungrouped = np.zeros(len(y_adopt))
for fold, (tr, va) in enumerate(skf.split(X_adopt, y_adopt)):
    m = lgb.LGBMClassifier(
        n_estimators=220, learning_rate=0.03, max_depth=4, num_leaves=15,
        min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=1.0, reg_lambda=2.0, random_state=SEED + fold, verbose=-1
    )
    m.fit(X_adopt.iloc[tr], y_adopt[tr])
    oof_ungrouped[va] = m.predict_proba(X_adopt.iloc[va])[:, 1]
ungrouped_auc = round(float(roc_auc_score(y_adopt, oof_ungrouped)), 4)

adopt_results = [
    eval_binary(y_adopt, oof_dummy, "Dummy (Base Rate)"),
    eval_binary(y_adopt, oof_heur, "Heuristic (Age + Photos)"),
    eval_binary(y_adopt, oof_lr, "L2 Logistic Regression"),
    eval_binary(y_adopt, oof_lgb_compact, "Compact LightGBM (45 trees)"),
    eval_binary(y_adopt, oof_lgb_full, "Full LightGBM (220 trees)"),
    eval_binary(y_adopt, oof_ens_browser, "PawFund Browser Ensemble (40% LR + 60% Compact LGB)"),
    eval_binary(y_adopt, oof_ens_full, "Full Server Ensemble (35% LR + 65% Full LGB)"),
]
print("\n=== MODEL A: ADOPTION URGENCY (5-Fold StratifiedGroupKFold by RescuerID) ===")
for r in adopt_results:
    print(r)
print(f"Leakage check — Ungrouped StratifiedKFold LightGBM ROC-AUC: {ungrouped_auc} vs Grouped: {adopt_results[4]['roc_auc']} (delta +{ungrouped_auc - adopt_results[4]['roc_auc']:.4f})")

# Subgroup audit
subgroups = {
    "Dogs (Type=1)": df_adopt["Type"] == 1,
    "Cats (Type=2)": df_adopt["Type"] == 2,
    "Baby (<=3m)": df_adopt["Age"] <= 3,
    "Young (4-11m)": (df_adopt["Age"] >= 4) & (df_adopt["Age"] <= 11),
    "Adult (12-47m)": (df_adopt["Age"] >= 12) & (df_adopt["Age"] <= 47),
    "Senior (48m+)": df_adopt["Age"] >= 48,
    "0 Photos": df_adopt["PhotoAmt"] == 0,
    "1-4 Photos": (df_adopt["PhotoAmt"] >= 1) & (df_adopt["PhotoAmt"] <= 4),
    "5+ Photos": df_adopt["PhotoAmt"] >= 5,
    "Klang Valley (Selangor/KL)": df_adopt["State"].isin([41326, 41401]),
    "Other Malaysian States": ~df_adopt["State"].isin([41326, 41401]),
}
subgroup_stats = []
for label, mask in subgroups.items():
    m = mask.values
    subgroup_stats.append({
        "subgroup": label,
        "n": int(m.sum()),
        "actual_rate": round(float(y_adopt[m].mean()), 4),
        "pred_mean": round(float(oof_ens_browser[m].mean()), 4),
        "roc_auc": round(float(roc_auc_score(y_adopt[m], oof_ens_browser[m])), 4),
        "brier": round(float(brier_score_loss(y_adopt[m], oof_ens_browser[m])), 4),
    })
print("\n=== SUBGROUP AUDIT (PawFund Browser Ensemble) ===")
for s in subgroup_stats:
    print(s)

# Error analysis: False Negatives & False Positives at threshold 0.40
fn_mask = (y_adopt == 1) & (oof_ens_browser < 0.20)
fp_mask = (y_adopt == 0) & (oof_ens_browser > 0.55)
print(f"\nError Analysis: High-confidence FN (actual >100d, pred <0.20): {fn_mask.sum()} ({fn_mask.mean()*100:.2f}%), median age={df_adopt.loc[fn_mask, 'Age'].median():.1f}m, median photos={df_adopt.loc[fn_mask, 'PhotoAmt'].median():.1f}")
print(f"Error Analysis: High-confidence FP (actual <=100d, pred >0.55): {fp_mask.sum()} ({fp_mask.mean()*100:.2f}%), median age={df_adopt.loc[fp_mask, 'Age'].median():.1f}m, median photos={df_adopt.loc[fp_mask, 'PhotoAmt'].median():.1f}")

photo_buckets = []
for label, mask in [
    ("0 photos", df_adopt["PhotoAmt"] == 0),
    ("1 photo", df_adopt["PhotoAmt"] == 1),
    ("2-3 photos", (df_adopt["PhotoAmt"] >= 2) & (df_adopt["PhotoAmt"] <= 3)),
    ("4-5 photos", (df_adopt["PhotoAmt"] >= 4) & (df_adopt["PhotoAmt"] <= 5)),
    ("6+ photos", df_adopt["PhotoAmt"] >= 6),
]:
    photo_buckets.append({
        "bucket": label,
        "n": int(mask.sum()),
        "long_stay_rate": round(float(y_adopt[mask].mean()), 4)
    })
print("\nPhoto count vs >100d rate:", photo_buckets)

# Fit final Browser Ensemble on full 14,993 rows for JSON export
sc_final = StandardScaler()
X_adopt_scaled = sc_final.fit_transform(X_adopt)
lr_final = LogisticRegression(C=0.3, max_iter=1000, random_state=SEED)
lr_final.fit(X_adopt_scaled, y_adopt)

lgb_final = lgb.LGBMClassifier(
    n_estimators=45, learning_rate=0.06, max_depth=3, num_leaves=7,
    min_child_samples=50, subsample=0.85, colsample_bytree=0.85,
    reg_alpha=1.0, reg_lambda=2.0, random_state=SEED, verbose=-1
)
lgb_final.fit(X_adopt, y_adopt)

def simplify_lgb_tree(node):
    if "leaf_value" in node:
        return {"v": round(float(node["leaf_value"]), 5)}
    return {
        "f": int(node["split_feature"]),
        "t": round(float(node["threshold"]), 5),
        "l": simplify_lgb_tree(node["left_child"]),
        "r": simplify_lgb_tree(node["right_child"]),
    }

lgb_dump = lgb_final.booster_.dump_model()
compact_trees = [simplify_lgb_tree(t["tree_structure"]) for t in lgb_dump["tree_info"]]

def eval_tree(node, row):
    while "v" not in node:
        node = node["l"] if row[node["f"]] <= node["t"] else node["r"]
    return node["v"]

sample_row = X_adopt.iloc[0].values
raw_lgb_sum = sum(eval_tree(t, sample_row) for t in compact_trees)
prob_lgb_manual = 1.0 / (1.0 + math.exp(-raw_lgb_sum))
prob_lgb_sklearn = float(lgb_final.predict_proba(X_adopt.iloc[[0]])[0, 1])
assert abs(prob_lgb_manual - prob_lgb_sklearn) < 1e-3, f"Tree mismatch: {prob_lgb_manual} vs {prob_lgb_sklearn}"
print(f"Verified exact LightGBM JSON tree inference: manual={prob_lgb_manual:.6f} vs sklearn={prob_lgb_sklearn:.6f}")

# ---------------------------------------------------------
# 3. MODEL B — PHOTO PAWPULARITY & LISTING LIFT SCORER (N=9,912)
# ---------------------------------------------------------
PAW_FLAGS = [
    "Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory",
    "Group", "Collage", "Human", "Occlusion", "Info", "Blur"
]

def build_paw_features(df: pd.DataFrame) -> pd.DataFrame:
    X = df[PAW_FLAGS].astype(float).copy()
    X["eyes_x_face"] = X["Eyes"] * X["Face"]
    X["blur_x_eyes"] = X["Blur"] * X["Eyes"]
    X["human_x_occlusion"] = X["Human"] * X["Occlusion"]
    X["group_x_near"] = X["Group"] * X["Near"]
    X["collage_x_info"] = X["Collage"] * X["Info"]
    X["focus_x_near"] = X["Subject Focus"] * X["Near"]
    return X

X_paw_raw = df_paw[PAW_FLAGS].astype(float)
X_paw_int = build_paw_features(df_paw)
y_paw = df_paw["Pawpularity"].values.astype(float)

paw_bins = pd.qcut(y_paw, q=10, labels=False, duplicates="drop")
skf_paw = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

oof_paw_mean = np.full(len(y_paw), y_paw.mean())
oof_paw_ridge = np.zeros(len(y_paw))
oof_paw_ridge_int = np.zeros(len(y_paw))
oof_paw_lgb = np.zeros(len(y_paw))

for fold, (tr, va) in enumerate(skf_paw.split(X_paw_int, paw_bins)):
    r1 = Ridge(alpha=10.0, random_state=SEED)
    r1.fit(X_paw_raw.iloc[tr], y_paw[tr])
    oof_paw_ridge[va] = r1.predict(X_paw_raw.iloc[va])

    r2 = Ridge(alpha=25.0, random_state=SEED)
    r2.fit(X_paw_int.iloc[tr], y_paw[tr])
    oof_paw_ridge_int[va] = r2.predict(X_paw_int.iloc[va])

    m_lgb = lgb.LGBMRegressor(
        n_estimators=40, learning_rate=0.05, max_depth=3, num_leaves=7,
        min_child_samples=60, reg_alpha=2.0, reg_lambda=5.0,
        random_state=SEED + fold, verbose=-1
    )
    m_lgb.fit(X_paw_int.iloc[tr], y_paw[tr])
    oof_paw_lgb[va] = m_lgb.predict(X_paw_int.iloc[va])

oof_paw_blend = 0.60 * oof_paw_ridge_int + 0.40 * oof_paw_lgb

def eval_reg(y_true, y_pred, name):
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    corr = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-9 else 0.0
    return {
        "model": name,
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(float(r2), 5),
        "pearson_r": round(corr, 4),
    }

paw_results = [
    eval_reg(y_paw, oof_paw_mean, "Mean Baseline"),
    eval_reg(y_paw, oof_paw_ridge, "Ridge (12 Official Flags)"),
    eval_reg(y_paw, oof_paw_ridge_int, "Ridge + Interactions"),
    eval_reg(y_paw, oof_paw_lgb, "Compact LightGBM Regressor"),
    eval_reg(y_paw, oof_paw_blend, "PawFund Blended Scorer (60% Ridge + 40% LGB)"),
]
print("\n=== MODEL B: PAWPULARITY COMPOSITION SCORER (5-Fold Stratified CV, N=9,912) ===")
for r in paw_results:
    print(r)

# Exact marginal effects (Ridge + 500 bootstrap 95% CIs + Welch t-test p-values)
ridge_paw_final = Ridge(alpha=10.0, random_state=SEED).fit(X_paw_raw, y_paw)
n_boot = 500
boot_coefs = np.zeros((n_boot, len(PAW_FLAGS)))
rng = np.random.default_rng(SEED)
X_paw_np = X_paw_raw.values
for b in range(n_boot):
    idx = rng.integers(0, len(y_paw), size=len(y_paw))
    rb = Ridge(alpha=10.0).fit(X_paw_np[idx], y_paw[idx])
    boot_coefs[b] = rb.coef_

paw_effects = []
for i, col in enumerate(PAW_FLAGS):
    prevalence = float(df_paw[col].mean())
    coef = float(ridge_paw_final.coef_[i])
    ci_lo = float(np.percentile(boot_coefs[:, i], 2.5))
    ci_hi = float(np.percentile(boot_coefs[:, i], 97.5))
    g1 = y_paw[df_paw[col] == 1]
    g0 = y_paw[df_paw[col] == 0]
    t_stat, p_val = stats.ttest_ind(g1, g0, equal_var=False)
    paw_effects.append({
        "flag": col,
        "prevalence": round(prevalence, 4),
        "raw_diff": round(float(g1.mean() - g0.mean()), 3),
        "partial_lift": round(coef, 3),
        "ci_low": round(ci_lo, 3),
        "ci_high": round(ci_hi, 3),
        "p_value": round(float(p_val), 5),
        "significant": bool(p_val < 0.05)
    })

paw_effects_sorted = sorted(paw_effects, key=lambda d: d["partial_lift"], reverse=True)
print("\n=== PAWPULARITY MARGINAL EFFECTS (95% Bootstrap CI) ===")
for e in paw_effects_sorted:
    print(e)

ridge_paw_int_final = Ridge(alpha=25.0, random_state=SEED).fit(X_paw_int, y_paw)

# ---------------------------------------------------------
# 4. EXTRACT 6 REAL HIGH-URGENCY SHELTER PETS + PHOTOS FROM ZIP
# ---------------------------------------------------------
zip_path = os.environ.get("PAWFUND_ZIP", os.path.join(DATA_DIR, "petfinder-ai-fur-good.zip"))
df_work = df_adopt.copy()
df_work["pred_urgency"] = oof_ens_browser

candidates = df_work[
    (df_work["PhotoAmt"] >= 1) &
    (df_work["Name"].notna()) &
    (df_work["Name"].astype(str).str.len().between(3, 18)) &
    (~df_work["Name"].astype(str).str.lower().str.contains("no name|unnamed|puppy|kitten")) &
    (df_work["Description"].fillna("").str.len() > 80)
].copy()

selected_rows = []
filters = [
    (candidates["Type"] == 1) & (candidates["pred_urgency"] > 0.50) & (candidates["Age"] >= 24),
    (candidates["Type"] == 1) & (candidates["pred_urgency"] > 0.45) & (candidates["Age"] < 24) & (candidates["Age"] >= 6),
    (candidates["Type"] == 2) & (candidates["pred_urgency"] > 0.42) & (candidates["Age"] >= 12),
    (candidates["Type"] == 2) & (candidates["pred_urgency"] > 0.35) & (candidates["Age"] < 12),
    (candidates["Type"] == 1) & (candidates["Sterilized"] == 2) & (candidates["pred_urgency"] > 0.40),
    (candidates["Type"] == 2) & (candidates["PhotoAmt"] <= 2) & (candidates["pred_urgency"] > 0.30),
]

used_ids = set()
if os.path.exists(zip_path):
    with zipfile.ZipFile(zip_path, "r") as z:
        zip_set = set(z.namelist())
        for flt in filters:
            sub = candidates[flt].sort_values("pred_urgency", ascending=False)
            for _, row in sub.iterrows():
                pid = row["PetID"]
                if pid in used_ids:
                    continue
                img_entry = f"petfinder-adoption-prediction/train_images/{pid}-1.jpg"
                if img_entry in zip_set:
                    raw_bytes = z.read(img_entry)
                    im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                    im.thumbnail((560, 560), Image.Resampling.LANCZOS)
                    out_name = f"pet_{pid}.jpg"
                    im.save(os.path.join(PETS_IMG_DIR, out_name), "JPEG", quality=84, optimize=True)
                    used_ids.add(pid)
                    selected_rows.append({
                        "pet_id": pid,
                        "name": str(row["Name"]).strip(),
                        "type": "Dog" if row["Type"] == 1 else "Cat",
                        "type_code": int(row["Type"]),
                        "age_months": int(row["Age"]),
                        "breed": breed_map.get(int(row["Breed1"]), "Mixed Breed"),
                        "breed1": int(row["Breed1"]),
                        "breed2": int(row["Breed2"]),
                        "gender": {1: "Male", 2: "Female", 3: "Mixed"}[int(row["Gender"])],
                        "gender_code": int(row["Gender"]),
                        "maturity_size": int(row["MaturitySize"]),
                        "fur_length": int(row["FurLength"]),
                        "color": color_map.get(int(row["Color1"]), "Mixed"),
                        "color1": int(row["Color1"]),
                        "color2": int(row["Color2"]),
                        "color3": int(row["Color3"]),
                        "vaccinated": int(row["Vaccinated"]),
                        "dewormed": int(row["Dewormed"]),
                        "sterilized": int(row["Sterilized"]),
                        "health": int(row["Health"]),
                        "quantity": int(row["Quantity"]),
                        "fee": int(row["Fee"]),
                        "photo_amt": int(row["PhotoAmt"]),
                        "video_amt": int(row["VideoAmt"]),
                        "state_id": int(row["State"]),
                        "state": state_map.get(int(row["State"]), "Selangor"),
                        "actual_speed": int(row["AdoptionSpeed"]),
                        "oof_urgency": round(float(row["pred_urgency"]), 4),
                        "description": str(row["Description"]).strip()[:240].rsplit(" ", 1)[0] + "...",
                        "image": f"assets/pets/{out_name}",
                    })
                    break

else:
    # Competition image archive not bundled: keep the six showcase profiles already shipped in web/model_weights.json.
    with open(os.path.join(SITE_DIR, "model_weights.json")) as _f:
        selected_rows = json.load(_f).get("showcase_pets", [])
    print(f"Image archive not found at {zip_path}; reusing {len(selected_rows)} bundled showcase profiles.")
print(f"Extracted {len(selected_rows)} real shelter pet showcase profiles + photos.")

# ---------------------------------------------------------
# 5. EXPORT COMPACT BROWSER-NATIVE MODEL ARTIFACT (< 100 KB)
# ---------------------------------------------------------
model_artifact = {
    "meta": {
        "name": "PawFund AI Dual-Model Browser Engine",
        "version": "1.0.0",
        "adopt_rows": int(len(df_adopt)),
        "adopt_rescuers": int(df_adopt["RescuerID"].nunique()),
        "paw_rows": int(len(df_paw)),
        "adopt_base_rate": round(base_rate, 4),
        "paw_mean": round(float(y_paw.mean()), 2),
        "paw_std": round(float(y_paw.std()), 2),
        "cv_metrics": {
            "adopt_browser_ensemble": adopt_results[5],
            "adopt_full_ensemble": adopt_results[6],
            "adopt_logistic": adopt_results[2],
            "adopt_heuristic": adopt_results[1],
            "adopt_ungrouped_leakage_auc": ungrouped_auc,
            "paw_blended": paw_results[4],
            "paw_ridge_int": paw_results[2],
            "paw_mean_baseline": paw_results[0],
        },
        "photo_buckets": photo_buckets,
    },
    "adopt_model": {
        "features": feature_names_adopt,
        "ensemble_weights": {"lr": 0.40, "lgb": 0.60},
        "lr": {
            "mean": [round(float(x), 5) for x in sc_final.mean_],
            "scale": [round(float(x), 5) for x in sc_final.scale_],
            "coef": [round(float(x), 5) for x in lr_final.coef_[0]],
            "intercept": round(float(lr_final.intercept_[0]), 5),
        },
        "lgb_trees": compact_trees,
    },
    "paw_model": {
        "flags": PAW_FLAGS,
        "interaction_features": list(X_paw_int.columns),
        "intercept": round(float(ridge_paw_int_final.intercept_), 4),
        "coef": [round(float(x), 4) for x in ridge_paw_int_final.coef_],
        "marginal_effects": paw_effects_sorted,
    },
    "showcase_pets": selected_rows,
}

weights_path = os.path.join(SITE_DIR, "model_weights.json")
with open(weights_path, "w") as f:
    json.dump(model_artifact, f, separators=(",", ":"))

weights_kb = os.path.getsize(weights_path) / 1024.0
print(f"Exported {weights_path}: {weights_kb:.1f} KB (requirement: < 100 KB)")

summary_path = os.path.join(BASE_DIR, "src", "metrics_summary.json")
with open(summary_path, "w") as f:
    json.dump({
        "adopt_results": adopt_results,
        "ungrouped_auc": ungrouped_auc,
        "subgroup_stats": subgroup_stats,
        "photo_buckets": photo_buckets,
        "paw_results": paw_results,
        "paw_effects": paw_effects_sorted,
        "weights_kb": round(weights_kb, 2),
        "showcase_pets": selected_rows,
    }, f, indent=2)

# ---------------------------------------------------------
# 6. GENERATE PUBLICATION-GRADE EDITORIAL CHARTS (300 DPI)
# ---------------------------------------------------------
BG = "#F6F5F0"
CARD = "#FFFFFF"
INK = "#181816"
MUTED = "#5E5D57"
TERRA = "#C85A32"
SAGE = "#2E6F5E"
AMBER = "#C98A2E"
BORDER = "#DFDDD5"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": BORDER,
    "axes.linewidth": 0.9,
    "figure.facecolor": BG,
    "axes.facecolor": CARD,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
})

# --- FIGURE 1 ---
fig = plt.figure(figsize=(14.5, 5.2), dpi=220)
gs = gridspec.GridSpec(1, 3, width_ratios=[1.25, 1.0, 1.0], wspace=0.28)

ax1 = fig.add_subplot(gs[0])
plot_models = [
    ("Dummy\nBaseline", adopt_results[0]["roc_auc"], "#B8B5AA"),
    ("Heuristic\n(Age+Photos)", adopt_results[1]["roc_auc"], "#8C897E"),
    ("L2 Logistic\nRegression", adopt_results[2]["roc_auc"], "#5C6B73"),
    ("Compact LGB\n(45 trees)", adopt_results[3]["roc_auc"], AMBER),
    ("PawFund Browser\nEnsemble ($0)", adopt_results[5]["roc_auc"], TERRA),
    ("Full Server\nEnsemble", adopt_results[6]["roc_auc"], SAGE),
]
labels_m = [x[0] for x in plot_models]
vals_m = [x[1] for x in plot_models]
cols_m = [x[2] for x in plot_models]
y_pos = np.arange(len(labels_m))
bars = ax1.barh(y_pos, vals_m, color=cols_m, height=0.62, edgecolor="none")
ax1.set_yticks(y_pos)
ax1.set_yticklabels(labels_m, fontsize=8.5, color=INK)
ax1.set_xlim(0.45, 0.78)
ax1.set_xlabel("5-Fold Rescuer-Grouped ROC-AUC", fontsize=9.5, fontweight="bold")
ax1.set_title("A. Ablation (Zero Rescuer Leakage)", fontsize=10.5, fontweight="bold", loc="left", pad=10)
ax1.grid(axis="x", linestyle="--", alpha=0.4, color=BORDER)
ax1.set_axisbelow(True)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
for bar, v in zip(bars, vals_m):
    ax1.text(v + 0.005, bar.get_y() + bar.get_height()/2, f"{v:.4f}", va="center", fontsize=8.5, fontweight="bold", color=INK)

ax2 = fig.add_subplot(gs[1])
bins = np.linspace(0, 1, 11)
bin_pred, bin_true = [], []
for i in range(10):
    mask = (oof_ens_browser >= bins[i]) & (oof_ens_browser < bins[i+1] if i < 9 else oof_ens_browser <= bins[i+1])
    if mask.sum() >= 15:
        bin_pred.append(oof_ens_browser[mask].mean())
        bin_true.append(y_adopt[mask].mean())
ax2.plot([0, 0.8], [0, 0.8], linestyle="--", color="#9A988E", linewidth=1.2, label="Perfect Calibration")
ax2.plot(bin_pred, bin_true, marker="o", color=TERRA, linewidth=2.2, markersize=6, label=f"PawFund Browser\n(ECE={adopt_results[5]['ece']:.4f})")
ax2.set_xlim(0, 0.8)
ax2.set_ylim(0, 0.8)
ax2.set_xlabel("Predicted P(Long Stay >100d)", fontsize=9.5, fontweight="bold")
ax2.set_ylabel("Observed Long-Stay Rate", fontsize=9.5, fontweight="bold")
ax2.set_title("B. Probability Calibration", fontsize=10.5, fontweight="bold", loc="left", pad=10)
ax2.grid(True, linestyle="--", alpha=0.4, color=BORDER)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.legend(frameon=True, facecolor=BG, edgecolor=BORDER, fontsize=8.5, loc="upper left")

ax3 = fig.add_subplot(gs[2])
order = np.argsort(-oof_ens_browser)
cum_pos = np.cumsum(y_adopt[order]) / y_adopt.sum() * 100.0
pct_pop = np.arange(1, len(y_adopt) + 1) / len(y_adopt) * 100.0
ax3.plot([0, 100], [0, 100], linestyle="--", color="#9A988E", linewidth=1.2, label="Random Allocation")
ax3.plot(pct_pop, cum_pos, color=SAGE, linewidth=2.4, label="PawFund AI Triage")
rec20 = adopt_results[5]["top20_recall"] * 100.0
lift20 = adopt_results[5]["top20_lift"]
ax3.scatter([20], [rec20], color=TERRA, s=60, zorder=5)
ax3.annotate(f"Top 20% funded\ncaptures {rec20:.1f}%\nof >100d pets\n({lift20:.2f}x lift)",
             xy=(20, rec20), xytext=(38, rec20 - 18),
             arrowprops=dict(arrowstyle="->", color=TERRA, lw=1.3),
             fontsize=8.5, fontweight="bold", color=INK,
             bbox=dict(boxstyle="round,pad=0.35", facecolor=BG, edgecolor=TERRA, lw=1))
ax3.set_xlim(0, 100)
ax3.set_ylim(0, 102)
ax3.set_xlabel("% of Shelter Pets Funded (Ranked)", fontsize=9.5, fontweight="bold")
ax3.set_ylabel("% of >100-Day Pets Captured", fontsize=9.5, fontweight="bold")
ax3.set_title("C. Rescue Triage Gains Curve", fontsize=10.5, fontweight="bold", loc="left", pad=10)
ax3.grid(True, linestyle="--", alpha=0.4, color=BORDER)
ax3.spines["top"].set_visible(False)
ax3.spines["right"].set_visible(False)
ax3.legend(frameon=True, facecolor=BG, edgecolor=BORDER, fontsize=8.5, loc="lower right")

fig.suptitle("Model A: Adoption Urgency Predictor — 14,993 PetFinder.my Profiles (5-Fold Rescuer-Grouped CV)",
             fontsize=12.5, fontweight="bold", y=1.01, color=INK)
plt.tight_layout()
fig.savefig(os.path.join(ENTREGA_DIR, "fig1_urgency_validation.png"), dpi=220, bbox_inches="tight", facecolor=BG)
plt.close(fig)

# --- FIGURE 2 ---
fig = plt.figure(figsize=(14.0, 5.2), dpi=220)
gs = gridspec.GridSpec(1, 2, width_ratios=[1.25, 1.0], wspace=0.26)

ax1 = fig.add_subplot(gs[0])
eff_rev = list(reversed(paw_effects_sorted))
flags_l = [e["flag"] for e in eff_rev]
lifts_l = [e["partial_lift"] for e in eff_rev]
err_lo = [e["partial_lift"] - e["ci_low"] for e in eff_rev]
err_hi = [e["ci_high"] - e["partial_lift"] for e in eff_rev]
colors_l = [SAGE if v >= 0 else TERRA for v in lifts_l]
y_p = np.arange(len(flags_l))
ax1.axvline(0, color=INK, linewidth=1.0, alpha=0.6)
ax1.barh(y_p, lifts_l, color=colors_l, height=0.62, alpha=0.9)
ax1.errorbar(lifts_l, y_p, xerr=[err_lo, err_hi], fmt="none", ecolor=INK, elinewidth=1.1, capsize=2.8)
ax1.set_yticks(y_p)
ax1.set_yticklabels(flags_l, fontsize=9, color=INK)
ax1.set_xlabel("Partial Δ-Pawpularity Score (Ridge + 95% Bootstrap CI)", fontsize=9.5, fontweight="bold")
ax1.set_title("A. Photo Composition Effects (N = 9,912 Photos)", fontsize=10.5, fontweight="bold", loc="left", pad=10)
ax1.grid(axis="x", linestyle="--", alpha=0.4, color=BORDER)
ax1.set_axisbelow(True)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
for i, (v, hi, lo) in enumerate(zip(lifts_l, err_hi, err_lo)):
    if v >= 0:
        ax1.text(v + hi + 0.18, i, f"+{v:.2f}", va="center", fontsize=8, fontweight="bold", color=SAGE)
    else:
        ax1.text(v - lo - 0.18, i, f"{v:.2f}", va="center", ha="right", fontsize=8, fontweight="bold", color=TERRA)
ax1.set_xlim(-7.2, 5.6)

ax2 = fig.add_subplot(gs[1])
b_labels = [b["bucket"] for b in photo_buckets]
b_rates = [b["long_stay_rate"] * 100.0 for b in photo_buckets]
b_ns = [b["n"] for b in photo_buckets]
b_cols = [TERRA, "#D67A4B", AMBER, "#4D8B7A", SAGE]
x_p = np.arange(len(b_labels))
bars2 = ax2.bar(x_p, b_rates, color=b_cols, width=0.58)
ax2.set_xticks(x_p)
ax2.set_xticklabels(b_labels, fontsize=9, color=INK)
ax2.set_ylabel("% Still Unadopted After 100 Days", fontsize=9.5, fontweight="bold")
ax2.set_title("B. Listing Photo Volume vs. Long-Stay Risk (N = 14,993)", fontsize=10.5, fontweight="bold", loc="left", pad=10)
ax2.set_ylim(0, max(b_rates) + 12)
ax2.grid(axis="y", linestyle="--", alpha=0.4, color=BORDER)
ax2.set_axisbelow(True)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
for bar, r, n in zip(bars2, b_rates, b_ns):
    ax2.text(bar.get_x() + bar.get_width()/2, r + 1.2, f"{r:.1f}%\n(n={n:,})", ha="center", va="bottom", fontsize=8, fontweight="bold", color=INK)

fig.suptitle("Model B & Listing Impact: Actionable Photo Upgrades Reduce Shelter Stay Risk",
             fontsize=12.5, fontweight="bold", y=1.01, color=INK)
plt.tight_layout()
fig.savefig(os.path.join(ENTREGA_DIR, "fig2_pawpularity_lift.png"), dpi=220, bbox_inches="tight", facecolor=BG)
plt.close(fig)

# --- FIGURE 3 ---
fig = plt.figure(figsize=(14.0, 5.2), dpi=220)
gs = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.28)

ax1 = fig.add_subplot(gs[0])
sg_sel = [s for s in subgroup_stats if s["subgroup"] in [
    "Dogs (Type=1)", "Cats (Type=2)", "Baby (<=3m)", "Adult (12-47m)", "Senior (48m+)",
    "0 Photos", "5+ Photos", "Klang Valley (Selangor/KL)", "Other Malaysian States"
]]
y_s = np.arange(len(sg_sel))
act_r = [s["actual_rate"] * 100 for s in sg_sel]
prd_r = [s["pred_mean"] * 100 for s in sg_sel]
ax1.barh(y_s - 0.17, act_r, height=0.32, color=INK, alpha=0.85, label="Actual >100d Rate (%)")
ax1.barh(y_s + 0.17, prd_r, height=0.32, color=TERRA, alpha=0.9, label="Predicted Mean (%)")
ax1.set_yticks(y_s)
ax1.set_yticklabels([f"{s['subgroup']} (AUC {s['roc_auc']:.2f})" for s in sg_sel], fontsize=8.3, color=INK)
ax1.set_xlabel("Long-Stay (>100 Days) Rate (%)", fontsize=9.5, fontweight="bold")
ax1.set_title("A. Subgroup Calibration & Fairness Audit", fontsize=10.5, fontweight="bold", loc="left", pad=10)
ax1.set_xlim(0, 74)
ax1.grid(axis="x", linestyle="--", alpha=0.4, color=BORDER)
ax1.set_axisbelow(True)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(frameon=True, facecolor=BG, edgecolor=BORDER, fontsize=8.2, loc="lower right")

ax2 = fig.add_subplot(gs[1])
scenarios = ["Conservative\n(1.5% conv)", "Base Case\n(3.5% conv)", "Campaign Peak\n(6.0% conv)"]
gross_funds = [15 * 4.20, 35 * 4.20, 60 * 4.20]
net_shelter = [15 * 3.70, 35 * 3.70, 60 * 3.70]

x_u = np.arange(len(scenarios))
b_net = ax2.bar(x_u, net_shelter, width=0.52, color=SAGE, label="Net Funds to Shelters ($ / 1k MAU)")
ax2.bar(x_u, [g - n for g, n in zip(gross_funds, net_shelter)], bottom=net_shelter, width=0.52, color="#D8CFC2", label="Payment Gateway Fee (~12%)")
ax2.axhline(1.2, color=TERRA, linestyle=":", linewidth=1.8, label="Hosting + ML Inference Cost: $0.00/mo")
ax2.set_xticks(x_u)
ax2.set_xticklabels(scenarios, fontsize=9, color=INK)
ax2.set_ylabel("USD per 1,000 Monthly Active Users", fontsize=9.5, fontweight="bold")
ax2.set_title("B. Unit Economics: $0.00 Infra vs. Shelter Impact", fontsize=10.5, fontweight="bold", loc="left", pad=10)
ax2.set_ylim(0, 305)
ax2.grid(axis="y", linestyle="--", alpha=0.4, color=BORDER)
ax2.set_axisbelow(True)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
for bar, n_val in zip(b_net, net_shelter):
    lbl = "$" + f"{n_val:.0f} net\n($0.00 infra)"
    ax2.text(bar.get_x() + bar.get_width()/2, n_val + 14, lbl, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=INK)
ax2.legend(frameon=True, facecolor=BG, edgecolor=BORDER, fontsize=8.0, loc="upper left")

fig.suptitle("Fairness Verification & Zero-Cost Budget Deployment Economics",
             fontsize=12.5, fontweight="bold", y=1.01, color=INK)
plt.tight_layout()
fig.savefig(os.path.join(ENTREGA_DIR, "fig3_subgroup_economics.png"), dpi=220, bbox_inches="tight", facecolor=BG)
plt.close(fig)

# --- COVER IMAGE (1600x900) ---
fig = plt.figure(figsize=(12.8, 7.2), dpi=125)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_facecolor("#161614")
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")

for x in [6, 94]:
    ax.axvline(x, color="#2C2B27", linewidth=1)
ax.axhline(16, color="#2C2B27", linewidth=1)
ax.axhline(84, color="#2C2B27", linewidth=1)

ax.text(8, 88, "PETFINDER.MY  ·  AI FUR GOOD  ·  BUDGET DEPLOYMENT ARCHITECTURE", color="#C85A32", fontsize=11, fontweight="bold")
ax.text(92, 88, "LIVE AT PAWFUND-AI.PAGES.DEV", color="#9E9B90", fontsize=10, ha="right", fontweight="bold")

ax.text(8, 69, "PawFund AI", color="#F6F5F0", fontsize=44, fontweight="bold")
ax.text(8, 56, "Zero-Cost Browser ML for Shelter Triage,\nPhoto Lift & Micro-Fundraising", color="#D8D4C8", fontsize=20, linespacing=1.35)

kpis = [
    (f"{adopt_results[5]['roc_auc']:.4f}", "Rescuer-Grouped\nROC-AUC (14,993 pets)", "#C85A32"),
    (f"{adopt_results[5]['top20_lift']:.2f}x", "Top-20% Triage Lift\nfor >100-Day Pets", "#2E6F5E"),
    (f"{weights_kb:.1f} KB", "Exact Browser Ensemble\n(LR + 45 LGB Trees)", "#C98A2E"),
    ("$0.00", "Monthly Hosting &\nInference per 1k MAU", "#F6F5F0"),
]
for idx, (val, desc, col) in enumerate(kpis):
    x0 = 8 + idx * 21.5
    rect = plt.Rectangle((x0, 24), 19.5, 22, facecolor="#201F1C", edgecolor="#34332E", linewidth=1.2)
    ax.add_patch(rect)
    ax.text(x0 + 1.8, 37.5, val, color=col, fontsize=22, fontweight="bold")
    ax.text(x0 + 1.8, 27.5, desc, color="#B8B5AA", fontsize=9.5, linespacing=1.3)

ax.text(8, 8.5, "Trained on 14,993 Adoption Profiles + 9,912 Pawpularity Photos  ·  100% Client-Side Inference  ·  Zero Server GPUs",
        color="#9E9B90", fontsize=10.5)
fig.savefig(os.path.join(ENTREGA_DIR, "cover_pawfund_ai.png"), dpi=125, facecolor="#161614")
plt.close(fig)

print("\nALL MODELS, JSON ARTIFACT, SAMPLE PHOTOS, AND 4 EDITORIAL CHARTS GENERATED SUCCESSFULLY!")
