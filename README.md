# PawFund AI

**Zero-cost browser ML for shelter triage, photo lift and micro-fundraising.**

Entry for [PetFinder.my – AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good) (Main Track + Budget Deployment Award).

**Live demo:** https://pawfund-ai.pages.dev

![PawFund AI cover](figures/cover_pawfund_ai.png)

## The problem

Across **14,993** PetFinder.my adoption listings, **27.99% (4,197 pets)** are still unadopted after **100 days**. Long-stay risk falls sharply with listing photos: **62.46%** of pets with 0 photos stay beyond 100 days, versus **18.49%** of pets with 6 or more photos. Those long-stay animals consume the largest share of shelter budgets and receive the least online attention.

## What PawFund AI does

- **Urgency triage.** A 36-feature Logistic Regression + 45-tree LightGBM ensemble scores the probability that a listing stays unadopted for more than 100 days, and ranks the shelter queue.
- **Photo audit.** A Pawpularity lift model plus a real HTML5 Canvas check (Laplacian sharpness, luminance exposure, center contrast) flags blurry or poorly lit photos and recommends concrete listing upgrades.
- **Rescuer Twin card.** A pet owner pairs their own pet with the closest high-urgency Malaysian shelter twin and downloads a shareable PNG impact card.
- **Milestone campaigns.** The studio turns the urgency score and listing upgrades into a transparent micro-fundraiser pitch.

All inference runs in the browser from a **20.0 KB** `model_weights.json`. No photo is uploaded. Hosting and inference cost **$0.00 per 1,000 MAU**.

## Verified results

5-fold `StratifiedGroupKFold` grouped by `RescuerID` (5,595 unique rescuers), so shelter-specific patterns cannot leak across folds.

| Model (5-fold rescuer-grouped CV) | ROC-AUC | PR-AUC | Top-20% recall | Top-20% lift |
|---|---:|---:|---:|---:|
| Dummy baseline (base rate 27.99%) | 0.5000 | 0.2799 | 20.87% | 1.04x |
| Heuristic (age + photo count) | 0.6623 | 0.4034 | 30.36% | 1.52x |
| L2 Logistic Regression (36 features) | 0.7267 | 0.5045 | 38.77% | 1.94x |
| Compact LightGBM (45 depth-3 trees) | 0.7259 | 0.5008 | 38.81% | 1.94x |
| **PawFund browser ensemble (40% LR + 60% compact LGB)** | **0.7339** | **0.5142** | **39.58%** | **1.98x** |
| Full server ensemble (35% LR + 65% 220-tree LGB) | 0.7437 | 0.5249 | 40.41% | 2.02x |

- Prioritizing the **top 20%** highest-urgency pets captures **39.58%** of all >100-day stays (**1.98x lift**; 55.4% precision vs. 28.0% base rate).
- The 20.0 KB browser ensemble keeps **98.7%** of the heavy server ensemble's ROC-AUC and removes server inference cost. JSON tree parity versus LightGBM is verified to `< 1e-3`.
- Ungrouped `StratifiedKFold` inflates the full LightGBM ROC-AUC from **0.7444** to **0.7607** (**+0.0163** leakage bias), which is why validation is grouped by rescuer.
- Photo Pawpularity (N = 9,912): **Blur −3.63 points** (95% CI [−5.62, −1.89], p = 0.019); **Face clearly visible +2.35 points** (95% CI [+0.53, +4.30]).
- Subgroup ROC-AUC stays balanced: dogs 0.7345, cats 0.7308, seniors 48m+ 0.7392, Klang Valley 0.7330, other Malaysian states 0.7225.

| Figure | What it shows |
|---|---|
| [fig1_urgency_validation.png](figures/fig1_urgency_validation.png) | Leakage ablation, calibration, and the top-20% triage gains curve |
| [fig2_pawpularity_lift.png](figures/fig2_pawpularity_lift.png) | Photo composition effects and photo volume vs. long-stay risk |
| [fig3_subgroup_economics.png](figures/fig3_subgroup_economics.png) | Subgroup fairness audit and $0.00 infrastructure economics |

## $0.00 / 1,000 MAU architecture

| Layer | Where it runs | Monthly cost |
|---|---|---:|
| Static app (HTML, CSS, JS) | Cloudflare Pages free tier + global CDN | $0.00 |
| Urgency + Pawpularity models | Visitor browser, 20.0 KB JSON | $0.00 |
| Photo sharpness / exposure check | Visitor browser, HTML5 Canvas | $0.00 |
| Rescuer Twin PNG card | Visitor browser, Canvas | $0.00 |

Fixed infrastructure stays at **$0.00/month** from 1,000 to 50,000+ MAU. In the base case (1,000 MAU, 3.5% conversion, $4.20 average pledge), about **88%** of gross funds remain for shelters after payment processing. Checkout and shelter payouts in the live demo are **simulated** and labeled as such.

## Repository layout

```
web/          Deployed Cloudflare Pages source (index.html, app.js, styles.css, model_weights.json, assets/pets)
notebooks/    Reproducible Kaggle notebook
writeup/      Official competition write-up
figures/      Cover and validation figures
src/          Training, validation, figure generation, and exported metrics
```

## Quickstart

Serve the live app locally (any static server):

```bash
cd web
python3 -m http.server 8080
# open http://localhost:8080
```

Reproduce training and figures. Download the official competition data into `data/` with this layout:

```
data/petfinder-adoption-prediction/train/train.csv
data/petfinder-pawpularity-score/train.csv
data/petfinder-adoption-prediction/breed_labels.csv
data/petfinder-adoption-prediction/state_labels.csv
data/petfinder-adoption-prediction/color_labels.csv
```

```bash
python3 -m pip install numpy pandas scipy scikit-learn lightgbm matplotlib pillow
python3 src/train_models.py
```

The script writes `web/model_weights.json`, `src/metrics_summary.json` and the figures. The competition image archive is optional: set `PAWFUND_ZIP` to its path to re-extract the six showcase photos; otherwise the bundled showcase profiles are kept.

The notebook `notebooks/pawfund_ai_kaggle_notebook.ipynb` runs on Kaggle with the competition data attached, or locally against `./data`.

## License

MIT. See [LICENSE](LICENSE). Competition datasets remain subject to the PetFinder.my / Kaggle competition rules and are not redistributed here.
