# PawFund AI: Zero-Cost Browser ML for Shelter Triage, Photo Lift & Micro-Fundraising

**Live Deployed Web App:** https://pawfund-ai.pages.dev  
**Target Tracks:** Main Track (#1) & Budget Deployment Award

---

## 1. The Problem: Shelter Funds Go to Visible Pets, While Cloud AI Burns Donations

Across Malaysia's **14,993** PetFinder.my adoption listings, **27.99% (4,197 pets)** remain unadopted after **100 days** (`AdoptionSpeed == 4`). Long-stay pets—disproportionately adult local mixed-breeds, unsterilized strays, and listings with few or blurry photos—consume the largest share of shelter food, housing, and veterinary budgets yet receive the least online attention. Meanwhile, typical AI fundraising apps rely on paid GPU servers or LLM APIs that burn **25–60%** of every micro-donation on infrastructure overhead.

**PawFund AI** solves both problems simultaneously: it is a purely digital fundraising and listing-optimization studio powered by an **exact 20.0 KB browser-native ML ensemble** deployed on Cloudflare Pages Free Tier at **$0.00/month hosting and inference cost**. Every ringgit or dollar raised goes to verified shelters, not cloud bills.

---

## 2. Data Science & Rigorous Validation (Both Official Datasets)

### Model A: Adoption Urgency Predictor (`petfinder-adoption-prediction`, N = 14,993)
- **Target:** Binary long-stay urgency `is_long_stay = (AdoptionSpeed == 4)` (>100 days unadopted).
- **Leakage-Free Validation:** Because the 14,993 profiles come from **5,595 unique rescuers** (`RescuerID`), random cross-validation leaks shelter-specific patterns. We enforce **5-fold `StratifiedGroupKFold` grouped by `RescuerID`**. To prove why this matters, we ran an explicit leakage ablation: ungrouped `StratifiedKFold` inflates LightGBM ROC-AUC from **0.7444** to **0.7607** (**+0.0163 leakage bias**).
- **Feature Engineering (36 zero-leakage listing-time features):** Species, age & life-stage indicators, breed mix, coat/size, medical readiness (vaccination, deworming, sterilization, unknown-status count, health), litter quantity, adoption fee, photo/video count, profile completeness (proper name, bio length, rescue-context keywords), and Malaysian state indicators.

| Model (5-Fold Rescuer-Grouped CV) | ROC-AUC | PR-AUC | Brier | ECE | Top-20% Recall | Top-20% Lift | Infra Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dummy Baseline (Base Rate 27.99%) | 0.5000 | 0.2799 | 0.2016 | 0.0000 | 20.87% | 1.04x | $0.00 |
| Heuristic (Age + Photo Count) | 0.6623 | 0.4034 | 0.1911 | 0.0365 | 30.36% | 1.52x | $0.00 |
| L2 Logistic Regression (36 features) | 0.7267 | 0.5045 | 0.1751 | 0.0066 | 38.77% | 1.94x | $0.00 |
| Compact LightGBM (45 depth-3 trees) | 0.7259 | 0.5008 | 0.1773 | 0.0403 | 38.81% | 1.94x | $0.00 |
| **PawFund Browser Ensemble (40% LR + 60% Compact LGB)** | **0.7339** | **0.5142** | **0.1743** | **0.0318** | **39.58%** | **1.98x** | **$0.00** |
| Full Server Ensemble (35% LR + 65% 220-tree LGB) | 0.7437 | 0.5249 | 0.1709 | 0.0147 | 40.41% | 2.02x | Server GPU/CPU |

**Deployment Trade-Off:** By serializing the exact standardized Logistic Regression weights plus all **45 shallow LightGBM decision trees** verbatim into `model_weights.json` (**20.0 KB total**, verified `< 1e-3` parity against scikit-learn/LightGBM), PawFund AI retains **98.7%** of the heavy server ensemble's ROC-AUC while eliminating **100%** of server inference cost. Prioritizing fundraising on the **top 20%** highest-urgency pets captures **39.58%** of all >100-day shelter stays (**1.98x lift**, 55.4% precision vs. 28.0% base rate).

**Listing Photo Volume Impact (N = 14,993):** Empirical long-stay risk drops more than **3.3x** as listing photo volume increases: **62.46%** with 0 photos (n=341) -> **32.85%** with 1 photo (n=3,075) -> **29.29%** with 2-3 photos (n=5,029) -> **25.70%** with 4-5 photos (n=4,028) -> **18.49%** with 6+ photos (n=2,520).

### Model B: Photo Pawpularity & Listing Lift Scorer (`petfinder-pawpularity-score`, N = 9,912)
- **Honest Scientific Finding:** On 5-fold decile-stratified CV across all 9,912 photos (mean **38.04**, std **20.59**), the 12 binary composition metadata flags alone explain modest total variance: Compact LightGBM achieves **RMSE 20.5658** (Blended Ridge+LGB **20.5710**, `r = 0.0498`) vs. Mean Baseline **20.5910**. Pixel-level aesthetics (lighting, expression, framing) dominate raw engagement variance.
- **Statistically Significant Actionable Lift:** Estimating partial marginal effects via Ridge regression with **500-resample 95% bootstrap confidence intervals** and Welch t-tests reveals clear structural penalties and gains:
  - **`Blur`:** **-3.63 Pawpularity points** (95% CI `[-5.62, -1.89]`, `p = 0.019`) — the strongest statistically significant defect.
  - **`Face` clearly visible:** **+2.35 points** (95% CI `[+0.53, +4.30]`).
  - **`Group`:** **+1.21 points** (95% CI `[+0.02, +2.47]`).
- **Client-Side Pixel Vision Bridge:** Because binary tags alone miss pixel quality, PawFund AI pairs Model B with a **real HTML5 Canvas image analyzer** executing locally in the browser (4-neighbor **Laplacian variance** blur detector, luminance exposure check, and center-to-border subject contrast). When a rescuer uploads a blurry photo, Canvas automatically detects blur and recommends a sharp daylight retake—at **$0.00** GPU cost and zero image upload.

### Subgroup Fairness & Honest Error Analysis
- **Subgroup Parity:** Out-of-fold calibration and discrimination remain balanced across Dogs (**AUC 0.7345**, actual 29.7% vs. pred 29.2%), Cats (**AUC 0.7308**, actual 26.0% vs. pred 26.9%), Senior pets 48m+ (**AUC 0.7392**, actual 33.3% vs. pred 33.5%), Klang Valley (**AUC 0.7330**), and Other Malaysian States (**AUC 0.7225**).
- **Failure Modes:** High-confidence false negatives (actual >100d, predicted <20%: **604 rows / 4.03%**) have a median age of **2.0 months** and **4.0 photos**—young, well-photographed pets whose long stay stems from unrecorded behavioral/medical issues or inactive rescuer follow-up. High-confidence false positives (actual <=100d, predicted >55%: **165 rows / 1.10%**, median age 15m, 1 photo) typically reflect offline adoptions not visible in tabular metadata.

---

## 3. Product Loop, Revenue Mechanics & Live vs. Simulated Scope

**Who Pays & Why:**
1. **$3–$12 Rescuer Twin Shareable Impact Card (Primary Consumer Loop):** Pet owners upload a photo of their own pet to generate a downloadable, studio-grade PNG impact card pairing their pet with their closest high-urgency Malaysian shelter twin (matched by species and urgency tier). Owners share the card on WhatsApp, Instagram, and X—turning pet pride into viral shelter fundraising.
2. **Milestone Micro-Fundraisers (Rescuer Studio):** Rescuers inspect any shelter pet's live urgency score, apply quantified listing upgrades (e.g., adding 6 sharp photos), and copy an auto-generated transparent milestone campaign ($10 food/deworming, $25 vaccination, $40 sterilization/foster).

**How Money Reaches Shelters:** In production, supporters pay via **Stripe / Malaysian FPX**. After variable payment processing (~3.4% + $0.30, ~12% on a $4.20 average pledge), **~88% net** settles directly into verified PetFinder.my shelter/rescuer bank accounts on a whitelisted payout ledger (Cloudflare D1 Free Tier). Zero platform markup or AI server deduction is taken.

**Live vs. Simulated Disclosure:**
- **100% Live at https://pawfund-ai.pages.dev:** Real 36-feature Logistic + 45-tree LightGBM urgency inference (<1 ms), real 9,912-photo Pawpularity scorer, real HTML5 Canvas Laplacian blur/exposure diagnostics, 6 real PetFinder.my shelter profiles & photos, what-if upgrade simulator, campaign pitch generator, unit economics calculator, and downloadable Rescuer Twin PNG card.
- **Simulated for Hackathon Demo:** Payment checkout ($3/$5/$12 tiers) and shelter payout disbursement are explicitly labeled as simulated client-side flows so judges can test the complete journey with zero financial charges.

---

## 4. Anti-Bot & Abuse Safeguards

- **Verified Shelter Payout Whitelist:** Only pre-verified PetFinder.my shelter/rescuer IDs with KYC-checked Malaysian bank/FPX accounts can receive disbursements—eliminating fake-pet fraud.
- **Edge Rate Limiting & Proof-of-Humanity:** Cloudflare WAF rate-limiting + Turnstile invisible challenge protect checkout and campaign endpoints against spam and card-testing bots at $0.00.
- **Sponsor-Matching Integrity:** Corporate matching pools trigger solely on settled payment webhooks (never raw clicks or page views) with per-IP velocity caps and anomaly alerts.
- **Privacy-First Local Vision:** Pet photos never leave the user's browser; all Canvas pixel analysis and PNG rendering happen locally.

---

## 5. Operating Cost & Margin (Budget Deployment Award)

| Monthly Metric (per 1,000 MAU) | Conservative (1.5% conv) | Base Case (3.5% conv) | Campaign Peak (6.0% conv) |
|---|---:|---:|---:|
| Paying Supporters (avg $4.20 gross) | 15 | 35 | 60 |
| Gross Funds Raised | $63.00 | $147.00 | $252.00 |
| **Hosting + Global CDN (Cloudflare Pages)** | **$0.00** | **$0.00** | **$0.00** |
| **ML Inference (20.0 KB Browser JSON + Canvas)** | **$0.00** | **$0.00** | **$0.00** |
| **Ledger DB (Cloudflare D1 Free Tier)** | **$0.00** | **$0.00** | **$0.00** |
| Variable Payment Gateway Fee (~3.4% + $0.30) | $7.56 | $17.64 | $30.24 |
| **Net Funds Delivered to Shelters** | **$55.44 (88.0%)** | **$129.36 (88.0%)** | **$221.76 (88.0%)** |

Because fixed infrastructure and ML inference stay at **$0.00/month** from 1,000 to 50,000+ MAU, PawFund AI is immediately net-positive from its very first $3 supporter and scales shelter impact linearly without ever draining rescue funds on cloud compute.
