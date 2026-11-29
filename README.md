# Probabilistic Customer Lifetime Value — BG/NBD + Gamma-Gamma

**Daily Data Analytics Project · Day 27**

Customer-level 12-month CLV for a Baku online cosmetics store, built **from scratch** (SciPy maximum likelihood, no `lifetimes` package), validated on a 26-week holdout and turned into churn flags, value tiers and a channel budget recommendation.

## Business question
Customers of an online shop never "cancel" — they just stop buying. Marketing spends ~200k AZN/yr across Instagram, Google Ads, Referral and Organic and asks:

1. Which customers are still **alive**, and which have silently churned?
2. How many orders and how much margin will each customer bring in the **next 12 months**?
3. Does the model actually **predict a period it has not seen**?
4. Which acquisition channel buys the most valuable customers (**LTV : CAC**)?

## Approach
| Step | What |
|---|---|
| Data quality | Removed 0.6% webhook duplicates, 25 zero-value test orders, matched & removed refunds (1.2%), collapsed same-day orders into purchase occasions |
| Calibration / holdout | Fit on Jan 2024 – Dec 2025, validate on Jan – Jun 2026 (26 weeks) |
| **BG/NBD** | Purchase rate λ ~ Gamma(r, α), dropout p ~ Beta(a, b); MLE with Nelder-Mead, standard errors from a numerical Hessian |
| **Gamma-Gamma** | Spend model with shrinkage toward the population mean; independence of spend & frequency checked (ρ = 0.01) |
| CLV | Week-by-week conditional expected transactions × expected spend × 38% margin, discounted at 12%/yr |
| Decisions | P(alive) churn flags, CLV tiers, win-back list, LTV:CAC by channel, budget what-if |

Fitted BG/NBD: r = 0.853 (±0.018), α = 7.54 (±0.20), a = 0.765 (±0.055), b = 3.84 (±0.36) → while alive a customer buys ~5.9×/yr and has a 16.6% chance of leaving after each repeat purchase.

## Key KPIs (from the executed notebook)
| KPI | Value |
|---|---|
| Customers / clean orders | 8,980 / 49,937 |
| Revenue (Jan 2024 – Jun 2026) | 2,177,314 AZN |
| Average order value | 43.60 AZN |
| Holdout transactions — predicted vs actual | **9,960 vs 9,928 (+0.3%)** |
| Naive run-rate forecast error | +61.4% |
| Per-customer MAE — BG/NBD vs naive | **0.93 vs 1.35** |
| Customers with P(alive) < 0.3 | 22.2% — only 6.3% of them bought in the holdout (vs 54.1% for P(alive) ≥ 0.7) |
| Next-12-month CLV (margin, discounted) | 292,904 AZN (mean 32.64 AZN) |
| Share of CLV held by top 20% customers | 64.6% |
| Win-back list (x ≥ 3, P(alive) < 0.3) | 859 customers |
| LTV : CAC — Organic / Referral / Instagram / Google Ads | 15.0× / 11.0× / 4.2× / 3.1× |

## Charts
**The model tracks cumulative repeat purchases almost perfectly — including the 26-week holdout**
![tracking](images/03_tracking_cumulative.png)

**Holdout purchases by calibration frequency: BG/NBD vs naive run-rate**
![conditional](images/04_conditional_expectation.png)

**P(alive) matches who actually came back: frequent buyers who went silent are the most likely to be gone**
![p alive](images/05_p_alive_heatmap.png)

**CLV is concentrated — top 5% of customers hold 32% of next-year value**
![clv](images/06_clv_concentration.png)

**LTV vs CAC by acquisition channel (H1-2025 cohort)**
![channels](images/07_channel_ltv_cac.png)

| Tier | Customers | Avg P(alive) | Expected orders (12m) | Avg CLV (AZN) | Share of CLV |
|---|---|---|---|---|---|
| VIP (top 5%) | 449 | 0.88 | 8.89 | 209.03 | 32.0% |
| High (80–95%) | 1,346 | 0.79 | 4.61 | 70.92 | 32.6% |
| Mid (50–80%) | 2,692 | 0.76 | 1.97 | 25.86 | 23.8% |
| Low (bottom 50%) | 4,487 | 0.48 | 0.60 | 7.57 | 11.6% |

## Recommendations
| Finding | Recommendation |
|---|---|
| BG/NBD forecasts the holdout within 0.3%; run-rate extrapolation overshoots by 61% | Use BG/NBD for the 2026 revenue plan; refit quarterly |
| 22% of customers have P(alive) < 0.3 and almost none of them return | Exclude them from paid re-targeting; send one win-back offer to the 859 formerly frequent buyers |
| Top 20% of customers hold 65% of future value | VIP perks (early access, free delivery) for the top 5% — protect before acquiring more |
| Gamma-Gamma spend beats raw historical averages (12.8 vs 13.4 AZN MAE) | Size vouchers on model-based expected spend, not the last basket |
| Referral customers are the most valuable (LTV 132 AZN, highest P(alive)); Google Ads barely clears 3× | Move 20% of Google Ads budget (14k AZN) to Referral: ≈ +75k AZN cohort LTV (+7.2%) even if Referral CAC rises 30% |

## Tech stack
Python · pandas · NumPy · SciPy (`optimize`, `special.hyp2f1`, `gammaln`) · matplotlib · seaborn · nbformat / nbconvert

## Project structure
```
day-27-probabilistic-clv-bgnbd/
├── data/
│   ├── generate_data.py              # synthetic order log (fixed seed 27)
│   └── orders.csv
├── notebooks/
│   └── probabilistic_clv_bgnbd.ipynb # executed analysis
├── images/                           # charts used above
├── reports/
│   ├── kpis.json
│   ├── findings.csv
│   └── customer_clv_scores.csv       # P(alive), expected orders, CLV, tier per customer
├── build_notebook.py                 # builds the notebook with nbformat
└── requirements.txt
```

## How to run
```bash
pip install -r requirements.txt
python data/generate_data.py
python build_notebook.py
cd notebooks && python -m nbconvert --to notebook --execute --inplace probabilistic_clv_bgnbd.ipynb
```

> **Note:** all data is **synthetic**, generated with a fixed seed from a BG/NBD + Gamma-Gamma process with channel-specific behaviour. CAC, margin and budget figures are illustrative assumptions. No real customer data is used.

## 🇦🇿 Azərbaycanca xülasə
Bakıdakı onlayn kosmetika mağazası üçün hər müştərinin növbəti 12 ayda gətirəcəyi dəyəri (CLV) BG/NBD və Gamma-Gamma modelləri ilə sıfırdan hesabladıq. Model görmədiyi 6 aylıq dövrü **+0.3% xəta** ilə proqnozlaşdırdı (sadə "keçmiş temp davam edir" yanaşması +61% səhv edir). Müştərilərin 22%-i artıq "səssizcə gedib" (P(alive) < 0.3) — onlara reklam pulu xərcləmək əvəzinə 859 keçmiş aktiv müştəriyə bir dəfəlik geri qaytarma təklifi tövsiyə olunur. Gələcək dəyərin 65%-i müştərilərin ən yaxşı 20%-indədir. Kanallar üzrə ən sərfəlisi Referral, ən zəifi Google Ads-dir (LTV:CAC 3.1×); büdcənin 14k AZN-ni Google Ads-dən Referral-a keçirmək kohortun dəyərini ~7% artırır.
