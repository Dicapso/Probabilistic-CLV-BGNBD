"""Builds notebooks/probabilistic_clv_bgnbd.ipynb with nbformat.
Run, then execute with:
    python -m nbconvert --to notebook --execute --inplace notebooks/probabilistic_clv_bgnbd.ipynb
"""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Probabilistic Customer Lifetime Value — BG/NBD + Gamma-Gamma
**Daily Data Analytics Project · Day 27**

## 1. Business question
A Baku online cosmetics store has no subscriptions: customers simply stop buying without telling anyone
(a *non-contractual* setting). Marketing spends ~200k AZN/yr on four acquisition channels and asks:

1. **Who is still "alive"?** Which customers are likely to buy again, and which have silently churned?
2. **How many orders and how much revenue will each customer bring in the next 12 months?**
3. **Can we trust the model?** Does it predict a held-out 6-month period it never saw?
4. **Which channel buys the most valuable customers?** CLV : CAC by channel, and where to move budget.

Approach: fit the **BG/NBD** purchase-frequency model and the **Gamma-Gamma** spend model *from scratch*
(maximum likelihood with SciPy, no `lifetimes` package) on Jan 2024 – Dec 2025 data, validate on Jan–Jun 2026.

*All data is synthetic (fixed seed) — see `data/generate_data.py`.*
""")

code("""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from scipy.optimize import minimize
from scipy.special import gammaln, betaln, hyp2f1

pd.set_option("display.precision", 3)
sns.set_theme(style="whitegrid", context="notebook")
IMG = Path("../images"); IMG.mkdir(exist_ok=True)
CAL_END = pd.Timestamp("2025-12-31"); HOLD_END = pd.Timestamp("2026-06-30")
HOLD_W = (HOLD_END - CAL_END).days / 7
CAC = {"Instagram": 22.0, "Google Ads": 30.0, "Referral": 12.0, "Organic": 6.0}   # AZN per new customer (finance)
MARGIN, ANNUAL_DISC = 0.38, 0.12
CH_COL = {"Instagram": "#c13584", "Google Ads": "#4285f4", "Referral": "#2a9d8f", "Organic": "#8d99ae"}
raw = pd.read_csv("../data/orders.csv", parse_dates=["order_date"])
raw.head()
""")

md("## 2. Data quality check")
code("""
key = ["customer_id", "order_date", "amount_azn", "channel"]
dq = pd.Series({
    "rows": len(raw),
    "customers": raw.customer_id.nunique(),
    "exact_duplicate_rows (excl. order_id)": raw.duplicated(key).sum(),
    "refund_rows (amount < 0)": (raw.amount_azn < 0).sum(),
    "zero_value_test_orders": (raw.amount_azn == 0).sum(),
    "missing_city": raw.city.isna().sum(),
    "date_range": f"{raw.order_date.min():%Y-%m-%d} → {raw.order_date.max():%Y-%m-%d}",
})
dq.to_frame("value")
""")
code("""
df = raw.drop_duplicates(key).loc[lambda d: d.amount_azn != 0].copy()
# Match each refund to the most recent earlier purchase of the same customer and amount, drop both.
refunds = df[df.amount_azn < 0]
df = df[df.amount_azn > 0]
drop_idx = []
for r in refunds.itertuples():
    cand = df[(df.customer_id == r.customer_id) & np.isclose(df.amount_azn, -r.amount_azn)
              & (df.order_date <= r.order_date)]
    if len(cand):
        drop_idx.append(cand.index[-1])
refund_value = df.loc[drop_idx, "amount_azn"].sum()
df = df.drop(drop_idx)
df["city"] = df.city.fillna("Unknown")
print(f"matched refunds: {len(drop_idx)}/{len(refunds)}  ({refund_value:,.0f} AZN removed)")
print(f"clean orders: {len(df):,}  (removed {len(raw) - len(df):,} rows)")

# BG/NBD works on purchase *occasions*: collapse same-day orders of a customer into one transaction
tx = (df.groupby(["customer_id", "order_date"], as_index=False)
        .agg(amount=("amount_azn", "sum"), channel=("channel", "first"), city=("city", "first")))
cust = tx.groupby("customer_id").agg(first=("order_date", "min"), channel=("channel", "first"), city=("city", "first"))
print(f"transactions after same-day collapse: {len(tx):,}")
""")

md("## 3. Headline KPIs & EDA")
code("""
K = {}
cal = tx[tx.order_date <= CAL_END]; hold = tx[tx.order_date > CAL_END]
K["customers"] = int(len(cust)); K["orders_clean"] = int(len(df))
K["revenue_total_azn"] = round(df.amount_azn.sum())
K["aov_azn"] = round(df.amount_azn.mean(), 2)
K["refund_rate_pct"] = round(100 * len(drop_idx) / len(df), 2)
rep = tx.groupby("customer_id").size()
K["repeat_customer_rate_pct"] = round(100 * (rep > 1).mean(), 1)
K["orders_per_customer"] = round(rep.mean(), 2)
m = tx.set_index("order_date").resample("MS").agg({"amount": "sum", "customer_id": "nunique"})
m["new"] = cust.groupby(cust["first"].dt.to_period("M").dt.to_timestamp()).size()
fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
ax[0].bar(m.index, m.amount / 1000, width=20, color="#6d597a")
ax[0].axvline(CAL_END, color="k", ls="--"); ax[0].text(CAL_END, ax[0].get_ylim()[1] * .92, "  holdout →")
ax[0].set_title("Monthly revenue (k AZN)")
ax[1].plot(m.index, m.customer_id, label="active buyers", color="#355070")
ax[1].plot(m.index, m.new.fillna(0), label="new customers", color="#e56b6f")
ax[1].axvline(CAL_END, color="k", ls="--"); ax[1].legend(); ax[1].set_title("Customers per month")
plt.tight_layout(); plt.savefig(IMG / "01_monthly_trend.png", dpi=120); plt.show()
pd.Series(K)
""")
code("""
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
rep.clip(upper=20).value_counts().sort_index().plot.bar(ax=ax[0], color="#355070")
ax[0].set_title("Transactions per customer (20 = 20+)"); ax[0].set_xlabel("transactions")
sns.histplot(df.amount_azn.clip(upper=200), bins=50, ax=ax[1], color="#b56576")
ax[1].set_title("Order value (AZN, clipped at 200)")
plt.tight_layout(); plt.savefig(IMG / "02_frequency_spend.png", dpi=120); plt.show()
""")

md("""
## 4. Calibration summary (RFM in model units)
For each customer acquired before the calibration end (weeks):
* **x** = number of *repeat* transactions, **t_x** = time of last purchase since first purchase, **T** = customer age at calibration end.
* **m_x** = mean value of the repeat transactions (Gamma-Gamma input).
""")
code("""
c = cal.merge(cust[["first"]], left_on="customer_id", right_index=True)
c["t"] = (c.order_date - c["first"]).dt.days / 7
g = c.groupby("customer_id")
rfm = pd.DataFrame({
    "x": g.size() - 1,
    "t_x": g.t.max(),
    "T": (CAL_END - g["first"].first()).dt.days / 7,
})
first_amt = c.sort_values("order_date").groupby("customer_id").amount.first()
rep_sum = g.amount.sum() - first_amt
rfm["m_x"] = np.where(rfm.x > 0, rep_sum / rfm.x.replace(0, np.nan), np.nan)
rfm = rfm.join(cust[["channel", "city"]])
rfm["x_hold"] = hold.groupby("customer_id").size().reindex(rfm.index, fill_value=0)
rfm["rev_hold"] = hold.groupby("customer_id").amount.sum().reindex(rfm.index, fill_value=0)
print(f"customers in calibration: {len(rfm):,}  |  with ≥1 repeat: {(rfm.x > 0).mean():.1%}")
rfm.describe().T[["mean", "50%", "max"]]
""")

md("""
## 5. BG/NBD model (Fader, Hardie & Lee 2005)
* While alive, a customer buys as a Poisson process with rate λ ~ Gamma(r, α).
* After every repeat purchase the customer drops out with probability p ~ Beta(a, b).

Log-likelihood per customer:
$$\\ell = \\ln\\frac{\\Gamma(r+x)\\alpha^r}{\\Gamma(r)} + \\ln\\frac{B(a, b+x)}{B(a,b)} +
\\ln\\Big[(\\alpha+T)^{-(r+x)} + \\mathbb{1}_{x>0}\\frac{a}{b+x-1}(\\alpha+t_x)^{-(r+x)}\\Big]$$
""")
code("""
x, tx_, T = rfm.x.values.astype(float), rfm.t_x.values, rfm["T"].values

def bgnbd_ll(params, x, tx_, T):
    r, alpha, a, b = np.exp(params)
    A1 = gammaln(r + x) - gammaln(r) + r * np.log(alpha)
    A2 = betaln(a, b + x) - betaln(a, b)
    A3 = -(r + x) * np.log(alpha + T)
    A4 = np.where(x > 0, np.log(a) - np.log(np.maximum(b + x - 1, 1e-12)) - (r + x) * np.log(alpha + tx_), -np.inf)
    return -(A1 + A2 + np.logaddexp(A3, A4)).sum()

res = minimize(bgnbd_ll, np.log([1, 5, 1, 3]), args=(x, tx_, T), method="Nelder-Mead",
               options={"maxiter": 8000, "xatol": 1e-7, "fatol": 1e-7})
r, alpha, a, b = np.exp(res.x)
# standard errors from a numerical Hessian on the log scale (delta method)
def num_hess(f, p, h=1e-4):
    k = len(p); H = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            e_i, e_j = np.eye(k)[i] * h, np.eye(k)[j] * h
            H[i, j] = (f(p + e_i + e_j) - f(p + e_i - e_j) - f(p - e_i + e_j) + f(p - e_i - e_j)) / (4 * h * h)
    return H
cov = np.linalg.inv(num_hess(lambda p: bgnbd_ll(p, x, tx_, T), res.x))
se = np.exp(res.x) * np.sqrt(np.diag(cov))
bg = pd.DataFrame({"estimate": [r, alpha, a, b], "std_err": se}, index=["r", "alpha", "a", "b"])
print(f"converged={res.success}  −LL={res.fun:,.1f}")
print(f"mean purchase rate while alive: {r / alpha:.3f}/week ≈ {52 * r / alpha:.1f}/yr ; mean dropout prob per purchase: {a / (a + b):.3f}")
bg
""")
code("""
def p_alive(x, tx_, T, r=r, alpha=alpha, a=a, b=b):
    ratio = np.where(x > 0, a / np.maximum(b + x - 1, 1e-12) * ((alpha + T) / (alpha + tx_)) ** (r + x), 0.0)
    return 1 / (1 + ratio)

def cond_exp(t, x, tx_, T, r=r, alpha=alpha, a=a, b=b):
    \"\"\"E[# transactions in (T, T+t] | x, t_x, T]\"\"\"
    z = t / (alpha + T + t)
    num = (a + b + x - 1) / (a - 1) * (1 - ((alpha + T) / (alpha + T + t)) ** (r + x) * hyp2f1(r + x, b + x, a + b + x - 1, z))
    ratio = np.where(x > 0, a / np.maximum(b + x - 1, 1e-12) * ((alpha + T) / (alpha + tx_)) ** (r + x), 0.0)
    return num / (1 + ratio)

def uncond_exp(t, r=r, alpha=alpha, a=a, b=b):
    \"\"\"E[X(t)] repeat transactions for a new customer of age t\"\"\"
    t = np.asarray(t, float)
    return (a + b - 1) / (a - 1) * (1 - (alpha / (alpha + t)) ** r * hyp2f1(r, b, a + b - 1, t / (alpha + t)))

rfm["p_alive"] = p_alive(x, tx_, T)
rfm["pred_hold"] = cond_exp(HOLD_W, x, tx_, T)
""")

md("## 6. Validation on the 26-week holdout")
code("""
# (a) cumulative repeat transactions: actual vs model, week by week (tracking plot)
full = tx.merge(cust[["first"]], left_on="customer_id", right_index=True)
full = full[full["first"] <= CAL_END]
full["is_repeat"] = full.groupby("customer_id").cumcount() > 0
weeks = pd.date_range(cust["first"].min(), HOLD_END, freq="W-SUN")
origin = cust["first"].min()
births_w = ((cust.loc[rfm.index, "first"] - origin).dt.days / 7).to_numpy()
rep_dates = np.sort(full.loc[full.is_repeat, "order_date"].to_numpy())
actual_cum = np.searchsorted(rep_dates, weeks.to_numpy(), side="right")
model_cum = [uncond_exp(np.clip((w - origin).days / 7 - births_w, 0, None)).sum() for w in weeks]
fig, ax = plt.subplots(figsize=(11, 4.3))
ax.plot(weeks, np.array(actual_cum) / 1000, color="k", label="actual")
ax.plot(weeks, np.array(model_cum) / 1000, color="#e56b6f", ls="--", label="BG/NBD")
ax.axvline(CAL_END, color="grey", ls=":"); ax.text(CAL_END, ax.get_ylim()[1] * .9, "  holdout")
ax.set_title("Cumulative repeat transactions (thousands) — calibration customers"); ax.legend()
plt.tight_layout(); plt.savefig(IMG / "03_tracking_cumulative.png", dpi=120); plt.show()
K["holdout_actual_tx"] = int(rfm.x_hold.sum())
K["holdout_pred_tx"] = round(float(rfm.pred_hold.sum()))
K["holdout_total_error_pct"] = round(100 * (rfm.pred_hold.sum() / rfm.x_hold.sum() - 1), 1)
K["holdout_mae_per_customer"] = round(float((rfm.pred_hold - rfm.x_hold).abs().mean()), 3)
naive = rfm.x / rfm["T"] * HOLD_W              # naive "past rate continues" benchmark
K["naive_mae_per_customer"] = round(float((naive - rfm.x_hold).abs().mean()), 3)
K["naive_total_error_pct"] = round(100 * (naive.sum() / rfm.x_hold.sum() - 1), 1)
{k: K[k] for k in K if k.startswith(("holdout", "naive"))}
""")
code("""
# (b) conditional expectation by calibration frequency
grp = rfm.assign(bucket=rfm.x.clip(upper=12)).groupby("bucket")
cmp_ = pd.DataFrame({"customers": grp.size(), "actual": grp.x_hold.mean(), "BG/NBD": grp.pred_hold.mean(),
                     "naive": naive.groupby(rfm.x.clip(upper=12)).mean()})
fig, ax = plt.subplots(figsize=(10, 4.2))
ax.plot(cmp_.index, cmp_.actual, "ko-", label="actual")
ax.plot(cmp_.index, cmp_["BG/NBD"], "s--", color="#e56b6f", label="BG/NBD")
ax.plot(cmp_.index, cmp_.naive, "^:", color="#8d99ae", label="naive run-rate")
ax.set_xlabel("repeat transactions in calibration (12 = 12+)"); ax.set_ylabel("mean transactions in holdout")
ax.set_title("Holdout transactions conditional on calibration frequency"); ax.legend()
plt.tight_layout(); plt.savefig(IMG / "04_conditional_expectation.png", dpi=120); plt.show()
cmp_.round(2).T
""")
code("""
# (c) the key insight: high past frequency + long silence = probably dead
pa = rfm[rfm.x > 0].copy()
pa["recency_gap_w"] = pa["T"] - pa.t_x
pa["freq_band"] = pd.cut(pa.x, [0, 2, 5, 10, 100], labels=["1-2", "3-5", "6-10", "11+"])
pa["gap_band"] = pd.cut(pa.recency_gap_w, [-0.1, 4, 12, 26, 52, 200], labels=["≤4w", "4-12w", "12-26w", "26-52w", ">52w"])
heat = pa.pivot_table(index="freq_band", columns="gap_band", values="p_alive", aggfunc="mean", observed=False)
act = pa.assign(bought=pa.x_hold > 0).pivot_table(index="freq_band", columns="gap_band", values="bought", aggfunc="mean", observed=False)
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
sns.heatmap(heat, annot=True, fmt=".2f", cmap="RdYlGn", vmin=0, vmax=1, ax=ax[0]); ax[0].set_title("Model P(alive) at 31-Dec-2025")
sns.heatmap(act, annot=True, fmt=".2f", cmap="RdYlGn", vmin=0, vmax=1, ax=ax[1]); ax[1].set_title("Actual share who bought in H1 2026")
for a_ in ax: a_.set_xlabel("weeks since last purchase"); a_.set_ylabel("repeat purchases")
plt.tight_layout(); plt.savefig(IMG / "05_p_alive_heatmap.png", dpi=120); plt.show()
dead = rfm.p_alive < 0.3
K["share_p_alive_below_30_pct"] = round(100 * dead.mean(), 1)
K["p_alive_lt30_bought_in_holdout_pct"] = round(100 * (rfm.loc[dead, "x_hold"] > 0).mean(), 1)
K["p_alive_ge70_bought_in_holdout_pct"] = round(100 * (rfm.loc[rfm.p_alive >= 0.7, "x_hold"] > 0).mean(), 1)
{k: K[k] for k in K if "alive" in k}
""")

md("""
## 7. Gamma-Gamma spend model
Transaction values z ~ Gamma(p, ν) with ν ~ Gamma(q, γ). Requires spend to be independent of frequency — checked first.
""")
code("""
gg = rfm[rfm.x > 0]
print(f"corr(frequency, mean repeat spend) = {gg[['x', 'm_x']].corr().iloc[0, 1]:.3f}  (≈0 → assumption OK)")
def gg_ll(params, x, mx):
    p, q, gam = np.exp(params)
    return -(gammaln(p * x + q) - gammaln(p * x) - gammaln(q) + q * np.log(gam)
             + (p * x - 1) * np.log(mx) + p * x * np.log(x) - (p * x + q) * np.log(x * mx + gam)).sum()
gres = minimize(gg_ll, np.log([2, 2, 10]), args=(gg.x.values, gg.m_x.values), method="Nelder-Mead",
                options={"maxiter": 8000, "xatol": 1e-8, "fatol": 1e-8})
p_, q_, gam_ = np.exp(gres.x)
print(f"p={p_:.2f}  q={q_:.2f}  γ={gam_:.2f}  → population mean spend {p_ * gam_ / (q_ - 1):.2f} AZN")
pop_mean = p_ * gam_ / (q_ - 1)
rfm["exp_spend"] = np.where(rfm.x > 0, (gam_ + rfm.m_x.fillna(0) * rfm.x) * p_ / (p_ * rfm.x + q_ - 1), pop_mean)
hold_spend = hold.groupby("customer_id").amount.mean()
chk = rfm.join(hold_spend.rename("hold_aov"), how="inner").query("x > 0")
K["gg_pop_mean_spend_azn"] = round(pop_mean, 2)
K["gg_mae_vs_holdout_aov"] = round(float((chk.exp_spend - chk.hold_aov).abs().mean()), 2)
K["raw_mx_mae_vs_holdout_aov"] = round(float((chk.m_x - chk.hold_aov).abs().mean()), 2)
print(f"holdout AOV MAE: Gamma-Gamma {K['gg_mae_vs_holdout_aov']} vs raw historical mean {K['raw_mx_mae_vs_holdout_aov']} AZN (shrinkage helps)")
""")

md("## 8. 12-month CLV (discounted, gross margin) and segments")
code("""
# expected transactions week by week over the next 52 weeks, discounted weekly
wk = np.arange(1, 53)
d_w = (1 + ANNUAL_DISC) ** (-wk / 52)
cum = np.column_stack([cond_exp(t, x, tx_, T) for t in wk])
inc = np.diff(np.column_stack([np.zeros(len(rfm)), cum]), axis=1)
rfm["exp_tx_12m"] = cum[:, -1]
rfm["clv_12m"] = MARGIN * rfm.exp_spend * (inc * d_w).sum(1)
rfm["segment"] = pd.cut(rfm.clv_12m.rank(pct=True), [0, .5, .8, .95, 1], labels=["Low (bottom 50%)", "Mid (50-80%)", "High (80-95%)", "VIP (top 5%)"])
rfm["win_back"] = (rfm.p_alive < 0.3) & (rfm.x >= 3)
seg = rfm.groupby("segment", observed=True).agg(customers=("x", "size"), avg_p_alive=("p_alive", "mean"),
        exp_orders_12m=("exp_tx_12m", "mean"), avg_clv_azn=("clv_12m", "mean"), total_clv_azn=("clv_12m", "sum"))
seg["clv_share_pct"] = 100 * seg.total_clv_azn / seg.total_clv_azn.sum()
srt = np.sort(rfm.clv_12m.values)[::-1]
K["clv_12m_total_azn"] = round(float(rfm.clv_12m.sum()))
K["clv_12m_mean_azn"] = round(float(rfm.clv_12m.mean()), 2)
K["top20_share_of_clv_pct"] = round(100 * srt[: int(.2 * len(srt))].sum() / srt.sum(), 1)
K["win_back_customers"] = int(rfm.win_back.sum())
fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
ax[0].plot(np.arange(1, len(srt) + 1) / len(srt) * 100, srt.cumsum() / srt.sum() * 100, color="#6d597a")
ax[0].plot([0, 100], [0, 100], "k:"); ax[0].axvline(20, color="grey", ls="--")
ax[0].set_xlabel("% of customers (ranked by CLV)"); ax[0].set_ylabel("% of 12-month CLV"); ax[0].set_title("CLV concentration (Lorenz)")
seg.clv_share_pct.plot.barh(ax=ax[1], color=["#adb5bd", "#90be6d", "#f9c74f", "#f94144"])
ax[1].set_xlabel("% of total 12-month CLV"); ax[1].set_title("CLV share by segment")
plt.tight_layout(); plt.savefig(IMG / "06_clv_concentration.png", dpi=120); plt.show()
seg.round(2)
""")

md("## 9. CLV : CAC by acquisition channel")
code("""
# compare customers of the same age: cohort acquired Jan–Jun 2025, lifetime value = margin on revenue to date + 12m CLV
coh = rfm.join(cust["first"]).loc[lambda d: d["first"].between("2025-01-01", "2025-06-30")].copy()
past = cal.groupby("customer_id").amount.sum()
coh["past_margin"] = MARGIN * past.reindex(coh.index)
coh["ltv"] = coh.past_margin + coh.clv_12m
ch = coh.groupby("channel").agg(customers=("x", "size"), p_alive=("p_alive", "mean"), exp_orders_12m=("exp_tx_12m", "mean"),
                                clv_12m=("clv_12m", "mean"), ltv=("ltv", "mean"))
ch["cac"] = pd.Series(CAC)
ch["ltv_to_cac"] = ch.ltv / ch.cac
ch["payback_ok"] = ch.ltv_to_cac >= 3
ch = ch.sort_values("ltv_to_cac", ascending=False)
fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
x_ = np.arange(len(ch)); w = .38
ax[0].bar(x_ - w / 2, ch.ltv, w, color=[CH_COL[c] for c in ch.index], label="LTV (margin to date + next 12m)")
ax[0].bar(x_ + w / 2, ch.cac, w, color="#333", alpha=.55, label="CAC")
ax[0].set_xticks(x_, ch.index); ax[0].set_ylabel("AZN per customer"); ax[0].legend(); ax[0].set_title("H1-2025 cohort: LTV vs CAC")
ax[1].barh(ch.index, ch.ltv_to_cac, color=[CH_COL[c] for c in ch.index]); ax[1].axvline(3, color="k", ls="--")
ax[1].set_title("LTV : CAC (target ≥ 3)"); ax[1].invert_yaxis()
plt.tight_layout(); plt.savefig(IMG / "07_channel_ltv_cac.png", dpi=120); plt.show()
for c_ in ch.index:
    K[f"ltv_cac_{c_.lower().replace(' ', '_')}"] = round(float(ch.loc[c_, "ltv_to_cac"]), 2)
    K[f"p_alive_{c_.lower().replace(' ', '_')}"] = round(float(ch.loc[c_, "p_alive"]), 3)
ch.round(2)
""")
code("""
# What-if: move 20% of the Google Ads budget to Referral (assume Referral CAC rises 30% at the margin)
budget = {"Instagram": 95_000, "Google Ads": 70_000, "Referral": 25_000, "Organic": 10_000}
def value(bud, cac_adj=None):
    cac_adj = cac_adj or {}
    return sum(bud[c] / (CAC[c] * cac_adj.get(c, 1)) * ch.loc[c, "ltv"] for c in bud)
base_v = value(budget)
shift = 0.2 * budget["Google Ads"]
new = dict(budget, **{"Google Ads": budget["Google Ads"] - shift, "Referral": budget["Referral"] + shift})
new_v = value(budget) - shift / CAC["Google Ads"] * ch.loc["Google Ads", "ltv"] + shift / (CAC["Referral"] * 1.3) * ch.loc["Referral", "ltv"]
K["whatif_shift_azn"] = int(shift)
K["whatif_ltv_gain_azn"] = round(float(new_v - base_v))
K["whatif_ltv_gain_pct"] = round(100 * (new_v / base_v - 1), 1)
print(f"Shifting {shift:,.0f} AZN Google Ads → Referral: +{new_v - base_v:,.0f} AZN cohort LTV ({K['whatif_ltv_gain_pct']:+.1f}%)")
""")

md("## 10. Findings & recommendations")
code("""
best, worst = ch.index[0], ch.index[-1]
f_rows = [
    ("Model is reliable", f"Holdout: predicted {K['holdout_pred_tx']:,} vs actual {K['holdout_actual_tx']:,} transactions ({K['holdout_total_error_pct']:+.1f}%); "
     f"per-customer MAE {K['holdout_mae_per_customer']} vs {K['naive_mae_per_customer']} for the naive run-rate ({K['naive_total_error_pct']:+.1f}% total error).",
     "Use BG/NBD forecasts instead of run-rate extrapolation in the 2026 revenue plan; refit quarterly."),
    ("Silent churn is visible", f"{K['share_p_alive_below_30_pct']}% of customers have P(alive) < 0.3; only {K['p_alive_lt30_bought_in_holdout_pct']}% of them bought in H1-2026 "
     f"vs {K['p_alive_ge70_bought_in_holdout_pct']}% of customers with P(alive) ≥ 0.7.",
     f"Exclude P(alive) < 0.3 customers from paid re-targeting audiences; run one win-back offer for the {K['win_back_customers']:,} formerly frequent buyers (x ≥ 3, P(alive) < 0.3)."),
    ("Value is concentrated", f"Top 20% of customers hold {K['top20_share_of_clv_pct']}% of the next-12-month CLV ({K['clv_12m_total_azn']:,} AZN margin in total).",
     "Give the VIP tier (top 5%) early access + free delivery; protect them before acquiring more."),
    ("Spend shrinkage helps", f"Gamma-Gamma AOV error {K['gg_mae_vs_holdout_aov']} AZN vs {K['raw_mx_mae_vs_holdout_aov']} AZN using raw historical averages.",
     "Use model-based expected spend (not last basket) when setting voucher values."),
    ("Channels differ in quality", f"LTV:CAC — {best} {ch.loc[best, 'ltv_to_cac']:.1f}×, {worst} {ch.loc[worst, 'ltv_to_cac']:.1f}×; "
     f"{ch.p_alive.idxmin()} customers have the lowest P(alive) ({ch.p_alive.min():.2f} vs {ch.p_alive.max():.2f} for {ch.p_alive.idxmax()}).",
     f"Re-allocate: moving {K['whatif_shift_azn']:,} AZN from Google Ads to Referral adds ≈ {K['whatif_ltv_gain_azn']:,} AZN cohort LTV ({K['whatif_ltv_gain_pct']:+.1f}%) even with 30% higher Referral CAC."),
]
findings = pd.DataFrame(f_rows, columns=["Finding", "Evidence", "Recommendation"])
Path("../reports").mkdir(exist_ok=True)
findings.to_csv("../reports/findings.csv", index=False)
rfm[["channel", "x", "t_x", "T", "p_alive", "exp_tx_12m", "exp_spend", "clv_12m", "segment", "win_back"]].round(3).to_csv("../reports/customer_clv_scores.csv")
json.dump(K, open("../reports/kpis.json", "w"), indent=2, default=float)
findings.style.set_properties(**{"text-align": "left", "white-space": "pre-wrap"}).hide(axis="index")
""")
code("pd.Series(K)")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).parent / "notebooks" / "probabilistic_clv_bgnbd.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out)
