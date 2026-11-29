"""Synthetic order log for a Baku online cosmetics store (non-contractual setting).

Each customer follows a BG/NBD purchase process (Poisson purchases while alive, dropout
after each repeat purchase) and a Gamma-Gamma spend process. Acquisition channel shifts the
behaviour so that channels differ in true lifetime value. A few realistic data-quality issues
are injected (duplicate rows, refunds, zero-value test orders, missing city).

Run:  python data/generate_data.py   ->  data/orders.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 27
rng = np.random.default_rng(SEED)

N = 9000
START = pd.Timestamp("2024-01-01")
ACQ_END = pd.Timestamp("2025-09-30")
DATA_END = pd.Timestamp("2026-06-30")

# channel: share, purchase-rate multiplier, dropout Beta(a, b), CAC is set in the notebook
CHANNELS = {
    "Instagram": (0.38, 1.10, (0.9, 3.0)),
    "Google Ads": (0.24, 0.95, (0.8, 4.0)),
    "Referral": (0.16, 1.05, (0.7, 6.5)),
    "Organic": (0.22, 0.85, (0.8, 5.0)),
}
CITIES = ["Baku", "Sumgayit", "Ganja", "Khirdalan", "Lankaran", "Mingachevir"]
CITY_P = [0.66, 0.10, 0.09, 0.07, 0.04, 0.04]

R, ALPHA = 0.85, 7.0          # purchase rate (per week) ~ Gamma(r, alpha)
P_SPEND, Q, GAMMA = 6.0, 3.8, 21.0   # Gamma-Gamma spend

names = list(CHANNELS)
shares = np.array([CHANNELS[c][0] for c in names])
cust_channel = rng.choice(names, N, p=shares / shares.sum())
acq_days = (ACQ_END - START).days
# acquisition volume grows over time (marketing scale-up)
u = rng.random(N) ** 0.8
first = START + pd.to_timedelta((u * acq_days).astype(int), unit="D")

rows = []
horizon_weeks = ((DATA_END - first).days / 7).to_numpy()
for i in range(N):
    ch = cust_channel[i]
    _, mult, (a, b) = CHANNELS[ch]
    lam = rng.gamma(R, 1 / ALPHA) * mult
    p = rng.beta(a, b)
    nu = rng.gamma(Q, 1 / GAMMA)
    city = rng.choice(CITIES, p=CITY_P)
    t, times = 0.0, [0.0]
    while True:
        t += rng.exponential(1 / lam)
        if t > horizon_weeks[i]:
            break
        times.append(t)
        if rng.random() < p:      # dropout after a repeat purchase
            break
    for k, tw in enumerate(times):
        amount = rng.gamma(P_SPEND, 1 / nu)
        if k == 0:
            amount *= 0.85          # first basket slightly smaller (welcome discount)
        rows.append((f"C{i + 1:05d}", first[i] + pd.Timedelta(days=int(tw * 7)), round(amount, 2), ch, city))

df = pd.DataFrame(rows, columns=["customer_id", "order_date", "amount_azn", "channel", "city"])
df = df[df.order_date <= DATA_END].sort_values("order_date").reset_index(drop=True)

# ---- data-quality issues -------------------------------------------------
# refunds: negative copy of ~1.2% of orders a few days later
ref = df.sample(frac=0.012, random_state=SEED).copy()
ref["amount_azn"] = -ref["amount_azn"]
ref["order_date"] = (ref["order_date"] + pd.to_timedelta(rng.integers(1, 10, len(ref)), unit="D")).clip(upper=DATA_END)
# zero-value internal test orders
test = df.sample(25, random_state=SEED + 1).copy()
test["amount_azn"] = 0.0
# exact duplicates from a double-fired webhook
dup = df.sample(frac=0.006, random_state=SEED + 2)
df = pd.concat([df, ref, test, dup], ignore_index=True)
df.loc[df.sample(frac=0.02, random_state=SEED + 3).index, "city"] = np.nan

df = df.sort_values("order_date").reset_index(drop=True)
df.insert(0, "order_id", [f"O{100000 + i}" for i in range(len(df))])
df["order_date"] = df["order_date"].dt.strftime("%Y-%m-%d")

out = Path(__file__).parent / "orders.csv"
df.to_csv(out, index=False)
print(f"wrote {out}: {len(df):,} rows, {df.customer_id.nunique():,} customers")
