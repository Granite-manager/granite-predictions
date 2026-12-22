"""Experiment bench for the December 2026 round.

  data(labels, truncate)   snapshots + feats2; labels "orig" (CRM status) or "fixed" (a later invoice, sale row or template /
                           install booking makes the deal won); truncate drops snapshots taken after that proof of sale
  score(...)               dev = train before 2026-01-01, test Jan-Mar 2026 (used to choose); hold = train before 2026-04-01,
                           test from 2026-04-01 (reported); paired bootstrap over deals for differences
Run a config by name: uv run python src/lab.py NAME [NAME...]; results go to data/out/lab/NAME.{json,parquet}"""
import json, os, pickle, sys
sys.path.insert(0, "src")
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score, log_loss
import common
from common import load, prepare, HIGH_CARD, LOW_CARD

OUT = "data/out/lab"
os.makedirs(OUT, exist_ok=True)
THREADS = int(os.environ.get("THREADS", 3))
cfg = pickle.load(open("data/out/final_lean.pkl", "rb"))
P0 = dict(cfg["params"], num_threads=THREADS)
R0 = cfg["rounds"]
# act_overdue uses deadlines, which reps move later (field_changes): it sees the future
LEAN = [f for f in cfg["feats"] if f != "act_overdue" and not f.startswith("name_")]
SERVING = ["lead_source", "rep_prior_n", "age_days", "stage_max_ord", "lead_referral_source", "rep_prior_wr",
           "rep_open_load", "lead_project_size", "n_quote", "lead_month", "cust_age_days_at_deal", "note_len_sum",
           "lead_hour", "stage_days_in", "cust_prior_won", "company_id"]
F2_CAT = ["l_kind"]
F2_HIGH = ["l_created_by"]
for c in F2_HIGH:
    if c not in HIGH_CARD:
        HIGH_CARD.append(c)
DEV_FROM, HOLD_FROM = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-04-01")


def data(labels="fixed", truncate=True, snaps=None, feats2="data/out/feats2.parquet"):
    SN = load(strict=True)
    F2 = pd.read_parquet(feats2)
    SN = SN.merge(F2, on="sid", how="left")
    for c in F2_CAT:
        SN[c] = SN[c].astype(str).replace({"nan": np.nan, "None": np.nan}).astype("category")
    for c in F2_HIGH:
        SN[c] = SN[c].astype(str).replace({"nan": np.nan, "None": np.nan})
    dec = os.environ.get("DEC")  # "openai", "gemini" or "openai,gemini": answers of the decision models (src/decide.py)
    for d in dec.split(",") if dec else []:
        A = pd.read_parquet(f"data/out/decisions/{d}.parquet")
        A = A[A.set == ("live" if "live" in feats2 else "eval")]
        A = A[["sid"] + [c for c in A if c.startswith("d_")]]
        SN = SN.merge(A.rename(columns={c: f"{c}_{d}" for c in A if c != "sid"}), on="sid", how="left")
    S = pd.read_parquet("data/out/sold_at.parquet").set_index("deal_id")
    SN["sold_at"] = SN.deal_id.map(S.sold_at)
    if truncate:
        SN = SN[~SN.deal_id.map(S.recorded_late).fillna(False).astype(bool)].reset_index(drop=True)
    SN["y_orig"] = SN.label
    SN["y_fixed"] = np.where(SN.sold_at.notna(), 1, SN.label)
    SN["label"] = SN["y_" + labels]
    if truncate:
        SN = SN[~(SN.sold_at <= SN.t)].reset_index(drop=True)
        SN["w"] = 1.0 / SN.groupby("deal_id").deal_id.transform("size")
    return SN


F2 = [c for c in pd.read_parquet("data/out/feats2.parquet").columns if c != "sid"] if os.path.exists("data/out/feats2.parquet") else []


def fit(tr, va, feats, params=None, rounds=None, seeds=3):
    Xtr, Xva = prepare(tr, va, feats)
    p = np.zeros(len(va)); ms = []
    for s in range(seeds):
        m = lgb.train(dict(P0, seed=s, bagging_seed=s, feature_fraction_seed=s, **(params or {})), lgb.Dataset(Xtr, tr.label, weight=tr.w), num_boost_round=rounds or R0)
        p += m.predict(Xva) / seeds; ms.append(m)
    return p, ms, Xva


def auc(va, p, y="label"):
    return roc_auc_score(va[y], p, sample_weight=va.w) if va[y].nunique() > 1 else np.nan


def split(SN, a, b=None):
    te = SN[(SN.created_at >= a) & ((SN.created_at < b) if b is not None else True)]
    return SN[SN.created_at < a], te


def paired(va, pa, pb, n=300, y="label"):
    """5-95% range of AUC(pb) - AUC(pa), resampling deals."""
    ids, inv = np.unique(va.deal_id.values, return_inverse=True)
    yy, w0 = va[y].values, va.w.values
    rng = np.random.default_rng(0); d = []
    for _ in range(n):
        w = w0 * np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))[inv]
        k = w > 0
        d.append(roc_auc_score(yy[k], pb[k], sample_weight=w[k]) - roc_auc_score(yy[k], pa[k], sample_weight=w[k]))
    return np.percentile(d, [5, 50, 95])


def asof_train(SN, T):
    """What a retrain at time T could know: closed before T, or open for more than 120 days at T (counted as lost)."""
    D = pd.read_parquet("data/out/deals_raw.parquet").set_index("id")
    end = SN.deal_id.map(D.close_t)
    won_t = pd.concat([end.where(SN.y_orig == 1), SN.sold_at], axis=1).min(axis=1)
    lost_t = end.where(SN.deal_id.map(D.label_kind) == "lost")
    age = (T - SN.created_at).dt.days
    y = np.where(won_t < T, 1, np.where((lost_t < T) | (age > 120), 0, -1))
    tr = SN.assign(label=y)[(y >= 0) & (SN.created_at < T) & (SN.t < T)]
    return tr.assign(w=1.0 / tr.groupby("deal_id").deal_id.transform("size"))


ORIGINS = pd.date_range("2026-01-01", "2026-08-01", freq="MS")


def rolling(SN, fitter, origins=ORIGINS):
    """Retrain at each month start, score the deals created that month. Returns the scored rows with p and origin."""
    out = []
    for T in origins:
        tr, te = asof_train(SN, T), SN[(SN.created_at >= T) & (SN.created_at < T + pd.offsets.MonthBegin(1))]
        out.append(te.assign(p=fitter(tr, te), origin=T))
    return pd.concat(out)


def by_month(R):
    """AUC inside each month, averaged with deal weights (months have different base rates and models)."""
    g = R.groupby("origin").apply(lambda x: pd.Series(dict(auc=auc(x, x.p), w=x.w.sum())))
    return float(np.average(g.auc, weights=g.w)), g.auc.round(3).tolist()


CONFIGS = {
    # name: (labels, truncate, features)
    "serving_orig": ("orig", False, SERVING),
    "lean_orig": ("orig", False, LEAN),
    "lean_trunc": ("orig", True, LEAN),
    "lean_fixed": ("fixed", True, LEAN),
    "serving_fixed": ("fixed", True, SERVING),
    "f2_fixed": ("fixed", True, LEAN + F2),
    "serving_f2_fixed": ("fixed", True, SERVING + F2),
}
for g, pre in {"hist": "h_", "person": "p_", "record": "l_", "form": "r_", "files": "f_", "tasks": "a_"}.items():
    CONFIGS[f"lean+{g}"] = ("fixed", True, LEAN + [c for c in F2 if c.startswith(pre)])
    CONFIGS[f"f2-{g}"] = ("fixed", True, LEAN + [c for c in F2 if not c.startswith(pre)])


def run(name):
    labels, trunc, feats = CONFIGS[name]
    SN = data(labels, trunc)
    feats = [f for f in feats if f in SN.columns]
    res = dict(name=name, n_feats=len(feats))
    for tag, (tr, va) in dict(dev=split(SN, DEV_FROM, HOLD_FROM), hold=split(SN, HOLD_FROM)).items():
        p, _, _ = fit(tr, va, feats)
        res[tag] = auc(va, p)
        res[tag + "_ll"] = log_loss(va.label, np.clip(p, 1e-4, 1 - 1e-4), sample_weight=va.w)
        res[tag + "_deals"] = int(va.deal_id.nunique())
        va.assign(p=p)[["sid", "deal_id", "company_id", "off_h", "label", "y_orig", "w", "p"]].to_parquet(f"{OUT}/{name}_{tag}.parquet")
    R = rolling(SN, lambda tr, te: fit(tr, te, feats, seeds=2)[0])
    res["roll"], res["roll_months"] = by_month(R)
    res["roll_pooled"] = auc(R, R.p)
    R[["sid", "deal_id", "company_id", "off_h", "label", "y_orig", "w", "p", "origin"]].to_parquet(f"{OUT}/{name}_roll.parquet")
    json.dump(res, open(f"{OUT}/{name}.json", "w"))
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        run(n)
