"""Compare model scores between two data pulls (e.g. 2026-11-27 vs 2026-12-04) with fixed model configurations.

  OLD_ROOT=data/v1_2026-11-27/out uv run python src/refresh_compare.py > data/out/refresh_compare.log

Scenarios: the old pull and the new pull on the original evaluation window (deals created up to 2026-07-24), and the
new pull on the window the extra week allows (deals at least 120 days old at the new cutoff). Models: the 16-feature
serving model and the 116-feature lean model, both with the tuned parameters in final_lean.pkl.
Also: a later time split (train before 2026-06-15) and a learning curve over the share of training deals."""
import os, sys, json, pickle; sys.path.insert(0, "src")
import common
from common import *

OLD_ROOT = os.environ.get("OLD_ROOT", "data/v1_2026-11-27/out")
NEW_CUTOFF = pd.Timestamp(os.environ.get("CUTOFF", "2026-12-04T23:59:59"))
NEW_EVAL_MAX = (NEW_CUTOFF - pd.Timedelta(days=120)).normalize()
SERVING = ["lead_source", "rep_prior_n", "age_days", "stage_max_ord", "lead_referral_source", "rep_prior_wr",
           "rep_open_load", "lead_project_size", "n_quote", "lead_month", "cust_age_days_at_deal", "note_len_sum",
           "lead_hour", "stage_days_in", "cust_prior_won", "company_id"]
cfg = pickle.load(open("data/out/final_lean.pkl", "rb"))
PARAMS_T, ROUNDS = dict(cfg["params"], num_threads=12), cfg["rounds"]
LEAN = cfg["feats"]
_orig_read = pd.read_parquet


def use_root(root):
    pd.read_parquet = lambda p, *a, **k: _orig_read(p.replace("data/out/", root.rstrip("/") + "/", 1) if isinstance(p, str) else p, *a, **k)


def load_at(root, eval_max):
    use_root(root)
    common.EVAL_MAX_CREATED = eval_max
    SN = load(strict=True)
    pd.read_parquet = _orig_read
    return SN


def boot_auc(va, p, n=200):
    ids = va.deal_id.values; uniq = np.unique(ids)
    pos = pd.Series(np.arange(len(va))).groupby(ids).apply(np.array)
    rng = np.random.default_rng(0); out = []
    y, w = va.label.values, va.w.values
    for _ in range(n):
        idx = np.concatenate(pos.loc[rng.choice(uniq, len(uniq))].values)
        if len(np.unique(y[idx])) == 2:
            out.append(roc_auc_score(y[idx], p[idx], sample_weight=w[idx]))
    return np.percentile(out, [5, 95])


def split_eval(SN, feats, train_before, test_from, boot=False):
    tr, va = SN[SN.created_at < train_before], SN[SN.created_at >= test_from]
    p, _, _ = fit_predict(tr, va, feats, ROUNDS, PARAMS_T)
    r = dict(auc=roc_auc_score(va.label, p, sample_weight=va.w),
             ll=log_loss(va.label, np.clip(p, 1e-4, 1 - 1e-4), sample_weight=va.w),
             train_deals=tr.deal_id.nunique(), test_deals=va.deal_id.nunique(),
             test_win=float(np.average(va.label, weights=va.w)))
    if boot:
        r["auc_lo"], r["auc_hi"] = boot_auc(va.reset_index(drop=True), p)
    return r, va.assign(p=p)


def summary(SN):
    dl = SN.groupby("deal_id").agg(label=("label", "first"), company_id=("company_id", "first"), created=("created_at", "first"))
    return dict(deals=len(dl), snapshots=len(SN), won=int(dl.label.sum()), win_rate=round(dl.label.mean(), 4),
                max_created=str(dl.created.max().date()))


print("new window: deals created up to", NEW_EVAL_MAX.date())
data = {
    "old pull, window to 07-24": load_at(OLD_ROOT, pd.Timestamp("2026-07-24")),
    "new pull, window to 07-24": load_at("data/out", pd.Timestamp("2026-07-24")),
    f"new pull, window to {NEW_EVAL_MAX.date()}": load_at("data/out", NEW_EVAL_MAX),
}
results = []
for name, SN in data.items():
    s = summary(SN)
    print(f"\n=== {name}: {s}")
    print(SN.groupby("company_id", observed=True).deal_id.nunique().rename("deals").to_frame().T.to_string())
    for mname, feats in [("serving16", SERVING), ("lean116", LEAN)]:
        feats = [f for f in feats if f in SN.columns]
        ho, va = split_eval(SN, feats, HOLDOUT_FROM, HOLDOUT_FROM, boot=True)
        late, _ = split_eval(SN, feats, pd.Timestamp("2026-06-15"), pd.Timestamp("2026-06-15"))
        cv = cv_score(SN, feats, seeds=(0, 1), rounds=ROUNDS, params=PARAMS_T)
        row = dict(data=name, model=mname, **{f"data_{k}": v for k, v in s.items()},
                   ho_auc=ho["auc"], ho_lo=ho["auc_lo"], ho_hi=ho["auc_hi"], ho_ll=ho["ll"], ho_train_deals=ho["train_deals"],
                   ho_test_deals=ho["test_deals"], late_auc=late["auc"], late_train_deals=late["train_deals"],
                   late_test_deals=late["test_deals"], cv_auc=cv["auc"], cv_sd=cv["auc_sd"], cv_ll=cv["ll"])
        results.append(row)
        print(mname, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k.startswith(("ho_", "late_", "cv_"))}))
        byco = va.groupby("company_id", observed=True).apply(
            lambda g: pd.Series(dict(deals=g.deal_id.nunique(), auc=roc_auc_score(g.label, g.p, sample_weight=g.w) if g.label.nunique() > 1 else np.nan)))
        print("  holdout AUC by company:", byco.round(3).to_dict(orient="index"))

# label changes between pulls for the same deals
old_d = data["old pull, window to 07-24"].groupby("deal_id").label.first()
new_d = data["new pull, window to 07-24"].groupby("deal_id").label.first()
both = old_d.index.intersection(new_d.index)
flips = pd.crosstab(old_d[both].rename("old"), new_d[both].rename("new"))
print("\nlabel changes on deals in both pulls (window to 07-24):\n", flips.to_string())
print("deals only in old:", len(old_d.index.difference(new_d.index)), " only in new:", len(new_d.index.difference(old_d.index)))

# learning curve on the new pull: share of training deals (before HOLDOUT_FROM), same holdout
SN = data[f"new pull, window to {NEW_EVAL_MAX.date()}"]
tr_all, va = SN[SN.created_at < HOLDOUT_FROM], SN[SN.created_at >= HOLDOUT_FROM]
deals = tr_all.deal_id.unique()
lc = []
for frac in [0.25, 0.4, 0.55, 0.7, 0.85, 1.0]:
    for mname, feats in [("serving16", SERVING), ("lean116", LEAN)]:
        aucs = []
        for seed in range(3 if frac < 1 else 1):
            keep = np.random.default_rng(seed).choice(deals, int(len(deals) * frac), replace=False)
            tr = tr_all[tr_all.deal_id.isin(keep)]
            p, _, _ = fit_predict(tr, va, feats, ROUNDS, PARAMS_T)
            aucs.append(roc_auc_score(va.label, p, sample_weight=va.w))
        lc.append(dict(model=mname, frac=frac, train_deals=int(len(deals) * frac), auc=float(np.mean(aucs))))
        print("learning curve", lc[-1])
pd.DataFrame(results).to_csv("data/out/refresh_compare.csv", index=False)
pd.DataFrame(lc).to_csv("data/out/refresh_learning_curve.csv", index=False)
