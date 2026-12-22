"""Prospective test: the production model's own first prediction for each open deal (deal_predictions, from 2026-11-28) against a
model trained only on what was known on 2026-11-28, scored at the same moments. None of these deals was used to choose anything.
  step 1: uv run python src/live_test.py pairs   ->  data/out/live_pairs.parquet
  step 2: PAIRS=... SNAPS_OUT=... src/snaps.py and src/feats2.py on those moments
  step 3: uv run python src/live_test.py score"""
import sys; sys.path.insert(0, "src")
import os, numpy as np, pandas as pd
T0 = pd.Timestamp("2026-11-28")
r = lambda k: pd.read_parquet(f"data/raw/{k}.parquet")

if sys.argv[1] == "pairs":
    P = r("deal_predictions")
    P = P[(P.has_error == 0) & P.probability.notna() & ~P.company_id.isin([0, 5])].sort_values("created_at")
    D = pd.read_parquet("data/out/deals_raw.parquet").set_index("id")
    P = P[P.deal_id.isin(D.index)]
    P = P[P.created_at < P.deal_id.map(D.end_t)]
    f = P.groupby("deal_id").first().reset_index()[["deal_id", "created_at", "probability", "company_id"]]
    f.rename(columns={"created_at": "t", "probability": "p_prod"}).to_parquet("data/out/live_pairs.parquet")
    print("live deals", len(f))
    sys.exit()

os.environ["EVAL_MAX_CREATED"] = "2026-12-31"
from lab_stack import *
orig = pd.read_parquet
use = lambda s: setattr(common.pd, "read_parquet", lambda p, *a, **k: orig(p.replace("out/snaps.parquet", f"out/{s}.parquet") if isinstance(p, str) else p, *a, **k))
import common as _c
_load = _c.load


def load_all(**k):
    """load() keeps only labelled deals; the live test also needs the ones still open (outcome: not won yet)."""
    D = orig("data/out/deals_raw.parquet")
    lab = D.set_index("id").label_kind
    def rp(p, *a, **kk):
        x = orig(p, *a, **kk)
        if isinstance(p, str) and p.endswith("live_snaps.parquet"):
            x["label"] = (x.label_kind == "won").astype(int)
        return x
    common.pd.read_parquet = lambda p, *a, **kk: rp(p.replace("out/snaps.parquet", "out/live_snaps.parquet") if isinstance(p, str) else p, *a, **kk)
    out = data("fixed", False, feats2="data/out/live_feats2.parquet")
    common.pd.read_parquet = orig
    return out


TR = data("fixed", True)
LV = load_all()
pairs = orig("data/out/live_pairs.parquet").set_index("deal_id")
LV["p_prod"] = LV.deal_id.map(pairs.p_prod)
S = orig("data/out/sold_at.parquet").set_index("deal_id")
LV["y_crm"] = LV.y_orig
LV = LV[~(LV.sold_at <= LV.t) & ~LV.deal_id.map(S.recorded_late).fillna(False).astype(bool)].reset_index(drop=True)
LV["w"] = 1.0
tr, cen = asof_train(TR, T0), censored(TR, T0)
print("train deals", tr.deal_id.nunique(), "censored", cen.deal_id.nunique(), "| live deals", len(LV), "won (CRM)", int(LV.y_crm.sum()), "won (CRM or invoice)", int(LV.label.sum()))
preds = {n: MODELS[n](tr, LV, cen if n.endswith("_em") else None) for n in ["lgbm_slow_em", "extratrees", "catboost"]}
LV["p_new"] = 1 / (1 + np.exp(-np.mean([lg(v) for v in preds.values()], axis=0)))
LV["age_d"] = (LV.t - LV.created_at).dt.total_seconds() / 86400
LV[["deal_id", "company_id", "t", "age_d", "label", "y_crm", "p_prod", "p_new"]].to_parquet(f"data/out/live_scored{SFX}.parquet")


def line(g, y="y_crm"):
    if g[y].nunique() < 2: return None
    a, b = roc_auc_score(g[y], g.p_prod), roc_auc_score(g[y], g.p_new)
    return dict(deals=len(g), won=int(g[y].sum()), prod=round(a, 3), new=round(b, 3))


print("ALL, CRM outcome:", line(LV), "gain 5/50/95%", paired(LV, LV.p_prod.values, LV.p_new.values, y="y_crm").round(3))
print("ALL, CRM or invoice:", line(LV, "label"))
for n, v in preds.items():
    print("  single", n, round(roc_auc_score(LV.y_crm, v), 3))
print("fresh deals only (under 7 days at the prediction):", line(LV[LV.age_d < 7]), " older:", line(LV[LV.age_d >= 7]))
for c, g in LV.groupby(LV.company_id.astype(str)):
    print("  store", c, line(g))
for nm in ["p_prod", "p_new"]:
    o = LV.sort_values(nm, ascending=False)
    print(nm, "wins caught in the top 10% / 20% / 30% of deals:", [round(o.y_crm.head(int(len(o) * k)).sum() / o.y_crm.sum(), 2) for k in (.1, .2, .3)])
