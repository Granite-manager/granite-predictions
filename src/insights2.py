"""Business facts behind the model (December 2026 round): what separates won from lost deals still open on day 3, win rates by
channel and age, accuracy by how much a store logs, sales the CRM does not show. The output holds business numbers: keep it in
reports/private/ (git-ignored), never in this public repo.

  DEC=openai uv run python src/insights2.py > reports/private/insights2.txt"""
import sys; sys.path.insert(0, "src")
from lab_stack import *
pd.set_option("display.width", 220)

SN = data("fixed", True)
S = SN[SN.off_h == 72].copy()
base = S.groupby(S.company_id.astype(str) + "|" + S.lead_source.astype(str)).label.transform("mean")
print("deals still open on day 3:", len(S), "win", S.label.mean().round(3))


def row(name, mask):
    a, b = S[mask], S[~mask]
    if len(a) < 25:
        return
    d = (a.label - base[a.index]).values
    rng = np.random.default_rng(0)
    lo, hi = np.percentile([d[rng.integers(0, len(d), len(d))].mean() for _ in range(500)], [5, 95])
    print(f"{name:45s} n={len(a):5d} win={a.label.mean():.2f} vs {b.label.mean():.2f} | against same store and channel {d.mean():+.2f} [{lo:+.2f},{hi:+.2f}]")


for c in DEC_FEATS:
    if "readiness" not in c and "will_buy" not in c:
        row("answer over 0.6: " + c[2:], S[c] > .6)
row("returning buyer (invoice over 90 days before)", S.h_inv_n > 0)
row("quote by day 3", S.n_quote > 0)
row("customer wrote or called by day 3", S.n_in > 0)
row("store reached out by day 3", S.n_out > 0)
row("project size known", S.lead_project_size.notna())
row("5+ leads entered within 10 minutes", S.l_burst_10m >= 5)
A = SN[SN.off_h == 1]
print("\nwin rate by store and channel"); print(A.groupby(["company_id", "lead_source"], observed=True).label.agg(["mean", "size"]).query("size>=40").round(2).unstack().to_string())
print("\nheard from"); print(A.groupby("lead_referral_source", observed=True).label.agg(["mean", "size"]).query("size>=60").round(2).T.to_string())
print("\nwin chance of a deal still open at day:", SN.groupby("off_h").label.mean().round(3).rename(lambda h: h // 24).to_dict())

R = blend(["lgbm_slow_em", "extratrees", "catboost"]).query("fold != 'hold'").merge(SN, on="sid")
kinds = (R[["n_quote", "n_in", "n_note", "n_out", "stage_n_changes", "n_activity_created"]] > 0).sum(axis=1)
R["logged"] = np.where(kinds >= 2, "2+ kinds", "0-1 kinds")
w = R.groupby(["company_id", "logged"], observed=True).apply(lambda g: pd.Series(dict(auc=auc(g, g.p), w=g.w.sum()))).reset_index().dropna()
print("\nAUC by kinds of activity logged"); print(w.pivot(index="company_id", columns="logged", values="auc").round(3).to_string())
print("within-store average", w.groupby("logged").apply(lambda g: round(np.average(g.auc, weights=g.w), 3)).to_dict())

D, P = pd.read_parquet("data/out/deals_raw.parquet"), pd.read_parquet("data/out/sold_at.parquet")
z = D[~D.instant].merge(P, left_on="id", right_on="deal_id")
z = z[z.sold_at.notna() & z.label_kind.isin(["lost", "stale_open"]) & ~z.recorded_late]
print("\nmarked lost or left open, but sold:", len(z)); print(z.groupby(["company_id", "label_kind"]).size().unstack().fillna(0).astype(int).to_string())
