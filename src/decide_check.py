"""Are the decision-model answers real signal? Needs DEC=openai, gemini or openai,gemini and the cached lab_models runs.

  DEC=openai uv run python src/decide_check.py zero       AUC of each answer with no training at all, on histories with text
  DEC=openai uv run python src/decide_check.py text       gain in the blend, for histories with and without text
  DEC=openai uv run python src/decide_check.py shuffle    negative control: answers permuted between rows must give nothing"""
import sys; sys.path.insert(0, "src")
from lab_stack import *

SN = data("fixed", True)
ntext = pd.read_parquet("data/out/decisions/rows.parquet").query("set == 'eval'").set_index("sid").n_text
part = sys.argv[1]
if part == "zero":
    X = SN[(SN.created_at >= DEV_FROM) & (SN.sid.map(ntext) > 0)]
    print("snapshots with text", len(X))
    for d in DEC.split(","):
        q = X[f"d_will_buy_{d}"]
        print(d, "mean will_buy / actual win rate =", round(np.average(q, weights=X.w) / np.average(X.label, weights=X.w), 2))
    for c in DEC_FEATS:
        print(f"  {c:28s} {auc(X, X[c]):.3f}")
elif part == "text":
    M3 = ["lgbm_slow_em", "extratrees", "catboost"]
    m = blend([x + SFX for x in M3]).merge(blend(M3), on=["sid", "fold"], suffixes=("", "_a"))
    m = m.merge(SN[["sid", "deal_id", "label", "w"]], on="sid")
    for has, g in m.groupby(m.sid.map(ntext) > 0):
        print("has text" if has else "no text ", round(auc(g, g.p_a), 4), "->", round(auc(g, g.p), 4), paired(g, g.p_a.values, g.p.values).round(3))
elif part == "shuffle":
    S2 = SN.copy()
    S2[DEC_FEATS] = SN[DEC_FEATS].values[np.random.default_rng(1).permutation(len(SN))]
    base = LEAN + F2
    for name, S, feats in [("no answers", SN, base), ("real answers", SN, base + DEC_FEATS), ("shuffled", S2, base + DEC_FEATS)]:
        tr, te = split(S, HOLD_FROM)
        print("holdout,", name, round(auc(te, lgbm(tr, te, feats, SLOW, 350)), 4), flush=True)
