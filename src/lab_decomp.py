"""Where the gain comes from: the same cleaned test rows, one change at a time. Saved as data/out/lab/m_NAME.parquet, so
lab_stack.py can compare them.   uv run python src/lab_decomp.py A_raw_serving | B_clean_serving | C_clean_allfeats"""
import sys; sys.path.insert(0, "src")
from lab_stack import *

SN, RAW = data("fixed", True), data("orig", False)
RAW["sold_at"] = pd.NaT  # the raw pool must not learn from invoices


def folds_from(pool, fitf):
    out = []
    for T in list(ORIGINS) + [None]:
        if T is None:
            tr, te = pool[pool.created_at < HOLD_FROM], SN[SN.created_at >= HOLD_FROM]
        else:
            tr, te = asof_train(pool, T), SN[(SN.created_at >= T) & (SN.created_at < T + pd.offsets.MonthBegin(1))]
        out.append(pd.DataFrame(dict(sid=te.sid.values, fold="hold" if T is None else str(T.date()), p=fitf(tr, te))))
    return pd.concat(out)


STEPS = {
    "A_raw_serving": (RAW, lambda a, b: fit(a, b, SERVING)[0]),     # production recipe: CRM labels, 16 features
    "B_clean_serving": (SN, lambda a, b: fit(a, b, SERVING)[0]),    # + repaired labels
    "C_clean_allfeats": (SN, lambda a, b: lgbm(a, b)),              # + all features
}
for name in sys.argv[1:]:
    P = folds_from(*STEPS[name])
    P.to_parquet(f"{OUT}/m_{name}.parquet")
    print(name, summarize(P, SN), flush=True)
