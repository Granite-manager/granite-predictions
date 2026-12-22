"""Model families on the same folds: the 8 monthly retrains (as-of labels) and the fixed holdout. Predictions are cached in
data/out/lab/m_NAME.parquet (sid, fold, p) for stacking.   uv run python src/lab_models.py NAME [NAME...]"""
import sys; sys.path.insert(0, "src")
from lab import *
from common import prepare

REP = ["user_id"] + [f for f in LEAN + F2 if f.startswith(("rep_", "r_rep"))]
SETS = {
    "all": LEAN + F2,
    "norep": [f for f in LEAN + F2 if f not in REP],
    "small": [f for f in SERVING + F2 if f not in REP],
    # chosen by hand for meaning, not by score: how the lead came, what was asked, contact, quote, stage, history, store form
    "core": ["company_id", "age_days", "lead_source", "lead_referral_source", "lead_form_name", "lead_project_size", "lead_remodal_type",
             "lead_details_len", "lead_has_message", "lead_month", "l_kind", "l_local_hour", "l_open_hours", "l_burst_10m", "l_leads_7d_rel",
             "cust_age_days_at_deal", "cust_prior_won", "h_inv_n", "h_inv_ago_d", "h_quotes_before", "p_deals_same", "p_lost_before",
             "n_quote", "n_quote_sent", "first_quote_h", "stage_now", "stage_max_ord", "stage_days_in", "stage_n_changes", "n_in", "n_out",
             "last_in_ago_d", "last_any_ago_d", "call_talk_max", "call_answered", "sms_in_len_sum", "n_note", "note_len_sum", "a_visit",
             "a_estimate", "a_lostish", "a_last_ago_d", "f_cust_files", "f_visits", "r_co90_wr", "r_cosrc180_wr"],
}
SET = os.environ.get("FEATSET", "all")
DEC = os.environ.get("DEC", "")
DEC_FEATS = [f"d_{k}_{d}" for d in DEC.split(",") if d for k in
             (["will_buy", "engaged", "went_silent", "wants_visit", "has_measurements", "chose_material", "asked_price", "got_quote", "price_problem",
               "comparing", "soon", "later", "bad_fit", "said_no", "agreed_to_buy", "is_pro", "readiness"])]
FEATS = SETS[SET] + DEC_FEATS
SFX = ("" if SET == "all" else "@" + SET) + ("" if not DEC else "+" + DEC.replace(",", "&"))
FOLDS = [str(t.date()) for t in ORIGINS] + ["hold"]


def folds(SN, train_pool=None):
    """Yields (fold, train, test). train_pool: another snapshot grid to train on (the test grid never changes)."""
    TR = SN if train_pool is None else train_pool
    for T in ORIGINS:
        yield str(T.date()), T, asof_train(TR, T), SN[(SN.created_at >= T) & (SN.created_at < T + pd.offsets.MonthBegin(1))]
    yield "hold", None, TR[TR.created_at < HOLD_FROM], SN[SN.created_at >= HOLD_FROM]


def censored(SN, T):
    """Deals still open and younger than 120 days at T, with the snapshots a retrain at T would have."""
    known = asof_train(SN, T).deal_id.unique()
    c = SN[(SN.created_at < T) & (SN.t < T) & ~SN.deal_id.isin(known)]
    return c.assign(w=1.0 / c.groupby("deal_id").deal_id.transform("size"))


def lgbm(tr, te, feats=FEATS, params=None, rounds=None, seeds=3):
    return fit(tr, te, [f for f in feats if f in tr.columns], params, rounds, seeds)[0]


def lgbm_em(tr, te, cen, feats=FEATS, iters=2, **k):
    """Censored deals enter with the model's own win chance at their latest snapshot as a soft label."""
    if cen is None or not len(cen):
        return lgbm(tr, te, feats, **k)
    last = cen.sort_values("t").groupby("deal_id").tail(1)
    full = tr
    for _ in range(iters):
        q = pd.Series(lgbm(full, last, feats, seeds=1), index=last.deal_id.values)
        s = cen.deal_id.map(q).values
        full = pd.concat([tr, cen.assign(label=1, w=cen.w * s), cen.assign(label=0, w=cen.w * (1 - s))], ignore_index=True)
    return lgbm(full, te, feats, **k)


def as_numeric(tr, te, feats):
    """Target-encoded high-cardinality fields, one-hot low-cardinality, standard scaling: for linear models."""
    from sklearn.preprocessing import StandardScaler
    A, B = prepare(tr, te, [f for f in feats if f in tr.columns])
    cat = [c for c in A if str(A[c].dtype) in ("category", "object")]
    X = pd.concat([A, B], keys=[0, 1])
    X = pd.get_dummies(X, columns=cat, dummy_na=True, dtype=float)
    X = X.loc[:, X.loc[0].sum().abs() > 0]
    num = [c for c in X if X[c].nunique() > 2]
    X[num] = np.sign(X[num]) * np.log1p(X[num].abs())
    for c in [c for c in num if X[c].isna().any()]:
        X[c + "_na"] = X[c].isna().astype(float)
        X[c] = X[c].fillna(X.loc[0][c].median() if X.loc[0][c].notna().any() else 0)
    X = X.astype(float).fillna(0)
    sc = StandardScaler().fit(X.loc[0])
    return np.clip(sc.transform(X.loc[0]), -6, 6), np.clip(sc.transform(X.loc[1]), -6, 6)


def logit(tr, te, C=0.01):
    from sklearn.linear_model import LogisticRegression
    A, B = as_numeric(tr, te, FEATS)
    return LogisticRegression(C=C, max_iter=500).fit(A, tr.label, sample_weight=tr.w).predict_proba(B)[:, 1]


def extratrees(tr, te):
    from sklearn.ensemble import ExtraTreesClassifier
    A, B = as_numeric(tr, te, FEATS)
    m = ExtraTreesClassifier(600, min_samples_leaf=8, max_features=0.25, n_jobs=THREADS, random_state=0)
    return m.fit(A, tr.label, sample_weight=tr.w).predict_proba(B)[:, 1]


def catboost(tr, te):
    from catboost import CatBoostClassifier
    fs = [f for f in FEATS if f in tr.columns]
    A, B = tr[fs].copy(), te[fs].copy()
    cat = [c for c in fs if str(A[c].dtype) in ("category", "object") or c in HIGH_CARD]
    for c in cat:
        A[c], B[c] = (np.array([str(v) for v in x[c].astype(object)], dtype=object) for x in (A, B))
    m = CatBoostClassifier(iterations=350, learning_rate=0.05, depth=5, l2_leaf_reg=10, rsm=0.4, bootstrap_type="Bernoulli", subsample=0.7,
                           cat_features=cat, thread_count=THREADS, verbose=0, random_seed=0, allow_writing_files=False)
    return m.fit(A, tr.label, sample_weight=tr.w).predict_proba(B)[:, 1]


SLOW = dict(learning_rate=0.02, num_leaves=15, max_depth=5, min_data_in_leaf=80, feature_fraction=0.35, lambda_l2=10, bagging_fraction=0.7, bagging_freq=1)
MODELS = {
    "lgbm": lambda tr, te, cen: lgbm(tr, te),
    "lgbm_slow": lambda tr, te, cen: lgbm(tr, te, params=SLOW, rounds=350),
    "lgbm_slow_em": lambda tr, te, cen: lgbm_em(tr, te, cen, params=SLOW, rounds=350),
    "lgbm_em": lambda tr, te, cen: lgbm_em(tr, te, cen),
    "logit": lambda tr, te, cen: logit(tr, te),
    "extratrees": lambda tr, te, cen: extratrees(tr, te),
    "catboost": lambda tr, te, cen: catboost(tr, te),
    "lgbm_dense": lambda tr, te, cen: lgbm(tr, te, params=SLOW, rounds=350),
    "extratrees_dense": lambda tr, te, cen: extratrees(tr, te),
}


def export_matrices(SN, path, k=int(os.environ.get("K", 2)), seed=int(os.environ.get("SEED", 0))):
    """Fold matrices for the tabular foundation model (runs in its own environment): k random snapshots per deal, so every
    deal weighs the same without sample weights."""
    os.makedirs(path, exist_ok=True)
    for f, T, tr, te in folds(SN):
        A, B = prepare(tr, te, [c for c in FEATS if c in tr.columns])
        for c in [c for c in A if str(A[c].dtype) in ("category", "object")]:
            lv = {v: i for i, v in enumerate(pd.unique(A[c].astype(object).dropna()))}
            A[c], B[c] = A[c].astype(object).map(lv).astype(float), B[c].astype(object).map(lv).astype(float)
        keep = [c for c in A if A[c].nunique() > 1]
        pick = pd.Series(np.arange(len(tr))).groupby(tr.deal_id.values).apply(lambda s: s.sample(min(k, len(s)), random_state=seed)).values
        np.savez(f"{path}/{f}.npz", X=A[keep].astype(np.float32).values[pick], y=tr.label.values[pick], Z=B[keep].astype(np.float32).values, sid=te.sid.values)


def summarize(P, SN):
    R = P.merge(SN[["sid", "deal_id", "label", "w", "off_h", "company_id"]], on="sid")
    ro, ho = R[R.fold != "hold"].assign(origin=lambda x: x.fold), R[R.fold == "hold"]
    a, m = by_month(ro)
    return dict(hold=round(auc(ho, ho.p), 4), roll=round(a, 4), months=m)


if __name__ == "__main__":
    os.environ.setdefault("EVAL_MAX_CREATED", "2026-08-23")
    SN = data("fixed", True)
    if sys.argv[1] == "export":
        export_matrices(SN, sys.argv[2])
        sys.exit()
    for name in sys.argv[1:]:
        pool = None
        if name.endswith("_dense"):
            orig = pd.read_parquet
            common.pd.read_parquet = lambda p, *a, **k: orig(p.replace("out/snaps.parquet", "out/snaps_dense.parquet") if isinstance(p, str) else p, *a, **k)
            pool = data("fixed", True, feats2="data/out/feats2_dense.parquet")
            common.pd.read_parquet = orig
        out = []
        for f, T, tr, te in folds(SN, pool):
            cen = censored(SN, T) if T is not None and name.endswith("_em") else None
            out.append(pd.DataFrame(dict(sid=te.sid.values, fold=f, p=MODELS[name](tr, te, cen))))
        P = pd.concat(out)
        P.to_parquet(f"{OUT}/m_{name}{SFX}.parquet")
        print(name + SFX, summarize(P, SN), flush=True)
