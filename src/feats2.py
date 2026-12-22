"""Second feature set (December 2026): purchase history from invoices, repeat contacts across records and stores, rep and
company form over the last 90 days, attachments, task kinds, entry bursts. Everything uses only rows dated before the snapshot.

  SNAPS_OUT=data/out/snaps.parquet FEATS2_OUT=data/out/feats2.parquet uv run python src/feats2.py

Also writes data/out/sold_at.parquet: the first proof of a sale (invoice, template / install booking, deposit task) for a
deal, used to repair labels and to drop snapshots taken after the customer had already bought."""
import os, re
import numpy as np, pandas as pd

SN_PATH = os.environ.get("SNAPS_OUT", "data/out/snaps.parquet")
OUT = os.environ.get("FEATS2_OUT", "data/out/feats2.parquet")
r = lambda k: pd.read_parquet(f"data/raw/{k}.parquet")
DAY = pd.Timedelta(days=1)
D = pd.read_parquet("data/out/deals_raw.parquet")
SN = pd.read_parquet(SN_PATH, columns=["sid", "deal_id", "t", "created_at", "company_id", "user_id", "lead_source"])
SN["customer_id"] = SN.deal_id.map(D.set_index("id").customer_id)
F = pd.DataFrame(index=SN.sid)
C = r("customers").set_index("id")


def days(a, b):
    return (a - b).dt.total_seconds() / 86400


# ------------------------------------------------------------ proof of sale
M = pd.read_parquet("data/out/invoice_match.parquet")
d0 = D[["id", "customer_id", "company_id", "created_at", "close_t", "label_kind"]]
iv = d0.merge(M[["customer_id", "inv_t", "total"]], on="customer_id")
iv = iv[(iv.inv_t > iv.created_at - DAY) & (iv.inv_t < iv.created_at + 270 * DAY) & ~(iv.total < 250)]
inv_first = iv.groupby("id").inv_t.min()
cal = r("calendars").set_index("id").name
ev = r("events")
ev = ev[ev.customer_id.notna() & ev.deleted_date.isna() & ev.calendar_id.map(cal).isin(["Templates", "Installations", "Fabrication"])]
ap = d0.merge(ev[["customer_id", "created_date"]], on="customer_id")
ap = ap[(ap.created_date > ap.created_at - DAY) & (ap.created_date < ap.created_at + 270 * DAY)]
app_first = ap.groupby("id").created_date.min()
a = r("activities")
a = a[a.deleted_at.isna()]
SOLD_TASK = re.compile(r"deposit|finalize invoice|\btemplate|\binstall|final payment|sold\b", re.I)
sold_task = a[a.name.fillna("").str.contains(SOLD_TASK)].groupby("deal_id").created_at.min()
sl = r("sales")
sale_row = sl[sl.cancelled_date.isna() & ~sl.status.astype(str).str.contains("cancel", case=False)].groupby("deal_id").sale_date.min()
P = pd.DataFrame(dict(inv=inv_first, appt=app_first, task=sold_task, sale=sale_row)).reindex(D.id)
P["sold_at"] = P[["inv", "appt", "sale"]].min(axis=1)          # hard proof
P["sold_hint"] = P[["inv", "appt", "sale", "task"]].min(axis=1)  # includes task names
P.index.name = "deal_id"
P.reset_index().to_parquet("data/out/sold_at.parquet")

# an invoice 1-90 days BEFORE the deal: mostly the same sale typed into the CRM later (one store did this in its first weeks)
rb = d0.merge(M[["customer_id", "inv_t"]], on="customer_id")
rb = rb[(rb.inv_t < rb.created_at - DAY) & (rb.inv_t > rb.created_at - 90 * DAY)]
P2 = pd.read_parquet("data/out/sold_at.parquet")
P2["recorded_late"] = P2.deal_id.isin(rb.id)
P2.to_parquet("data/out/sold_at.parquet")

# ------------------------------------------------------------ purchases before the deal (over 90 days: a returning customer)
x = SN[["sid", "customer_id", "created_at"]].merge(M[["customer_id", "inv_t", "total"]], on="customer_id")
x = x[x.inv_t < x.created_at - 90 * DAY]
g = x.groupby("sid")
F["h_inv_n"] = g.size().reindex(F.index).fillna(0)
F["h_inv_total"] = g.total.sum().reindex(F.index).fillna(0)
F["h_inv_ago_d"] = days(g.created_at.first(), g.inv_t.max())

# ------------------------------------------------------------ same person under other records: phone / e-mail across deals and stores
ph = pd.concat([D[["id", "company_id", "created_at", "close_t", "label_kind", "customer_id", p]].rename(columns={p: "k"}) for p in ["c_p1", "c_p2"]])
ph = ph[ph.k.notna() & ~ph.k.astype(str).str.fullmatch(r"(\d)\1+")]
big = ph.groupby("k").id.nunique()
ph = ph[ph.k.map(big) <= 15].drop_duplicates(["id", "k"])
y = SN[["sid", "deal_id", "t", "created_at", "company_id"]].merge(ph[["id", "k"]].rename(columns={"id": "deal_id"}), on="deal_id")
y = y.merge(ph.rename(columns={"id": "o_id", "company_id": "o_co", "created_at": "o_created", "close_t": "o_close"})[["k", "o_id", "o_co", "o_created", "o_close", "label_kind"]], on="k")
y = y[(y.o_id != y.deal_id) & (y.o_created < y.t)].drop_duplicates(["sid", "o_id"])
same, oth = y[y.o_co == y.company_id], y[y.o_co != y.company_id]
F["p_deals_same"] = same.groupby("sid").size().reindex(F.index).fillna(0)
F["p_deals_other_store"] = oth.groupby("sid").size().reindex(F.index).fillna(0)
F["p_lost_before"] = same[(same.label_kind == "lost") & (same.o_close < same.t)].groupby("sid").size().reindex(F.index).fillna(0)
F["p_won_before"] = same[(same.label_kind == "won") & (same.o_close < same.t) & (same.o_created < same.created_at)].groupby("sid").size().reindex(F.index).fillna(0)
F["p_last_deal_ago_d"] = days(same.groupby("sid").t.first(), same.groupby("sid").o_created.max())
# quotes made for the customer before the deal existed (old CounterGo quotes)
q = r("quotes")
q = q[q.deleted_at.isna() & q.customer_id.notna()]
z = SN[["sid", "customer_id", "created_at"]].merge(q[["customer_id", "created_date"]], on="customer_id")
z = z[z.created_date < z.created_at - 7 * DAY]
F["h_quotes_before"] = z.groupby("sid").size().reindex(F.index).fillna(0)
F["h_quote_ago_d"] = days(z.groupby("sid").created_at.first(), z.groupby("sid").created_date.max())

# ------------------------------------------------------------ how the record came in
lr = r("lead_requests")
kind = lr.sort_values("created_at").drop_duplicates("customer_id").set_index("customer_id").kind
F["l_kind"] = SN.set_index("sid").customer_id.map(kind).astype(object)
dr = r("deals").set_index("id")
F["l_created_by"] = SN.set_index("sid").deal_id.map(dr.created_by).astype(object)
off = {1: -5, 2: -5, 3: -5, 7: -5, 17: -5, 4: -6, 12: -6, 13: -6}
loc = SN.set_index("sid").created_at + pd.to_timedelta(SN.set_index("sid").company_id.map(off).fillna(-5), unit="h")
F["l_local_hour"] = loc.dt.hour + loc.dt.minute / 60
F["l_open_hours"] = ((loc.dt.hour.between(8, 16)) & (loc.dt.dayofweek < 5)).astype(int)
cs = {c: np.sort(v.values) for c, v in D.groupby("company_id").created_at}
burst = lambda df, back, fwd: np.array([np.searchsorted(cs[c], np.datetime64(t + fwd)) - np.searchsorted(cs[c], np.datetime64(t - back)) for c, t in zip(df.company_id, df.created_at)])
F["l_burst_10m"] = burst(SN, pd.Timedelta(minutes=10), pd.Timedelta(seconds=1))
F["l_leads_7d"] = burst(SN, 7 * DAY, pd.Timedelta(seconds=1))
F["l_leads_7d_rel"] = F.l_leads_7d / (burst(SN, 60 * DAY, pd.Timedelta(seconds=1)) * 7 / 60).clip(1)

# ------------------------------------------------------------ rep / company form over the last 90 days (closed deals only)
cl = D[D.label_kind.isin(["won", "lost"])].copy()
cl["w"] = (cl.label_kind == "won").astype(int)
cl["src"] = cl.customer_id.map(C.source).fillna("?").str.lower()
SN["src"] = SN.customer_id.map(C.source).fillna("?").str.lower()


def recent(keys, win_d, name, shrink=10):
    prior = 0.35
    c2 = cl.dropna(subset=keys).sort_values("close_t")
    out_n, out_w = np.zeros(len(SN)), np.zeros(len(SN))
    grp = {k: (v.close_t.values, np.r_[0, v.w.cumsum().values]) for k, v in c2.groupby(keys if len(keys) > 1 else keys[0])}
    kk = list(zip(*[SN[k] for k in keys])) if len(keys) > 1 else SN[keys[0]].tolist()
    tt = SN.t.values
    lo = (SN.t - pd.Timedelta(days=win_d)).values
    for i, k in enumerate(kk):
        v = grp.get(k)
        if v is None:
            continue
        b, a0 = np.searchsorted(v[0], tt[i]), np.searchsorted(v[0], lo[i])
        out_n[i], out_w[i] = b - a0, v[1][b] - v[1][a0]
    F[name + "_n"] = out_n
    F[name + "_wr"] = (out_w + shrink * prior) / (out_n + shrink)


recent(["user_id"], 90, "r_rep90")
recent(["company_id"], 90, "r_co90")
recent(["company_id", "src"], 180, "r_cosrc180")
recent(["user_id", "src"], 365, "r_repsrc365")
F["r_rep_vs_co"] = F.r_rep90_wr - F.r_co90_wr
fd = D[D.user_id.notna()].groupby("user_id").created_at.min()
F["r_rep_tenure_d"] = days(SN.set_index("sid").t, SN.set_index("sid").user_id.map(fd))
us = {u: np.sort(v.values) for u, v in D[D.user_id.notna()].groupby("user_id").created_at}
F["r_rep_new_7d"] = [np.searchsorted(us[u], np.datetime64(t)) - np.searchsorted(us[u], np.datetime64(t - 7 * DAY)) if u in us else np.nan for u, t in zip(SN.user_id, SN.t)]

# ------------------------------------------------------------ files, photos, documents before t
em, ep = r("emails"), r("email_participants")
at = r("email_attachments")
at = at[at.is_inline.fillna(0).eq(0)]
fr = ep[(ep.type == "from") & ep.customer_id.notna() & ep.user_id.isna()].drop_duplicates("email_id").set_index("email_id").customer_id
at["customer_id"] = at.email_id.map(fr)
at["ts"] = at.email_id.map(em.set_index("id").sent_at)
s3 = r("telnyx_sms_attachments").merge(r("telnyx_sms")[["id", "direction", "phone_digits", "created_date", "company_id"]], left_on="telnyx_sms_id", right_on="id", suffixes=("", "_s"))
s3 = s3[s3.direction == "inbound"]
pm = D[["id", "company_id", "c_p1"]].rename(columns={"id": "deal_id", "c_p1": "k"}).dropna()
s3["k"] = s3.phone_digits.astype(str).str[-10:]
s3 = s3.merge(pm, on=["company_id", "k"])[["deal_id", "created_date_s"]].rename(columns={"created_date_s": "ts"})
a1 = at[at.customer_id.notna() & at.ts.notna()].merge(D[["id", "customer_id"]].rename(columns={"id": "deal_id"}), on="customer_id")[["deal_id", "ts"]]
di = pd.concat([r("deals_images"), r("deals_documents")])[["deal_id", "created_at"]].rename(columns={"created_at": "ts"})


def count_before(ev_, name, back_d=60):
    m = SN[["sid", "deal_id", "t", "created_at"]].merge(ev_, on="deal_id")
    m = m[(m.ts < m.t) & (m.ts > m.created_at - back_d * DAY)]
    F[name] = m.groupby("sid").size().reindex(F.index).fillna(0)


count_before(pd.concat([a1, s3]), "f_cust_files")
count_before(di, "f_deal_files")

# ------------------------------------------------------------ task kinds (created before t; dates of completion are not used)
nm = a.name.fillna("").str.lower()
KIND = {"visit": r"store visit|showroom|visit|come in|appointment|in home|in-home|measure", "estimate": r"estimate|quote|\bbid\b|price",
        "call": r"\bcall|phone|vmm|voicemail|\bvm\b|\blm\b", "text": r"text|sms", "email": r"e-?mail|promo",
        "lostish": r"lost if|last call|last touch|last attempt|no answer|no response", "follow": r"follow"}
for k, pat in KIND.items():
    e_ = a[nm.str.contains(pat) & ~nm.str.contains(SOLD_TASK)][["deal_id", "created_at"]].rename(columns={"created_at": "ts"})
    count_before(e_, f"a_{k}")
a_all = a[["deal_id", "created_at"]].rename(columns={"created_at": "ts"})
m = SN[["sid", "deal_id", "t"]].merge(a_all, on="deal_id")
m = m[m.ts < m.t]
F["a_last_ago_d"] = days(m.groupby("sid").t.first(), m.groupby("sid").ts.max())

# ------------------------------------------------------------ appointments that are not post-sale work
ev2 = r("events")
ev2 = ev2[ev2.customer_id.notna() & ev2.deleted_date.isna() & ~ev2.calendar_id.map(cal).isin(["Templates", "Installations", "Fabrication"])]
count_before(ev2.merge(D[["id", "customer_id"]].rename(columns={"id": "deal_id"}), on="customer_id", suffixes=("_e", ""))[["deal_id", "created_date"]].rename(columns={"created_date": "ts"}), "f_visits")

F.reset_index().to_parquet(OUT)
print(F.shape, F.describe().T[["mean", "max"]].round(2).to_string())
