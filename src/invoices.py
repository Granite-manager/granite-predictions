"""Match QuickBooks and Slabware invoices to CRM customers without using customers.qbo_id (set at the sale: a leak).

  data/out/invoice_match.parquet   one row per (customer_id, invoice): company_id, customer_id, inv_t, total, how

Keys: invoice e-mail = one of the customer's e-mails, or the full name (2+ words) unique enough within the company.
Slabware invoices (GMQ stores) are linked by customer_id in customer_files."""
import re, numpy as np, pandas as pd
r = lambda k: pd.read_parquet(f"data/raw/{k}.parquet")


def norm_name(s):
    s = re.sub(r"\s+-\s+.*$", "", str(s or ""))
    s = re.sub(r"[^a-z ]", " ", s.lower())
    t = [w for w in s.split() if len(w) > 1 and w not in {"and", "mr", "mrs", "ms", "dr", "jr", "sr", "the", "llc", "inc"}]
    return " ".join(sorted(t)) if len(t) >= 2 else None


def match():
    I = r("qbo_invoices")
    I["total"] = pd.to_numeric(I.total, errors="coerce")
    cre = pd.to_datetime(I.meta_created, utc=True, errors="coerce").dt.tz_localize(None)
    I["inv_t"] = cre.fillna(pd.to_datetime(I.txn_date))
    I["txn"] = pd.to_datetime(I.txn_date)
    I = I[I.total.fillna(0) > 0]
    I["uid"] = "q" + I.company_id.astype(str) + ":" + I.qbo_id.astype(str)
    C = r("customers")
    C = C[C.deleted_at.isna() & C.company_id.notna()][["id", "name", "company_id", "created_date"]].rename(columns={"id": "customer_id"})
    C["company_id"] = C.company_id.astype(int)
    E = r("customers_emails").merge(C[["customer_id", "company_id"]], on="customer_id")
    E["k"] = E.email.astype(str).str.lower().str.strip()
    ie = I.assign(k=I.email.fillna("").str.lower().str.split(r"[,; ]+")).explode("k")
    ie = ie[ie.k.str.contains("@", na=False)]
    # shop inboxes and builders' shared addresses would tie one invoice to dozens of customers
    ie = ie[ie.groupby(["company_id", "k"]).cust_name.transform("nunique") <= 3]
    E = E[E.groupby(["company_id", "k"]).customer_id.transform("nunique") <= 3]
    m1 = ie.merge(E[["company_id", "k", "customer_id"]], on=["company_id", "k"]).assign(how="email")
    C["k"] = C.name.map(norm_name)
    I["k"] = I.cust_name.map(norm_name)
    cn = C.dropna(subset=["k"])
    cn = cn[cn.groupby(["company_id", "k"]).customer_id.transform("size") <= 3]
    m2 = I.dropna(subset=["k"]).merge(cn[["company_id", "k", "customer_id"]], on=["company_id", "k"]).assign(how="name")
    F = r("customer_files")
    F = F[F.kind.isin(["invoice", "signed_invoice"]) & F.file_date.notna()]
    m3 = pd.DataFrame(dict(company_id=F.company_id, customer_id=F.customer_id, uid="s" + F.id.astype(str), inv_t=pd.to_datetime(F.file_date),
                           txn=pd.to_datetime(F.file_date), total=np.nan, how="slabware"))
    cols = ["company_id", "customer_id", "uid", "inv_t", "txn", "total", "how"]
    return pd.concat([m1[cols], m2[cols], m3[cols]], ignore_index=True).drop_duplicates(["customer_id", "uid"])


if __name__ == "__main__":
    M = match()
    M.to_parquet("data/out/invoice_match.parquet")
    print("matches", len(M), M.groupby("how").size().to_dict(), "customers", M.customer_id.nunique())
