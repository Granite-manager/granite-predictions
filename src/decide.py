"""Decision-model features: a deal's history up to the snapshot, read by OpenAI's Decisions API (gpt-6-luna) or Gemini Decision 2.

  uv run python src/decide.py docs                      data/out/decisions/docs.parquet (hash, text), rows.parquet (set, sid -> hash)
  GCP_PROJECT=... uv run python src/decide.py run openai|gemini [--limit N]    answers cached by text hash in data/out/decisions/openai.jsonl
  uv run python src/decide.py table openai              data/out/decisions/openai.parquet: one row per (set, sid)

Privacy: names, phones, e-mails, street addresses and links are removed before anything leaves this machine.
Time: only events dated before the snapshot are written; the snapshot's own age is not, so equal histories share one call."""
import hashlib, json, os, re, subprocess, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd

DIR = "data/out/decisions"
os.makedirs(DIR, exist_ok=True)
r = lambda k: pd.read_parquet(f"data/raw/{k}.parquet")
CONTEXT = ("History of one sales lead of a kitchen and bath countertop store (stone countertops, made and installed to order). "
           "'Day N' counts from the day the lead came in. Judge only from what is written.\n\n")
Q = {
    "will_buy": "The customer ends up buying countertops from this store.",
    "engaged": "The customer is actively taking part: answering, asking questions or sending details.",
    "went_silent": "The store has reached out and the customer has stopped answering or never answered.",
    "wants_visit": "The customer agreed to, planned or already made a visit to the showroom, or a home measurement was agreed.",
    "has_measurements": "The customer gave measurements, a drawing, a layout or photos of the space.",
    "chose_material": "The customer has picked or narrowed down a specific stone, color or material.",
    "asked_price": "The customer asked for a price or an estimate.",
    "got_quote": "The customer has received a price or a quote from the store.",
    "price_problem": "The customer finds the price too high or is over budget.",
    "comparing": "The customer is comparing with other companies or quotes.",
    "soon": "The customer wants the work done within about a month.",
    "later": "The project is far off, on hold, or waiting for something such as cabinets, a house closing or a remodel.",
    "bad_fit": "The lead is not a real prospect: wrong service, wrong number, spam, a job applicant, a vendor, or outside the service area.",
    "said_no": "The customer declined, bought elsewhere or gave up the project.",
    "agreed_to_buy": "The customer said yes: accepted the quote, asked to order, talked about a deposit, a template date or an install date.",
    "is_pro": "The customer is a contractor, builder, designer or other repeat business buyer.",
}
SCORE = {"type": "score", "name": "readiness", "instructions": "How ready is this customer to buy from this store?",
         "levels": [{"label": "dead", "description": "Declined, bought elsewhere, or not a real prospect."},
                    {"label": "cold", "description": "No sign of interest beyond the first request, or silent."},
                    {"label": "curious", "description": "Answers or asks general questions, no concrete plan."},
                    {"label": "serious", "description": "Concrete project: sizes, material, a visit or a quote being discussed."},
                    {"label": "ready", "description": "Agreeing on price, order, deposit or dates."}]}


# ---------------------------------------------------------------- text
def scrub(s, names=()):
    s = re.sub(r"<[^>]+>", " ", str(s or ""))
    s = re.sub(r"https?://\S+|www\.\S+", "[link]", s)
    s = re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", "[email]", s)
    s = re.sub(r"(?<!\d)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)", "[phone]", s)
    s = re.sub(r"\b\d{1,6}\s+(?:[NSEW]\.?\s+)?(?:[A-Z][\w'.]*\s+){1,4}(?:St|Street|Ave|Avenue|Rd|Road|Dr|Drive|Ln|Lane|Ct|Court|Blvd|Boulevard|Way|Pl|Place|Cir|Circle|Pkwy|Parkway|Pike|Trl|Trail|Ter|Terrace|Hwy|Highway)\b\.?", "[address]", s, flags=re.I)
    for n, tag in names:
        s = re.sub(rf"\b{re.escape(n)}\b", tag, s, flags=re.I)
    return re.sub(r"\s+", " ", s).strip()


def unquote_mail(s):
    return re.split(r"\n\s*(?:On .{5,120}wrote:|-{2,}\s*Original Message|From:\s)|\n>", str(s or ""))[0]


def build_docs():
    D = pd.read_parquet("data/out/deals_raw.parquet").set_index("id")
    C = r("customers").set_index("id")
    users = [w for n in r("users").name.dropna() for w in n.split() if len(w) > 2]
    users = [(w, "Rep") for w in dict.fromkeys(users) if w.lower() not in {"test", "sales", "office", "the", "will", "may", "mark", "grant", "rose"}]
    sets = {"eval": "data/out/snaps.parquet", "live": "data/out/live_snaps.parquet"}
    rows = pd.concat([pd.read_parquet(p, columns=["sid", "deal_id", "t", "created_at", "label"]).assign(set=k) for k, p in sets.items() if os.path.exists(p)])
    rows = rows[(rows.set == "live") | (rows.label.ge(0) & (rows.created_at < "2026-08-24"))]
    ids = rows.deal_id.unique()
    EV = pd.read_parquet("data/out/events.parquet")
    EV = EV[EV.deal_id.isin(ids)]
    T = pd.read_parquet("data/out/texts.parquet")
    T = T[T.deal_id.isin(ids)]
    auto = dict(EV[EV.uid.notna()].drop_duplicates("uid").set_index("uid").auto.fillna(0))
    WHO = {"sms_in": "Customer text", "sms_out": "Store text", "email_in": "Customer email", "email_out": "Store email", "note": "Store note",
           "transcript": "Phone call transcript", "lead": "Message on the form"}
    CAP = {"transcript": 1800, "note": 700, "email_in": 700, "email_out": 350, "sms_out": 300}
    T["line"] = [(k, x, auto.get(u, 0)) for k, x, u in zip(T.kind, T.text, T.uid)]
    ACT = {"call_out": "Store called", "call_in": "Customer called", "quote": "Quote prepared", "quote_sent": "Quote emailed to the customer",
           "quote_first_view": "Customer opened the quote", "appt_created": "Appointment booked"}
    EV = EV[EV.kind.isin(ACT) | EV.kind.eq("stage")]
    a = r("activities")
    a = a[a.deleted_at.isna() & a.deal_id.isin(ids) & a.name.notna()]
    by_t = {k: g.sort_values("ts") for k, g in T.groupby("deal_id")}
    by_e = {k: g.sort_values("ts") for k, g in EV.groupby("deal_id")}
    by_a = {k: g for k, g in a.groupby("deal_id")}
    FIELDS = [("source", "Came by"), ("referral_source", "Heard of the store from"), ("form_name", "Form"), ("remodal_type", "Project"), ("project_size", "Size, sq ft"),
              ("when_start", "Wants to start"), ("sink", "Sink"), ("backsplash", "Backsplash"), ("remove_and_dispose", "Old top removal"), ("contact_time", "Best time to contact")]
    docs, out = {}, []
    for did, g in rows.groupby("deal_id"):
        d = D.loc[did]
        c = C.loc[d.customer_id]
        nm = [(w, "Customer") for w in re.findall(r"[A-Za-z']{3,}", str(c["name"] or ""))] + users
        head = "\n".join(f"{lab}: {scrub(c[f], nm)}" for f, lab in FIELDS if pd.notna(c[f]) and str(c[f]).strip())
        day = lambda ts: max(0, (ts - d.created_at).days)
        L = []
        for x in by_t.get(did, pd.DataFrame()).itertuples():
            k, txt, au = x.line
            txt = scrub(unquote_mail(txt) if k.startswith("email") else txt, nm)[:CAP.get(k, 500)]
            if txt:
                L.append((x.ts, f"Day {day(x.ts)}. {WHO[k]}{' (automatic)' if au == 1 else ''}: {txt}"))
        for x in by_e.get(did, pd.DataFrame()).itertuples():
            if x.kind == "stage":
                L.append((x.ts, f"Day {day(x.ts)}. Moved to stage: {x.stage}"))
            elif x.kind.startswith("call"):
                L.append((x.ts, f"Day {day(x.ts)}. {ACT[x.kind]}: " + (f"talked {int(x.talk)} s" if x.talk and x.talk > 0 else "no answer")))
            else:
                L.append((x.ts, f"Day {day(x.ts)}. {ACT[x.kind]}"))
        for x in by_a.get(did, pd.DataFrame()).itertuples():
            L.append((x.created_at, f"Day {day(x.created_at)}. Task added: {scrub(x.name, nm)[:80]}"))
        L.sort(key=lambda z: z[0])
        ts = np.array([z[0].to_datetime64() for z in L], dtype="datetime64[ns]") if L else np.array([], dtype="datetime64[ns]")
        for s in g.itertuples():
            body = [z[1] for z in L[:np.searchsorted(ts, np.datetime64(s.t))]]
            txt = "\n".join(body)
            if len(txt) > 7000:
                txt = txt[:1200] + "\n...\n" + txt[-5800:]
            doc = (head or "No details on the lead.") + "\n\n" + (txt or "Nothing has happened yet.")
            doc = re.sub(r"\d{3}[-. ]\d{3}[-. ]\d{4}", "[phone]", re.sub(r"\S+@\w+\.\w+", "[email]", doc))  # last net: joined digits, cut-off mails
            h = hashlib.sha1(doc.encode()).hexdigest()[:16]
            docs[h] = doc
            out.append((s.set, s.sid, did, h, len(body), sum(1 for b in body if re.match(r"Day \d+\. (Customer|Store note|Phone|Store text|Store email|Message)", b))))
    pd.DataFrame(out, columns=["set", "sid", "deal_id", "h", "n_lines", "n_text"]).to_parquet(f"{DIR}/rows.parquet")
    X = pd.DataFrame({"h": list(docs), "text": list(docs.values())})
    X.to_parquet(f"{DIR}/docs.parquet")
    print("rows", len(out), "unique histories", len(X), "chars mean", int(X.text.str.len().mean()), "max", X.text.str.len().max())


# ---------------------------------------------------------------- providers
def openai_key():
    """OPENAI_API_KEY, or a JSON secret in AWS Secrets Manager: OPENAI_SECRET_ID, OPENAI_SECRET_FIELD (plus AWS_PROFILE, AWS_REGION)."""
    if os.environ.get("OPENAI_API_KEY"):
        return os.environ["OPENAI_API_KEY"]
    s = subprocess.check_output(["aws", "secretsmanager", "get-secret-value", "--secret-id", os.environ["OPENAI_SECRET_ID"],
                                 "--query", "SecretString", "--output", "text"])
    return json.loads(s)[os.environ.get("OPENAI_SECRET_FIELD", "OPENAI_API_KEY")]


def call(url, headers, body):
    for k in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), dict(headers, **{"content-type": "application/json"})), timeout=60) as z:
                return json.loads(z.read()), dict(z.headers)
        except urllib.error.HTTPError as e:
            msg = e.read().decode()[:300]
            if e.code in (429, 500, 502, 503, 529):
                time.sleep(2 ** k + np.random.rand())
                continue
            return {"error": f"{e.code} {msg}"}, {}
        except Exception as e:
            time.sleep(2 ** k)
    return {"error": "gave up"}, {}


def openai_client():
    key = openai_key()
    qs = [{"type": "predicate", "name": k, "instructions": v} for k, v in Q.items()] + [SCORE]
    def ask(text):
        j, h = call("https://api.openai.com/v1/decisions", {"authorization": f"Bearer {key}"}, {"model": "gpt-6-luna", "input": CONTEXT + text, "questions": qs})
        if "answers" not in j:
            return j, h
        a = {x["name"]: x.get("probability", x.get("score")) for x in j["answers"]}
        return {"a": a, "tok": j.get("usage", {}).get("input_tokens")}, h
    return ask


def gemini_client():
    """Gemini Decision 2 on Vertex AI: gcloud login, billed to GCP_PROJECT."""
    proj = os.environ["GCP_PROJECT"]
    url = f"https://aiplatform.googleapis.com/v1beta1/projects/{proj}/locations/global/decisions"
    qs = {k: {"type": "noul", "instructions": v} for k, v in Q.items()}
    qs[SCORE["name"]] = {"type": "score", "instructions": SCORE["instructions"], "criteria": [f"{x['label']}: {x['description']}" for x in SCORE["levels"]]}
    tok, lock = {"v": None, "at": 0.0}, threading.Lock()
    def bearer():
        with lock:
            if time.time() - tok["at"] > 1500:
                tok.update(v=subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip(), at=time.time())
            return tok["v"]
    def ask(text):
        j, h = call(url, {"authorization": f"Bearer {bearer()}", "x-goog-user-project": proj}, {"model": "gemini-decision-2", "input": CONTEXT + text, "questions": qs})
        if "answers" not in j:
            return j, h
        return {"a": {k: v.get("noul", v.get("score")) for k, v in j["answers"].items()}, "tok": j.get("usage", {}).get("total_input_tokens")}, h
    return ask


def run(provider, limit=None, workers=12):
    path = f"{DIR}/{provider}.jsonl"
    done = {json.loads(l)["h"] for l in open(path)} if os.path.exists(path) else set()
    X = pd.read_parquet(f"{DIR}/docs.parquet")
    X = X[~X.h.isin(done)].sample(frac=1, random_state=0)
    if limit:
        X = X.head(limit)
    ask = {"openai": openai_client, "gemini": gemini_client}[provider]()
    lock, st = threading.Lock(), dict(n=0, tok=0, err=0)
    t0 = time.time()
    with open(path, "a") as f, ThreadPoolExecutor(workers) as ex:
        def one(row):
            res, hd = ask(row.text)
            with lock:
                st["n"] += 1
                if "a" not in res:
                    st["err"] += 1
                    if st["err"] <= 3:
                        print("ERR", str(res)[:300], flush=True)
                    return
                st["tok"] += res["tok"] or 0
                f.write(json.dumps({"h": row.h, **res}) + "\n")
                if st["n"] in (1, 100) or st["n"] % 2000 == 0:
                    lim = {k: v for k, v in hd.items() if "ratelimit" in k.lower() and ("requests" in k.lower() or "tokens" in k.lower())}
                    print(st, f"{time.time() - t0:.0f}s", lim, flush=True)
        list(ex.map(one, X.itertuples()))
    print("done", st, f"{time.time() - t0:.0f}s, about ${st['tok'] * 0.1 / 1e6:.2f}")


def table(provider):
    A = pd.DataFrame([{"h": j["h"], **j["a"]} for j in map(json.loads, open(f"{DIR}/{provider}.jsonl"))]).drop_duplicates("h")
    R = pd.read_parquet(f"{DIR}/rows.parquet").merge(A, on="h", how="left")
    R.rename(columns={k: f"d_{k}" for k in A if k != "h"}).to_parquet(f"{DIR}/{provider}.parquet")
    print(provider, R.shape, "answered", R[A.columns[1]].notna().mean().round(3))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "docs":
        build_docs()
    elif cmd == "run":
        run(sys.argv[2], int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None, int(os.environ.get("WORKERS", 12)))
    elif cmd == "table":
        table(sys.argv[2])
