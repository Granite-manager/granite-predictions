"""Averages of cached model predictions (mean of log-odds), with paired comparisons.  uv run python src/lab_stack.py a,b,c d ..."""
import sys; sys.path.insert(0, "src")
from lab_models import *

lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))


def blend(names):
    P = None
    for n in names:
        q = pd.read_parquet(f"{OUT}/m_{n}.parquet").set_index(["sid", "fold"]).p
        P = lg(q) if P is None else P + lg(q)
    return (1 / (1 + np.exp(-P / len(names)))).rename("p").reset_index()


if __name__ == "__main__":
    SN = data("fixed", True)
    base = None
    for spec in sys.argv[1:]:
        P = blend(spec.split(","))
        line = summarize(P, SN)
        if base is None:
            base = P
        else:
            for part, sel in [("hold", P.fold == "hold"), ("roll", P.fold != "hold")]:
                m = P[sel].merge(base, on=["sid", "fold"], suffixes=("", "_b")).merge(SN[["sid", "deal_id", "label", "w"]], on="sid")
                line[part + "_gain"] = paired(m, m.p_b.values, m.p.values, n=150).round(3).tolist()
        print(spec, line, flush=True)
