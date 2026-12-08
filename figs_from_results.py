"""Redraw the paper figures in the notebook's layout from a stored results.json.

Usage: python figs_from_results.py results.json OUT_DIR
Figs. 4, 7, 9, 10, 11 and 12 are drawn from results.json alone. Fig. 6 needs the
eight-chain mean curves, which results.json does not store, so that one ensemble is
recomputed with the notebook's seeds (about ten minutes); its K = 8 summary is checked
against results.json. The plotting code is taken verbatim from build_notebook.py.
"""
import json, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import subthz_bf.availability as av
from subthz_bf.arrays import make_architectures
from subthz_bf.studies import raw_ensemble
from subthz_bf.studies import omega_from_raw

SRC = open(os.path.join(HERE, "build_notebook.py")).read()


def cell(title):
    return re.search(r'STUDY\.append\(\("' + re.escape(title) + r'", """(.*?)"""\)\)', SRC, re.S).group(1).replace("\\\\", "\\")


def plot_part(code):
    lines = code.splitlines(); i = next(k for k, l in enumerate(lines) if l.startswith("fig, "))
    j = next(k for k, l in enumerate(lines) if "plt.savefig" in l)
    return "\n".join(lines[i:j + 1])


res, out = sys.argv[1], sys.argv[2]
R = json.load(open(res)); D_NB = R["config"]["D_NB"]
pre = re.search(r'code\("""(import numpy as np, matplotlib.*?)"""\)', SRC, re.S).group(1).split("FAST = ")[0]
g = dict(np=np, plt=plt, R=R, D_NB=D_NB, time=__import__("time"))
exec("\n".join(l for l in pre.splitlines() if not l.startswith(("import", "from", "os.makedirs"))), g)
g.update({k: getattr(av, k) for k in dir(av) if not k.startswith("_")}); g["make_architectures"] = make_architectures
g["R"] = R                                                        # the preamble resets R
os.makedirs(os.path.join(out, "figs"), exist_ok=True); os.chdir(out)


def run(code):
    exec(code.replace("plt.show();", "").replace("plt.show()", ""), g); plt.close("all")


# Fig. 4: K* by band
run(plot_part(cell("Fig 4 · K* by band: equal SNR and link budget")))
# Fig. 7: sensitivity
rows = R["tornado"]["rows"]
g["tor"] = {k: ({"kstar": lo}, {"kstar": hi}) for k, (lo, hi) in rows.items()}; g["base"] = {"kstar": R["tornado"]["base"]}
c = cell("Fig 7 · Sensitivity of K*").split("\n", 3)[3]          # drop the two lines that compute the study
run(c.split("print(R['tornado'])")[0])
# Fig. 9: energy per bit
g["ev"] = R["energy"]; run(plot_part(cell("Fig 9 · Energy per bit vs load")))
# Fig. 10: wideband
c = cell("Fig 10 and Table IV · Wideband evaluation")
c = re.sub(r"ret = retention\(.*?\n", "ret = R['retention']; ret0 = R['retention_squint_only']\n", c)
c = re.sub(r"T3 = \{\}.*?R\['table3'\] = T3\n", "T3 = R['table3']\n", c, flags=re.S)
run(c.split("kc = ")[0])
# Fig. 11: rate under blockage
g["br"] = {tuple(k.split("|")): v for k, v in R["blocked"].items()}
run(plot_part(cell("Fig 11 · Rate under blockage")))
# Fig. 12: search outage (closed form)
run(cell("Fig 12 · Search outage versus blockage rate").split("for key, v in R['search'].items()")[0])
# Fig. 6: four architectures, eight chains (recomputed ensemble, same seeds as the notebook)
if "--skip-fig6" not in sys.argv:
    raw8 = raw_ensemble(300e9, 10e9, 8, np.arange(2, 129), draws=D_NB, kinds=("analog", "subarray", "hybrid", "digital"))
    stored = R["fig8"]; g.update(raws={8: raw8}, omega_from_raw=omega_from_raw)
    c = cell("Fig 6 · Four architectures"); c = c.split("imp = band_impairments")[0]
    run(c)
    for k in stored:
        assert abs(g["R"]["fig8"][k]["omega_K8"] - stored[k]["omega_K8"]) <= 1e-9 * abs(stored[k]["omega_K8"]), k
    print("Fig. 6 ensemble matches results.json at K = 8")
print("figures written to", os.path.join(out, "figs"))
