"""pooled family box plots of the absolute eldr error for occupancy, mnist, dbpedia
and pendulum: one box per method over every hardness stratum and seed together.

usage (repo root, env fac, PYTHONPATH=.):
    python ex/utils/pooled_boxplots.py OUT_DIR

each benchmark reads the summary that its reported box plot used, with the families
and the dropped methods of its step4 script --> plot_family_boxplot(pooled=True) on one
shared y range, twice per benchmark:
    every variant           --> OUT_DIR/{bench}_eldr_abs_err_pooled_boxplot.{pdf,png}
    pick() for CTSM and VFM --> OUT_DIR/{bench}_eldr_abs_err_pooled_best_boxplot.{pdf,png}
"""
import sys

import h5py
import numpy as np

from ex.utils.family_boxplot import DEFAULT_FAMILIES, plot_family_boxplot
from ex.synth.occupancy.step4_plot_results import FAMILIES as OCC_FAMILIES
from ex.semisynth.pendulum.step4_plot_results import FAMILIES as PEND_FAMILIES, DROP_DEFAULT

OCC = "ex/synth/occupancy/processed_results/gaussian_blob/sigma_0.200/summary.h5"
MNIST = "ex/semisynth/mnist/processed_results_5k/summary.h5"
DBP = "ex/semisynth/dbpedia/processed_results/summary.h5"
PEND = "ex/semisynth/pendulum/processed_results/summary.h5"
# one y range for all four panels; it holds every box (quartiles 7e-3 to 9).
YLIM = (1e-3, 1e2)


def flat(path, prefix, suffix=""):
    """summary --> {method: errors of every cell}."""
    with h5py.File(path, "r") as f:
        return {k[len(prefix):len(k) - len(suffix)]: f[k][:].ravel() for k in f
                if k.startswith(prefix) and k.endswith(suffix)}


def pick(err, families):
    """families with one triangular variant per base: the variant with the lowest
    median error over the given cells."""
    out = []
    for base, vs in families:
        vs = [v for v in vs if v in err]
        if len(vs) > 1 and base in err:
            r = {v: np.nanmedian(err[v]) for v in vs}
            print("  " + ", ".join(f"{v}: {x:.4f}" for v, x in r.items()))
            vs = [min(r, key=r.get)]
        out.append((base, vs))
    return out


def bench():
    """--> [(name, errors per method, families)] for the four benchmarks."""
    drop = set(DROP_DEFAULT.split(","))
    pend = {m: v for m, v in flat(PEND, "eldr_abs_err_").items() if m not in drop}
    return [("occupancy", flat(OCC, "eldr_err_", "_seed_values"), OCC_FAMILIES),
            ("mnist", flat(MNIST, "eldr_abs_err_"), DEFAULT_FAMILIES),
            ("dbpedia", flat(DBP, "eldr_abs_err_"), DEFAULT_FAMILIES),
            ("pendulum", pend, PEND_FAMILIES)]


def main(out):
    common = dict(ylabel="Abs. ELDR err.", out_dir=out, pooled=True, sweep_name="", height=2.9,
                  width=7.5, font_scale=0.72, ylim=YLIM)
    for name, err, fams in bench():
        plot_family_boxplot(err, [0.0], prefix=f"{name}_eldr_abs_err_pooled", families=fams, **common)
        print(name)
        plot_family_boxplot(err, [0.0], prefix=f"{name}_eldr_abs_err_pooled_best",
                            families=pick(err, fams), **common)


if __name__ == "__main__":
    main(sys.argv[1])
