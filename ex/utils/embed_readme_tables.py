"""inject each figure's {stem}_table.md sidecar into README, under its plot.

idempotent: every injected block is fenced by `<!-- TBL:key -->` markers, so a
re-run strips the old blocks and re-inserts the current table content. run this
after any step4 regeneration to refresh the numbers shown in the README.

    python -m ex.utils.embed_readme_tables            # rewrites README.md
    python -m ex.utils.embed_readme_tables --check     # nonzero exit if stale

mapping: (anchor, table). anchor is the image path whose markdown line the block
follows (the last plot of a metric group); table is its markdown sidecar. a
missing table or absent anchor is warned and skipped.
"""
import argparse
import os
import re

README = "README.md"

# (anchor image path, table markdown path). anchor = the plot the table sits under.
PAIRS = [
    ("ex/synth/eig/figures/eig_eldr_err.png",
     "ex/synth/eig/figures/eig_eldr_err_table.md"),
    ("ex/synth/eig/figures/eig_regret_mom.png",
     "ex/synth/eig/figures/eig_regret_mom_table.md"),
    ("ex/synth/elbo/figures/elbo_eldr_err_alpha_0p9.png",
     "ex/synth/elbo/figures/elbo_eldr_err_table.md"),
    ("ex/synth/elbo/figures/elbo_regret_mom_alpha_0p9.png",
     "ex/synth/elbo/figures/elbo_regret_mom_table.md"),
    ("ex/synth/model_selection/figures/tr8192_te4096/model_selection_eldr_err_grid.png",
     "ex/synth/model_selection/figures/tr8192_te4096/model_selection_eldr_err_table.md"),
    ("ex/synth/model_selection/figures/tr8192_te4096/model_selection_regret_grid.png",
     "ex/synth/model_selection/figures/tr8192_te4096/model_selection_regret_table.md"),
    ("ex/synth/model_selection/figures/tr8192_te4096/model_selection_pointwise_mae_grid.png",
     "ex/synth/model_selection/figures/tr8192_te4096/model_selection_pointwise_mae_table.md"),
    ("ex/synth/occupancy/figures/occupancy_eldr_err_boxplot.png",
     "ex/synth/occupancy/figures/occupancy_eldr_err_table.md"),
    ("ex/synth/occupancy/figures/occupancy_regret_boxplot.png",
     "ex/synth/occupancy/figures/occupancy_regret_table.md"),
    ("ex/synth/occupancy/figures/occupancy_pointwise_mae_boxplot.png",
     "ex/synth/occupancy/figures/occupancy_pointwise_mae_table.md"),
    ("ex/semisynth/dbpedia/figures/dbpedia_eldr_abs_err_boxplot.png",
     "ex/semisynth/dbpedia/figures/dbpedia_eldr_abs_err_table.md"),
    ("ex/semisynth/dbpedia/figures/dbpedia_regret_boxplot.png",
     "ex/semisynth/dbpedia/figures/dbpedia_regret_table.md"),
    ("ex/semisynth/dbpedia/figures/dbpedia_mae_train_boxplot.png",
     "ex/semisynth/dbpedia/figures/dbpedia_mae_train_table.md"),
    ("ex/semisynth/mnist/figures/mnist_eldr_abs_err_boxplot.png",
     "ex/semisynth/mnist/figures/mnist_eldr_abs_err_table.md"),
    ("ex/semisynth/mnist/figures/mnist_regret_boxplot.png",
     "ex/semisynth/mnist/figures/mnist_regret_table.md"),
    ("ex/semisynth/mnist/figures/mnist_mae_train_boxplot.png",
     "ex/semisynth/mnist/figures/mnist_mae_train_table.md"),
    ("ex/semisynth/pendulum/figures/pendulum_eldr_abs_err_boxplot.png",
     "ex/semisynth/pendulum/figures/pendulum_eldr_abs_err_table.md"),
    ("ex/semisynth/pendulum/figures/pendulum_regret_boxplot.png",
     "ex/semisynth/pendulum/figures/pendulum_regret_table.md"),
    ("ex/semisynth/pendulum/figures/pendulum_mae_train_boxplot.png",
     "ex/semisynth/pendulum/figures/pendulum_mae_train_table.md"),
    ("ex/ablations/dokls/figures/dokls_eldr_err_grid.png",
     "ex/ablations/dokls/figures/dokls_eldr_err_table.md"),
    ("ex/ablations/dokls/figures/dokls_regret_grid.png",
     "ex/ablations/dokls/figures/dokls_regret_table.md"),
    ("ex/ablations/dokls/figures/dokls_pointwise_mae_grid.png",
     "ex/ablations/dokls/figures/dokls_pointwise_mae_table.md"),
    ("ex/ablations/dokls/figures/dokls_bias_grid.png",
     "ex/ablations/dokls/figures/dokls_bias_table.md"),
    ("ex/ablations/dokls/figures/dokls_variance_grid.png",
     "ex/ablations/dokls/figures/dokls_variance_table.md"),
]


def _key(table_path: str) -> str:
    """stable marker key from the table basename (drops the _table.md suffix)."""
    return os.path.basename(table_path).removesuffix("_table.md")


def _strip_blocks(text: str) -> str:
    """remove every previously-injected block, restoring the pre-embed text.

    matches the leading and trailing newline the inserter added, so that
    strip(embed(x)) == x exactly (making embed idempotent).
    """
    pat = re.compile(r"\n<!-- TBL:[\w./-]+ -->.*?<!-- /TBL:[\w./-]+ -->\n", re.DOTALL)
    return pat.sub("", text)


def _block(key: str, table_md: str) -> str:
    """one collapsed <details> block; leads with '\\n', ends with a single '\\n'."""
    body = table_md.strip("\n")
    return (f"\n<!-- TBL:{key} -->\n<details>\n<summary>numbers behind this plot"
            f"</summary>\n\n{body}\n\n</details>\n<!-- /TBL:{key} -->\n")


def build(readme_text: str) -> tuple[str, list[str]]:
    """strip old blocks, insert fresh ones after each anchor image line.

    returns (new_text, warnings). the block is inserted immediately after the
    newline that ends the `](anchor)` line; paired with _strip_blocks this is
    an exact round trip, so repeated runs converge.
    """
    text = _strip_blocks(readme_text)
    warnings = []
    for anchor, table in PAIRS:
        key = _key(table)
        if not os.path.exists(table):
            warnings.append(f"missing table, skipped: {table}")
            continue
        needle = f"]({anchor})"
        idx = text.find(needle)
        if idx < 0:
            warnings.append(f"anchor not found in README, skipped: {anchor}")
            continue
        nl = text.find("\n", idx)
        nl = len(text) if nl < 0 else nl
        with open(table) as f:
            block = _block(key, f.read())
        text = text[:nl + 1] + block + text[nl + 1:]
    return text, warnings


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--readme", default=README)
    p.add_argument("--check", action="store_true",
                   help="exit nonzero if the README would change (no write)")
    args = p.parse_args()

    with open(args.readme) as f:
        original = f.read()
    new_text, warnings = build(original)
    for w in warnings:
        print(f"  warning: {w}")

    if args.check:
        stale = new_text != original
        print("stale" if stale else "up to date")
        raise SystemExit(1 if stale else 0)

    if new_text != original:
        with open(args.readme, "w") as f:
            f.write(new_text)
        print(f"updated {args.readme} ({len(PAIRS) - len(warnings)} tables embedded)")
    else:
        print(f"{args.readme} already up to date")


if __name__ == "__main__":
    main()
