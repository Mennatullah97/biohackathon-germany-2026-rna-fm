"""The report: joins the results.tsv files that the diagnostics wrote into one
results.tsv. Run it from the repository root:

    uv run python -m shared.report [results.tsv ...] [--out PATH]

Without files, it joins the results.tsv of the newest run of every experiment
under results/ in the data root, in path order (--all-runs: of every run). It writes report/results.tsv under the data root, or to --out.

Not yet: the per-(model, dataset) report, and marking the results that come
from uncommitted changes.
"""

import argparse
import csv
import sys
from pathlib import Path

from shared.data import data_root
from shared.probe import COLUMNS, write_results


def join_results(paths, out):
    """Writes the rows of the results.tsv files at paths, in that order, to out.
    A row identical to an earlier one in every column is written once: each
    model's residual run repeats the same qc_features baseline rows. Returns the
    number of such repeats left out."""
    rows, seen, repeats = [], set(), 0
    for path in paths:
        with open(path, newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            if tuple(reader.fieldnames or ()) != COLUMNS:
                sys.exit(f"{path}: the columns differ from those in diagnostics/PROBE.md")
            for row in reader:
                key = tuple(row[column] for column in COLUMNS)
                if key in seen:
                    repeats += 1
                    continue
                seen.add(key)
                rows.append(row)
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".part")
    write_results(partial, rows)
    partial.replace(out)
    return repeats


def run_results(results, all_runs=False):
    """The results.tsv files under results/: one experiment folder is
    results/<diagnostic>/<model>/<variant>/<collection>/<dataset>[+<options>]/,
    and each run has its own folder in it, named after its start time. A
    results.tsv directly in the experiment folder is from before that: it counts
    as the experiment's oldest run."""
    from diagnostics.common import is_run, run_order
    paths = []
    for experiment in sorted(p for p in results.glob("*/*/*/*/*") if p.is_dir()):
        runs = sorted((p for p in experiment.iterdir() if is_run(p)), key=run_order)
        found = [p / "results.tsv" for p in runs if (p / "results.tsv").is_file()]
        if (experiment / "results.tsv").is_file():
            found.insert(0, experiment / "results.tsv")
        paths += found if all_runs else found[-1:]
    return paths


def main():
    parser = argparse.ArgumentParser(description="Join the diagnostics' results.tsv files.")
    parser.add_argument("paths", nargs="*", type=Path,
                        help="the files to join; all under results/ in the data root if none")
    parser.add_argument("--out", type=Path, help="default: report/results.tsv in the data root")
    parser.add_argument("--all-runs", action="store_true",
                        help="join every run of each experiment, not only its newest")
    args = parser.parse_args()
    from diagnostics.common import resolve_run
    # A results.tsv named by its experiment folder is read from the newest run.
    paths = ([resolve_run(path) for path in args.paths] if args.paths
             else run_results(data_root() / "results", args.all_runs))
    if not paths:
        sys.exit(f"there is no results.tsv under {data_root() / 'results'}")
    out = args.out or data_root() / "report" / "results.tsv"
    repeats = join_results(paths, out)
    print(f"wrote {out}: {len(paths)} results.tsv files"
          + (f", {repeats} repeated rows written once" if repeats else ""))


if __name__ == "__main__":
    main()
