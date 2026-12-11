"""Sequential sequence demonstrations for declared trained/control representations.

Use the teaching files explicitly. Each representation is released before
the next is loaded; no new model inference occurs.
"""

from copy import copy
import gc
from pathlib import Path
import re
import subprocess
import sys

from diagnostics.common import arguments, load, save
from diagnostics.decodability import evaluate as decodability
from diagnostics.residual import evaluate, predictions, rows_for


def main():
    parser = arguments(__doc__)
    parser.add_argument("--control", nargs=3, action="append", default=[],
                        metavar=("MODEL", "CHECKPOINT", "LAYER"))
    parser.add_argument("--with-controls", action="store_true",
                        help="add this model's untrained checkpoint and the k-mer control "
                             "(see --untrained-checkpoint and --kmer-control)")
    parser.add_argument("--untrained-checkpoint", default="random-seed0",
                        help="checkpoint folder of the untrained twin (default: random-seed0)")
    parser.add_argument("--kmer-control", nargs=3, default=("kmer", "k1-4", "kmer"),
                        metavar=("MODEL", "CHECKPOINT", "LAYER"),
                        help="the k-mer control (default: kmer k1-4 kmer)")
    args = parser.parse_args()
    if not args.demo_root or not args.out or not args.checkpoint or not args.layer:
        parser.error("suite requires teaching --demo-root, --checkpoint, --layer and --out")
    representations = [(args.model, args.checkpoint, args.layer)] + [tuple(x) for x in args.control]
    if args.with_controls:
        representations += [(args.model, args.untrained_checkpoint, args.layer),
                            tuple(args.kmer_control)]
    representations = list(dict.fromkeys(representations))
    folders = []
    root = args.out.resolve()
    for index, (model, checkpoint, layer) in enumerate(representations):
        current = copy(args)
        current.model, current.checkpoint, current.layer = model, checkpoint, layer
        stem = re.sub(r"[^a-zA-Z0-9_-]", "_", model)
        parent = root / f"{index:02d}-{stem}"
        current.out = parent / "residual"
        print(f"Running {model} / {checkpoint} / {layer}", flush=True)
        bundle = load(current)
        labelled, results, names = evaluate(bundle)
        save(current, labelled, "residual", rows_for(current, labelled, results),
             extra={"baseline_features": names,
                    "prediction_classes": None if args.task == "Regression" else
                    sorted(labelled["tables"]["train"][labelled["info"]["label_col"]].unique().tolist())},
             artifacts={"predictions.tsv": predictions(labelled, results)})
        folders.append(current.out)
        current.out = parent / "decodability"
        rows, skipped = decodability(current, bundle)
        save(current, bundle, "decodability", rows, extra={"skipped_properties": skipped})
        folders.append(current.out)
        del bundle, labelled, results
        gc.collect()
    metric = "spearman" if args.task == "Regression" else "auroc"
    subprocess.run([sys.executable, "-m", "diagnostics.compare", *map(str, folders),
                    "--metric", metric, "--out", str(root/"summary")], check=True)


if __name__ == "__main__":
    main()
