# Local nucleotide-window control

## Source

Original control implementation in this repository. There are no learned
parameters, model downloads or external model code.

Not to be confused with `builtin_local_window`, the baseline that the teaching
structure analyses (`diagnostics.structure`, `diagnostics.archive`) compute
on their own. See "Two different local window controls" in
`diagnostics/USER_GUIDE.md`. The naming of the two is provisional and should be
revisited when this work is finalised.

## Weight license

No weights. The code follows the repository's Apache-2.0 license.

## Input requirements

U/T and case are equivalent. Other input symbols map to an unknown-base channel.
There is no maximum context length and no truncation. One feature row is written
for each input nucleotide; padding exists only outside the input boundaries.

## Environment

`uv sync --project models/local_window --frozen`. CPU only; no GPU or network
access is needed after the NumPy environment has been installed.

## Embeddings

`default` supports nucleotide level only. For each nucleotide it one-hot encodes
positions i-2 through i+2, using A,C,G,T,unknown,padding in that order. The result
has 30 float16 dimensions. It has no model layer, pooling or weights. Long inputs
retain every nucleotide. Native IDs and int64 offsets follow models/README.md.
