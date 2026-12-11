# Testing the WP3 diagnostics framework (after PR #94)

Run on 2026-12-09, on the code merged in PR #94. Goal: check that the code
works beyond what PR #94 ran itself (mostly RNA-FM `body_12` on the teaching
files): other models, other datasets, and the native route (recipe, adapter,
cache, diagnostic). This is a test of the code, not a source of scientific
conclusions. Everything ran on a Slurm cluster, the model embeddings on one
H200 GPU. [VALIDATION.md](VALIDATION.md) is PR #94's own validation record.

| # | Test | Models | Route | Status |
|---|---|---|---|---|
| 1 | Vex-seq, all sequence-level analyses | k-mer, structRFM | native | ✅ works |
| 2 | Per-nucleotide probe (PDB base pairing) | local_window, structRFM | native | ✅ works |
| 3 | BEACON MRL, sequence-level analyses | UTR-LM (+ untrained), k-mer | teaching files | ✅ works |
| 4 | BEACON Isoform, groups by library | Orthrus (+ untrained), k-mer | teaching files | ✅ works |
| 5 | Attention maps against base pairs | structRFM, RibonanzaNet | teaching files | ✅ works |

## 1. Vex-seq (`vexseq_psi`, from the recipe in PR #85, built locally)

- All 12 analyses ran for both models: describe, splits, decodability, residual,
  groups, group_gains, one held-out exon, every exon held out, tuning,
  visualize (two seeds), stability. Then compare.
- **Correctness:** matches tammy's independent results (#103) exactly. Gain over
  the baseline: structRFM +0.014, k-mer −0.269. structRFM minus k-mer: 0.283.
- Holding out every exon: 111 of 113 exons ran. 2 were refused correctly
  (one sequence each). The message says "nonempty" where it means "at least 2".
- Runtime: about 15 min per model, almost all of it holding out every exon.

## 2. Per-nucleotide probe (PDB, converted with `prepare_native_structure`)

- `diagnostics.nucleotide` ran for both models.
- **Correctness:** `local_window` reproduces PR #94's number exactly
  (AUROC 0.6544).
- No paired comparison tool for native per-nucleotide runs at the time (now added, see below).

## 3. BEACON MRL (teaching files)

- describe, splits, decodability, residual, tuning, visualize, then compare:
  all OK for UTR-LM `body_6`, its untrained twin and k-mer.
- **Correctness:** k-mer reproduces PR #94's number (0.711). The new baseline
  gives 0.292, against 0.291 with the old one, so the baseline switch barely
  moves it.

## 4. BEACON Isoform (teaching files)

- The same analyses plus the library analyses: scores per library,
  `group_gains`, holding out each of the 9 libraries (9 of 9 ran), and reading
  the library from the embedding. All OK for Orthrus `body_6`, its untrained
  twin and k-mer.
- **Safety check:** the documented broken Orthrus layer (`body_3`) is refused
  with a clear error.

## 5. Attention maps (`diagnostics.maps`)

- Automatic head selection on validation only: structRFM (144 heads),
  RibonanzaNet (72 heads). Fixed head (structRFM `body_12`, head 0) also works.
- Not testable: untrained twins of these models (not in Drive).

## Problems found, and what changed

No bug in the framework's results. The problems below were fixed in the
pull request that adds this file, together with the follow-ups from the
review of PR #94; [USER_GUIDE.md](USER_GUIDE.md) describes the new behaviour.

- The structRFM adapter (WP2) refused `X` in sequences (5 of 110 PDB RNAs).
  For the test it was patched locally (X → N), then the patch was reverted;
  the cache then correctly refused the embeddings made with the patch as
  stale. The adapter now reads any letter outside A, C, G, U/T and N as N.
- Native per-nucleotide runs had no paired comparison: `structure_compare`
  now accepts them (structRFM minus `local_window` on PDB: +0.027 AUROC
  [0.006, 0.048], whole-RNA bootstrap).
- A held-out group of one row gave the message "nonempty" where it meant
  "at least two rows".
- Still open (WP2): the structRFM adapter stops on sequences longer than
  512 nt instead of truncating or chunking (issue #7).

## Local PR #118 review corrections (10 December 2026)

On branch `wp3-followup-corrections`, based on PR #118 commit `04d4784`:

- 90 unit tests passed in WSL, including six new regression tests for held-out
  split identity, nucleotide experiment/report identity, baseline-only sampling
  and the checkpoint-specific Orthrus safeguard.
- `shared.check_structure` passed: three datasets and four models.
- `shared.smoke_test` passed: k-mer AUROC 0.9305695665 and QC baseline
  0.8439416503.
- The large model/demo analyses above were not rerun for these corrections.
  No model inference is required by the new regression checks.
