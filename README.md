# DeePlexiConPlus

Barcode demultiplexing of nanopore direct RNA reads from the raw signal.

DeePlexiConPlus is a PyTorch rewrite of [DeePlexiCon](https://github.com/Psy-Fer/deeplexicon)
(Smith et al., Genome Research 2020). DeePlexiCon cut the DNA barcode adapter out of each read,
turned that stretch of signal into a Gramian Angular Summation Field image and classified the image
with a 2D ResNet-20. DeePlexiConPlus keeps the same cut, resamples it to 1,024 points and classifies
it with a 1D ResNet-18, so the network learns its own view of the signal instead of seeing it
through an image transform.

The original DeePlexiCon code, models and documentation are kept unchanged in `legacy/`.

## Contents

- [Install](#install)
- [Quick start](#quick-start)
- [Commands](#commands)
- [Training data](#training-data)
- [The benchmark](#the-benchmark)
- [Layout](#layout)
- [Citing](#citing)
- [Licence](#licence)

## Install

Python 3.11 or newer.

```
pip install "deeplexiconplus[pod5] @ git+https://github.com/tansel/DeePlexiConPlus"
```

The extras choose which read formats you can open:

| Extra   | Formats               |
|---------|-----------------------|
| `pod5`  | POD5                  |
| `fast5` | FAST5, single or multi read |
| `slow5` | SLOW5 and BLOW5       |
| `check` | pyts and pytest, for the test suite |

Install several at once with `[pod5,fast5]`. A GPU is used when PyTorch can see one; otherwise
everything runs on the CPU.

## Quick start

No trained DeePlexiConPlus model is published yet, so the first step is training one on your own
barcoded reads (see [Training data](#training-data)). With a model in hand:

```
deeplexiconplus dmux -p reads/ -m model.pt -o calls.tsv
```

`calls.tsv` has one row per read:

| Column | Meaning |
|--------|---------|
| `file` | the file the read came from |
| `ReadID` | the read ID |
| `Barcode` | `bc_<n>`, or `unknown` below the threshold, or `no_segment` when no barcode adapter was found |
| `Confidence` | the top class probability |
| `P_bc_<n>` | the probability for each barcode |

## Commands

```
deeplexiconplus dmux     assign barcodes to reads
deeplexiconplus prepare  build training tables from SquiggleKit outputs
deeplexiconplus train    train and score a model
```

### dmux

| Option | Default | Meaning |
|--------|---------|---------|
| `-p, --path` | required | POD5, FAST5 or BLOW5 files or folders, searched recursively |
| `-m, --model` | required | `model.pt` written by `train` |
| `-s, --threshold` | 0.5 | reads whose top probability is below this are called `unknown` |
| `-b, --batch-size` | 1024 | reads scored per batch |
| `-o, --output` | stdout | output TSV |
| `--cpu` | off | run on the CPU even when a GPU is present |

The barcode adapter is located with a port of DeePlexiCon's `dRNA_segmenter`, using the same
constants, so a cut here matches a cut made by the original code.

### prepare

Builds one `.npz` table per sequencing run from SquiggleKit-style outputs under `--root`:

```
label/*_<RUN>.binned.tsv   readID, construct, barcode   (no header)
seg/s<RUN>.tsv             ReadID, start, stop           (header)
squig/t<RUN>.tsv           ReadID, signal_pA values ...  (header)
```

| Option | Default | Meaning |
|--------|---------|---------|
| `--root` | required | folder holding `label/`, `seg/` and `squig/` |
| `--out` | required | where the tables go |
| `--length` | 1024 | points in the resampled DeePlexiConPlus input |
| `--image` | 224 | points in the PAA vector DeePlexiCon's GASF is built from |
| `--min-len` | 1000 | shortest barcode cut kept, in samples |
| `--procs` | 4 | runs prepared in parallel |

Each table holds both inputs, cut from the same reads, so every arm of the benchmark sees the same
data.

### train

```
deeplexiconplus train --arch dpcp --data tables/*.npz --out runs/dpcp_s0 --seed 0
```

| Option | Default | Meaning |
|--------|---------|---------|
| `--arch` | required | `dpcp` (DeePlexiConPlus), `dpc` (DeePlexiCon), `dpcp_paa` or `dpcp2d`, see below |
| `--data` | required | tables written by `prepare` |
| `--out` | required | output folder |
| `--min-reads` | 4000 | barcodes with fewer reads are left out |
| `--n-train`, `--n-val`, `--n-test` | 3000, 500, 500 | reads per barcode in each part of the split |
| `--epochs` | 25 | |
| `--bs` | 256 | batch size |
| `--lr` | 0.001 | peak learning rate of the one-cycle schedule |
| `--seed` | 0 | seeds the split and the weights |

The split is by read, stratified by barcode, as in the original DeePlexiCon evaluation. The
validation reads pick the epoch, and the test reads are scored once at the end. Reads from one
sequencing run can fall in both training and test, so a test score here says how well the model
separates barcodes within the runs it was trained on, not how it carries to a new run.

The output folder holds:

- `model.pt`, the checkpoint `dmux` reads
- `record.json`, with the arguments, software versions, device, per-epoch history, test accuracy,
  accuracy and read recovery at a range of confidence cuts, and timings
- `split.npz`, the read IDs in each part of the split
- `test_prob.npy`, the class probabilities for every test read, so any metric can be recomputed

## Training data

`data/` holds the read IDs and labels of the original DeePlexiCon training, validation and test
sets, and `refs/` the reference sequences those reads were mapped to. The barcode labels come from
mapping each read's RNA to the construct ligated to its barcode, then keeping only reads that map
uniquely at MAPQ 60. `data/README.md` describes the process.

## The benchmark

`bench/` compares four arms on the same reads, classes and split for each seed:

| Arch | Input | Network |
|------|-------|---------|
| `dpc` | 224-point PAA vector, then a 224 x 224 GASF image | 2D ResNet-20 v2 (DeePlexiCon) |
| `dpcp` | barcode cut resampled to 1,024 points | 1D ResNet-18 (DeePlexiConPlus) |
| `dpcp_paa` | the same 224-point PAA vector `dpc` uses, no GASF | 1D ResNet-18 |
| `dpcp2d` | 1,024 points, a learned dense layer to 224 x 224 | 2D ResNet-18 |

`dpcp_paa` separates the effect of dropping the image transform from the effect of the longer
input. `dpcp2d` was dropped after it came last at seed 0.

```
bench/run_bench.sh <table dir> <out dir> [epochs] [seeds...]
python bench/summarise.py <out dir>/*/record.json
python bench/confusion.py <table dir> <run dir> [<run dir> ...]
python bench/plot_confusion.py out.png "title A" a.csv ["title B" b.csv ...] [--annotate]
```

`summarise.py` builds the results table from the `record.json` files alone, and `confusion.py`
rebuilds each run's confusion matrix from its saved test probabilities and checks it against the
record.

## Layout

```
deeplexiconplus/   the package: io, segment, transforms, models, prepare, train, cli
bench/             the benchmark runner and the scripts that summarise it
tests/             checks against the original code (segmenter, GASF, resampling)
legacy/            the original DeePlexiCon: scripts, notebooks, Keras models, README
docs/              the original DeePlexiCon documentation site
models/            the original DeePlexiCon Keras models used by legacy/deeplexicon.py
data/, refs/       the original training read lists and reference sequences
```

Run the tests with:

```
pip install -e ".[check]"
pytest
```

## Citing

DeePlexiConPlus has no paper of its own yet. Please cite DeePlexiCon:

Smith MA\*, Ersavas T\*, Ferguson JM\*, Liu H, Lucas MC, Begik O, Bojarski L, Barton K, Novoa EM.
Molecular barcoding of native RNAs using nanopore sequencing and deep learning.
*Genome Research* 30(9):1345 to 1353 (2020). https://doi.org/10.1101/gr.260836.120

## Licence

MIT, as for DeePlexiCon. See `LICENSE`.
