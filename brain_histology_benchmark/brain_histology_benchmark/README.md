# Benchmarking CNNs for spatial-signature prediction from brain histology

A compact, fully-runnable **regression benchmark**: given a patch of real
stained tissue, predict a **vector of spatial signatures** at that location, and
compare several convolutional architectures under one honest, leak-free
protocol. The headline metric is **per-target Pearson correlation** on a
held-out test set.

This is the student-internship-scale version of the task *"benchmarking deep
learning for spatial gene expression from brain histology, to decode brain
disease heterogeneity."* It mirrors the structure of the
[HEST-Benchmark](https://github.com/mahmoodlab/HEST) (Jaume et al., NeurIPS
2024): image patch → encoder → regress a per-spot target vector → score by
Pearson. The pipeline is written so you can point it straight at real
brain-histology tiles and, with a small loader change, at real
spatial-transcriptomics expression vectors (see
[Scaling to real data](#scaling-to-real-spatial-transcriptomics-data)).

It is a **regression** project (continuous targets, MSE loss, Pearson metric),
not classification.

---

## What it does, in one picture

> **Input:** a 64×64 RGB crop of real stained tissue.
> **Output:** a length-6 vector of spatial signatures for that crop.
> **Question it answers:** *which architecture best predicts that vector — and
> on which signatures does extra model capacity actually help?*

### The target vector

In the real Holtman-lab task this per-patch vector is **log1p gene expression**
of the top highly-variable genes measured by spatial transcriptomics at each
spot. Those expression values cannot be downloaded in this offline sandbox, so
the demo substitutes a vector of six **genuine image-derived signatures**
computed from the pixels themselves:

| target | meaning |
|---|---|
| `nuclei_count` | number of detected nuclei in the patch (cell density) |
| `hematoxylin_density` | mean nuclear-stain intensity |
| `dab_density` | mean DAB intensity — the IHC marker, the closest analog here to a measured protein/expression level |
| `mean_nucleus_radius` | mean nucleus size (morphology) |
| `nuclei_area_fraction` | fraction of patch area occupied by nuclei |
| `structure_contrast` | local texture / cellular heterogeneity |

The point of the benchmark — *can an image encoder regress a multi-dimensional
spatial signature, and how do architectures compare* — is exactly the same
whether the vector is expression or morphology. Only the source of the target
differs, and swapping it in is a few lines (below).

### Being honest about the data

* **The pixels are real.** The default dataset is
  `skimage.data.immunohistochemistry()` — a real H&E/DAB-stained human tissue
  section bundled with scikit-image — so everything runs **offline with no
  downloads**.
* **The targets are computed, not measured.** They are real quantities derived
  from the image (via colour deconvolution and a Laplacian-of-Gaussian nucleus
  detector), but they are a **stand-in for measured gene expression**, which
  needs paired ST data. Treat the nucleus detector as a noisy automatic
  annotator; the deep-learning task is identical to using human-annotated or
  ST-measured targets.
* **One source image is a real constraint.** Large public datasets (HEST-1k,
  the Allen Brain Atlas, MedMNIST, most of Zenodo) were **not reachable** from
  the sandbox, so the demo learns from many patches of a single tissue image.
  That is enough to compare architectures end-to-end and to crush a trivial
  baseline, but it is **not** a publishable result — the fix is more slides,
  which the pipeline already supports via `--data_dir`.

### No data leakage

Random crops from one image leak trivially: an overlapping pair split across
train and test turns the test score into memorisation. Two defences, matching
the real protocol:

* **`region`-level split (default, single image):** the image is tiled into
  96×96 cells; whole cells are assigned to train/val/test and every crop is
  sampled **entirely inside one cell**, so no pixel is shared across splits
  while the signature distributions stay matched.
* **`slide`-level split (auto-selected with ≥3 images):** whole images (slides)
  go to train/val/test — the standard, strict spatial-transcriptomics protocol
  that prevents a model from cheating via same-slide correlations.

The split map is saved in `figures/label_qc.png`.

---

## Results

Default run: three CNNs, real histology patches, region-level split, scored by
mean test Pearson over all six targets. A constant "predict the mean" baseline
scores **0.000** by construction — Pearson cannot be gamed by predicting the
average, which is exactly why it is the right metric here.

| model | params | mean test Pearson |
|---|---:|:---:|
| **deep_cnn** (4 conv blocks) | 106k | **0.824** |
| wide_cnn (3 blocks, wide) | 102k | 0.775 |
| small_cnn (3 blocks) | 26k | 0.756 |
| mean baseline | — | 0.000 |

All three architectures learn a strong mapping from tissue appearance to the
signature vector; **depth helps most**. The per-target plot
(`figures/per_target_pearson.png`) shows *where*: stain densities are easy
(Pearson ≈ 0.95–1.0 for every model), while **`mean_nucleus_radius` is the hard
target** — and that is where `deep_cnn`'s extra capacity pays off, roughly
doubling correlation (≈0.61) over the shallower nets (≈0.24–0.30). Surfacing a
difference like that is the whole purpose of a benchmark.

### Figures (`outputs/figures/`)

* **`benchmark_pearson.png`** — mean test Pearson per architecture (the headline).
* **`per_target_pearson.png`** — Pearson broken down by target and model.
* **`pred_vs_true_best.png`** — predicted vs. true scatter for each target, best model.
* **`training_curves.png`** — validation loss per architecture.
* **`label_qc.png`** — provenance: detected nuclei, the stain channels the
  targets come from, and the leak-free split map.

`outputs/benchmark.json` has every number; `outputs/manifest.csv` has one row
per patch (split, location, all six targets); `outputs/best_model.pt` stores the
winning model with its normalisation stats and config.

---

## Project layout

```
brain_histology_benchmark/
├── config.py      # one dataclass: targets, model set, split policy, hyper-params
├── data.py        # real pixels -> signature vectors, leak-free split, manifest
├── models.py      # model registry: small/wide/deep CNN (+ optional resnet18)
├── train.py       # training loop, early stopping, multi-target prediction
├── evaluate.py    # Pearson metrics + all figures
├── benchmark.py   # train every model, rank, save artefacts (single-process)
├── run_one.py     # train ONE model and cache it (for incremental runs)
├── assemble.py    # combine cached models into the final benchmark
├── main.py        # CLI entry point: data -> benchmark -> ranking
├── requirements.txt
├── README.md
└── outputs/
    ├── benchmark.json     manifest.csv     best_model.pt
    └── figures/*.png
```

The models share one interface (RGB patch → length-K vector) so they are
directly comparable. Each is `Conv3×3 → BatchNorm → ReLU → MaxPool` blocks →
global average pool → a small regression head. `resnet18` is in the registry as
an opt-in standard backbone; it is built from scratch here because pretrained
weights need network access that the sandbox blocks, and it is slower on CPU —
on real, larger data a *pretrained* backbone (or a pathology foundation model
such as UNI/CONCH) is exactly where the big gains appear.

---

## Install & run

```bash
python -m venv .venv && source .venv/bin/activate     # optional
pip install -r requirements.txt

python main.py                          # 3-CNN benchmark on the bundled real image
```

No GPU needed. Useful flags:

```bash
python main.py --models small_cnn deep_cnn resnet18   # add a standard backbone
python main.py --epochs 60                            # change the epoch cap
python main.py --split_mode slide                     # force slide-level splitting
python main.py --data_dir ./tiles                     # your own histology images
```

> **Tip for low-resource machines.** Running every model in one process can be
> slow on a single CPU core. `run_one.py <model> [epochs]` trains and caches one
> model at a time; `assemble.py` then builds the benchmark and all figures from
> the caches without retraining. This is how the shipped results were produced.

---

## Scaling to real spatial-transcriptomics data

This is the path from demo to the actual research task.

1. **Real brain-histology tiles, same (computed) targets.** Drop a folder of RGB
   tiles and run `python main.py --data_dir /path/to/brain_tiles`. With ≥3
   images the split automatically becomes slide-level. Retune the nucleus
   detector in `config.py` to your stain (Nissl, NeuN, …) and sanity-check it
   against `figures/label_qc.png`.

2. **Real measured gene expression (the genuine task).** With paired
   spatial-transcriptomics data (e.g. Visium `.h5ad` + a whole-slide `.svs`):
   extract a patch around each ST spot, set its target vector to the spot's
   log1p expression of the top *k* highly-variable genes, and keep the
   slide-level split. Only the target-construction in `data.py` changes — the
   models, training loop, Pearson metric, baseline, and benchmark harness are
   untouched. `openslide` and `scanpy` (commented in `requirements.txt`) read
   those formats.

3. **Stronger encoders.** Add pretrained backbones to `models.py` (a pretrained
   `resnet18`/`50`, or pathology foundation models) once you can fetch weights;
   the benchmark will rank them against the compact CNNs automatically.

---

## Caveats

* Single-image demo with computed (not measured) targets — a proof of method
  and an architecture comparison, not a validated biological result.
* The nucleus detector misses cells in dense clusters and can over-respond to
  artefacts; its outputs are a noisy teacher, so label noise sets part of the
  accuracy ceiling.
* Exact numbers shift a little with `--seed` (different cells/slides land in
  each split) and with the epoch cap.
