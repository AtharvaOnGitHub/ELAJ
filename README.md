# ELAJ: Endometriosis Latent-space Analysis through Joint-study modelling

ELAJ is a 1.9-million-parameter transformer-based conditional variational
autoencoder for single-cell RNA sequencing. It reads each cell as 44
Reactome and GO pathway groups, attending within each group and then across
groups, and compresses the cell into a sixteen-dimensional latent.

It was trained on every public single-cell study of endometriosis: eleven
studies, 1,577,728 cells and 254 donors. This repository holds the code for
the paper: data collation, gene grouping, model training, and evaluation by
cross-donor agreement against nine comparison methods.

## Architecture at a glance

```
Raw counts, one token per gene of the 15,496-gene vocabulary
    │   unmeasured genes carry a learned sentinel, distinct from zero
    ▼
Domain-Specific Batch Normalisation (per-study statistics)
    │
    ▼
44 group encoders, one per pathway group (247 to 493 genes each)
    │   2 layers, 4 heads, width 32
    │   readout: CLS token + 8 pooled summaries per group  -> 396 summaries
    ▼
Cell aggregation transformer
    │   2 layers, 4 heads, width 64, learnable cell token
    ▼
16-dimensional Gaussian latent
    │
    ▼
Decoder, conditioned on study, platform and tissue (four levels)
    │   never on disease status
    ├── reconstruction head      negative binomial, per measured gene
    ├── adversarial study head   gradient reversal on the latent means
    ├── elastic cell similarity  pairwise, cosine threshold 0.8
    └── menstrual-phase head     linear, on the latent means
                                 (the only supervised label)
```

The groups run in four size buckets, each padded only to its own largest
member, which cuts the attention arithmetic spent on padding from 46.7% to
12.9%. Each group keeps its own weights.

## Cross-donor agreement

Every donor in the corpus was biopsied once, so menstrual phase, disease
status and stage are properties of the donor, not of the cell. Plain
neighbour agreement can therefore be earned by clustering each donor's cells
together. Cross-donor agreement counts only neighbours from other donors and
compares the result with a permutation null. The scorer is in
`src/endo_model/evaluation/` and is applied to ELAJ and every comparison
method by `src/scripts/benchmark_baselines.py`.

## Repository layout

```
src/
  endo_model/        the Python package: data, model, training, evaluation
  configs/           YAML configs: model/, training/, data/, experiment/
  scripts/           command-line entry points (train, evaluate, score, plot)
  tests/             pytest suite
data_collation/
  src/, configs/     the pipeline that downloads and normalises each study
  scripts/           Slurm job scripts for every step of the paper
docs/                design notes
```

## Configurations used in the paper

| config (`src/configs/experiment/`) | role |
|---|---|
| `p1_dab168_kl1.yaml` | **the reported model**: adversarial weight 168, KL weight 1, seed 24 |
| `p1_dab{7,168,336}_kl{1,30}.yaml` | the six models of the trade-off frontier |
| `a1_randgroups.yaml` | ablation: genes assigned to groups at random |
| `a1_nodns.yaml` | ablation: no unmeasured-gene sentinel |
| `a1_clsonly.yaml` | ablation: CLS-only group readout, no pooled summaries |
| `a1_nophase.yaml` | ablation: no menstrual-phase head |
| `a1_noecs.yaml` | ablation: no elastic cell similarity |
| `a1_seed42.yaml` | the reported model at a second seed |

The comparison methods are run by `src/scripts/benchmark_baselines.py` (PCA,
Harmony, Scanorama, scVI, scANVI) and `src/scripts/embed_pretrained.py`
(scGPT, Geneformer, SCimilarity and scFoundation, from their published
checkpoints).

## Reproducing the paper

The job scripts were written for a Slurm cluster with A100 80 GB GPUs.
Copy `site.env.example` to `site.env` at the repository root and set
`ELAJ_BASE` to your storage root; every job script reads it.

### 1. Environment

Python 3.12 and PyTorch 2.7.1 (CUDA 12.6) were used for the paper.

```bash
pip install -r src/requirements.txt
pip install -e src
```

### 2. Corpus

```bash
python data_collation/scripts/run_pipeline.py
```

This downloads each deposit listed in `data_collation/configs/datasets.yaml`,
harmonises gene names against HGNC, and writes one `.h5ad` per study plus
`studies.csv`. Two of the thirteen listed deposits are excluded from
training by `exclude_studies` in `src/configs/data/corpus_v1.yaml`, which
leaves the eleven studies of the paper. Accessions are in the paper's Data
availability statement.

### 3. Gene vocabulary

Gene sets and pathway hierarchies are downloaded once, on a machine with
internet access:

```bash
cd src
python scripts/build_vocabulary.py --save-gene-sets data/gene_sets.json
python scripts/build_vocabulary.py --save-hierarchy  data/hierarchy
```

Then build the 44-group vocabulary used in the paper:

```bash
sbatch data_collation/scripts/build_vocabulary_v1.sh
```

which runs `build_vocabulary.py --grouping hierarchical --cut union
--min-group-size 250 --max-group-size 500` over the corpus's genes.

### 4. Training

```bash
sbatch data_collation/scripts/train.sh p1_dab168_kl1
```

or directly:

```bash
cd src
python scripts/train.py --config configs/experiment/p1_dab168_kl1.yaml --root .
```

Donors are split 70/15/15 into training, validation and test partitions,
with every cell of a donor in one partition. Training stops early on the
validation reconstruction loss.

### 5. Scoring

```bash
sbatch data_collation/scripts/score_arm.sh p1_dab168_kl1 --runs-dir outputs/p_series
```

This runs the latent validation, the comparison against the baselines, and
the per-stage probes for one trained model.

### Tests

```bash
cd src && pytest tests/
```

Tests that need PyTorch are skipped where it is not installed. On the
cluster, `sbatch data_collation/scripts/run_tests.sh` runs the suite as a
job.

## Components not in the reported model

The package also contains components that were developed and tested but are
switched off in the reported configuration: a directional latent branch
using the Power Spherical distribution (`model.n_circular`), contrastive
cell embedding (`model.cce`) and a latent drain (`model.drain`). Their
configurations remain in `src/configs/experiment/` for reference.

## Study keys name the depositor, not the paper's first author

`src/configs/data/study_platform.csv` keys every study by the author name
as given on the archive record (GEO, ArrayExpress, CELLxGENE, CNGBdb). For
four studies that is not the first author of the paper the data belongs to:

| key in this repo | accession | paper's first author |
|---|---|---|
| `ferrero_2024` | GSE247695 | Sarsenova |
| `lin_2023` | GSE214411 | Huang |
| `wang_2022` | GSE218044 | Chen |
| `marecko_2024` | E-MTAB-14039 | Marečková |

The keys are not renamed because every scored table and cached embedding is
keyed on them. The paper's figures and its Data availability statement map
each key to its published name.

## Licence

MIT. See `LICENSE`.
