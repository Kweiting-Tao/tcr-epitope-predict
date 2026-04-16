# Getting Started: Local Testing Guide

This guide walks you through testing the pipeline step-by-step on your local Mac.
Each step has expected output — verify before moving to the next.

## Prerequisites

You already have a micromamba environment `tcr` with most dependencies. We need to add a few packages.

## Step 0: Setup Environment

```bash
# Navigate to the new project
cd tcr-epitope-predict

# Activate your existing micromamba environment
micromamba activate tcr

# Upgrade setuptools first (needed for editable install)
pip install --upgrade setuptools wheel

# Install additional packages needed by the new project
pip install pyro-ppl fair-esm stitchr umap-learn hdbscan

# Install the project as editable package
pip install -e .

# Verify CLI is available
tcr-predict --help
```

**Expected output:**
```
Usage: tcr-predict [OPTIONS] COMMAND [COMMAND1 [ARGS]...]...
  TCR-Epitope Binding Prediction Pipeline.
Options:
  -c, --config TEXT  Path to YAML configuration file.
  -v, --verbose      Enable debug logging.
  --help             Show this message and exit.
Commands:
  clean      Clean, filter, and integrate data from multiple databases.
  download   Download raw data from public TCR databases.
  embed      Generate sequence embeddings using multiple methods.
  evaluate   Benchmark and compare model predictions.
  predict    Train and evaluate ML models.
  run-all    Execute the full pipeline end-to-end.
  stitchr    Reconstruct full-length TCR sequences using Stitchr.
```

---

## Step 1: Data Cleaning (already verified)

Copy your existing raw data into the new project:

```bash
# Link your existing raw data (no need to re-download)
ln -s ../../data/raw data/raw

# Or copy if you prefer:
# cp -r ../../data/raw/* data/raw/
```

Then run the cleaning step:

```bash
tcr-predict clean -i data/raw -o data/processed
```

**Expected output:**
```
Cleaning VDJdb data: ~68849 rows
VDJdb after cleaning: ~32195 paired human entries
Cleaning McPAS data: ~40731 rows
McPAS after cleaning: ~36474 entries
Merged: ~33125 paired filtered records
Unique epitopes (>=10 TCRs): ~65
Saved: data/processed/paired_tcr_epitope.tsv
Saved: data/processed/training_data.tsv
```

**Verify files created:**
```bash
ls -lh data/processed/
# Should see: paired_tcr_epitope.tsv, training_data.tsv, statistics/, integration_summary.json
cat data/processed/integration_summary.json
```

**Verify statistics plots:**
```bash
ls data/processed/statistics/
# Should see: 7 PNG files + summary.json
open data/processed/statistics/top_epitopes.png  # On Mac
```

---

## Step 2: Stitchr Full-Length Reconstruction

```bash
tcr-predict stitchr -i data/processed/paired_tcr_epitope.tsv -o data/processed/tcr_full_length.tsv
```

**Expected output (if stitchr is installed):**
```
Using thimble for batch stitchr processing
Thimble batch complete: data/processed/tcr_full_length.tsv
```

**If stitchr fails** (missing IMGT data or version issues):
```
Stitchr not available. Using CDR3 sequences as fallback.
```
This is OK — the pipeline continues with CDR3 sequences. You can install stitchr later.

**Verify:**
```bash
head -2 data/processed/tcr_full_length.tsv | cut -f1-8
# Should see columns including TRA_full, TRB_full
wc -l data/processed/tcr_full_length.tsv
# Should be ~33126 (header + 33125 data rows)
```

---

## Step 3: Sequence Embedding

```bash
tcr-predict embed -i data/processed/tcr_full_length.tsv -o data/results/embeddings --target both
```

**Expected output:**
```
Loaded ~33125 records for embedding
Embedding epitopes with blosum62
  BLOSUM62 embedding: 65 sequences -> shape (65, 20)
Embedding epitopes with esm2
  ESM-2 embedding: 65 sequences, model=facebook/esm2_t6_8M_UR50D
  [downloads model on first run, ~33MB]
  ESM-2 embedding complete: shape (65, 320)
Embedding epitopes with kmer_bow
  k-mer embedding (k=3, tfidf=True): 65 sequences -> shape (65, ~418)
...TCR alpha/beta embeddings...
Embedding pipeline complete. ~12 embeddings generated.
```

**Verify:**
```bash
ls -lh data/results/embeddings/
# Should see: epitope_blosum62.npy, epitope_esm2.npy, epitope_kmer_bow.npy
# Plus tcr_alpha_*, tcr_beta_*, tcr_paired_* files
# Plus umap_*/ directories with HTML files

# Check an embedding shape
python -c "import numpy as np; e=np.load('data/results/embeddings/epitope_blosum62.npy'); print(e.shape)"
# Expected: (65, 20)

python -c "import numpy as np; e=np.load('data/results/embeddings/epitope_esm2.npy'); print(e.shape)"
# Expected: (65, 320)
```

**View UMAP plots (interactive HTML):**
```bash
open data/results/embeddings/umap_epitope_blosum62/umap_epitope.html
open data/results/embeddings/umap_epitope_esm2/umap_epitope.html
```

---

## Step 4: Model Training & Prediction

```bash
tcr-predict predict -i data/results/embeddings -o data/results/predictions
```

**Expected output:**
```
Training models for: epi_blosum62+tcr_blosum62
  Training Logistic Regression
  LR: AUC=0.xxx, F1=0.xxx
  Training Random Forest
  RF: AUC=0.xxx, F1=0.xxx
Training models for: epi_esm2+tcr_blosum62
  ...
Training BNN: 200 epochs, hidden=[128, 64]
  Epoch 50/200, ELBO loss: xxx
  ...
  BNN: AUC=0.xxx, F1=0.xxx, Mean uncertainty=0.xxxx
Prediction pipeline complete. ~15 model evaluations saved.
```

**Expected AUC ranges (rough estimates based on literature):**
- Logistic Regression: 0.65-0.80
- Random Forest: 0.70-0.85
- BNN: 0.65-0.80

**Verify:**
```bash
cat data/results/predictions/model_results.csv | head -5
# Should have columns: model, embedding, accuracy, f1, roc_auc, mcc, ...
python -c "import pandas as pd; df=pd.read_csv('data/results/predictions/model_results.csv'); print(df[['model','embedding','roc_auc','f1']].to_string())"
```

---

## Step 5: Evaluation & Benchmarking

```bash
tcr-predict evaluate -i data/results/predictions -o results/evaluation
```

**Expected output:**
```
Loaded ~15 model evaluations
Saved ROC comparison: results/evaluation/roc_comparison.png
Saved PR comparison: results/evaluation/pr_comparison.png
Saved model comparison heatmap: results/evaluation/model_comparison_heatmap.png
Best model: RandomForest + epi_blosum62+tcr_blosum62 (AUC=0.xxx)
```

**Verify:**
```bash
ls results/evaluation/
# Should see: benchmark_summary.csv, roc_comparison.png, pr_comparison.png,
#             model_comparison_heatmap.png, best_model.json
open results/evaluation/roc_comparison.png
cat results/evaluation/best_model.json
```

---

## Step 6: Run Unit Tests

```bash
pytest tests/ -v
```

**Expected output:**
```
tests/test_cleaners.py::TestNormalizeCdr3::test_valid_sequence PASSED
tests/test_cleaners.py::TestNormalizeCdr3::test_lowercase_converted PASSED
...
tests/test_embedding.py::TestBlosumEmbedding::test_output_shape PASSED
...
XX passed in X.XXs
```

---

## Step 7: Full Pipeline (One Command)

Once all individual steps work:

```bash
tcr-predict run-all -c configs/default.yaml
```

---

## Step 8: Docker Build (for GitHub)

```bash
docker build -t tcr-epitope-predict:latest .
docker run tcr-epitope-predict:latest --help

# Full run in Docker
docker run -v $(pwd)/data:/app/data -v $(pwd)/results:/app/results \
  tcr-epitope-predict:latest run-all
```

---

## Step 9: Push to GitHub

```bash
cd tcr-epitope-predict
git init
git add .
git commit -m "Initial commit: TCR-epitope binding prediction pipeline

Reproducible pipeline for predicting TCR-epitope binding specificity
using BLOSUM62, ESM-2, k-mer embeddings with LR, RF, and BNN models.
Nextflow DSL2 workflow with Docker support."

# Create repo on GitHub first, then:
git remote add origin https://github.com/YOUR_USERNAME/tcr-epitope-predict.git
git push -u origin main
```

---

## Troubleshooting

### "ModuleNotFoundError: No module named 'xxx'"
```bash
micromamba activate tcr
pip install <missing-package>
```

### Stitchr fails with IMGT data error
```bash
# Stitchr needs IMGT germline data
stitchr -h  # Check if installed
# If missing: pip install stitchr
# The pipeline automatically falls back to CDR3-only if stitchr unavailable
```

### ESM-2 very slow / out of memory
Edit `configs/default.yaml`:
```yaml
embedding:
  epitope:
    methods:
      - name: "esm2"
        params:
          model_id: "facebook/esm2_t6_8M_UR50D"  # smallest model
          batch_size: 32  # reduce if OOM
```

### BNN training very slow
Edit `configs/default.yaml`:
```yaml
models:
  bayesian:
    bnn:
      num_epochs: 100  # reduce from 200
      hidden_dims: [64, 32]  # smaller network
```
