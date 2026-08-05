# TCR–Epitope Prediction — Reproducibility Pipeline

Research code for TCR–epitope binding prediction, built from a 22.5 ECTS UCPH MSc course project (12/12) and a later reproducibility extension. This work is **not an MSc thesis**.

The main scientific lesson is methodological: performance changed sharply when the evaluation moved from a leakage-sensitive random split to unseen-epitope and independent-dataset tests.

## Scope

| Stage | Data | Purpose |
|---|---|---|
| Original assessed project | approximately 31,900 paired TCR–epitope sequences | sequence representations, classical/deep models, grouped validation, calibration and uncertainty analysis |
| Later reproducibility extension | 60,270 positive pairs across 275 epitopes; approximately 120,540 pairs after 1:1 shuffled-epitope negatives | audit leakage, negative construction and dataset shift |
| Independent evaluation | 986 IEDB pairs | test transfer beyond the VDJdb + McPAS-TCR development data |

The stages above use different cohorts and should not be collapsed into one dataset count.

## Evaluation summary

| Evaluation regime | ROC-AUC | Interpretation |
|---|---:|---|
| Random 80/20 split | approximately 0.94 | leakage-sensitive reference; the same epitope identities can occur in train and test |
| Internal epitope-disjoint split | approximately 0.77–0.81 | single-split internal result; the held-out distribution was concentrated and is not a universal benchmark |
| External IEDB evaluation | approximately 0.49–0.52 | near chance across tested model/feature combinations; external generalisation was not established |

These values summarize the project evaluation outputs. They should not be compared directly with published headline scores unless the split, negative construction and source composition are matched.

## Pipeline

```text
VDJdb + McPAS-TCR
        │
        ├── harmonisation and paired-chain reconstruction (Stitchr)
        ├── BLOSUM62 / ESM-2 / k-mer / TCRdist-derived features
        ├── logistic regression / random forest / FastMLP / Bayesian NN
        └── random, epitope-disjoint and external evaluation
                                      │
                                      └── ranking, calibration, uncertainty and failure analysis
```

The repository contains:

- a Python package and command-line interface under `src/tcr_epitope/`;
- Nextflow workflow prototypes under `workflows/` and `main.nf`;
- Docker/Conda environment definitions;
- unit tests and GitHub Actions configuration;
- analysis notebooks, including an explicitly marked unexecuted results scaffold.

## Persisted artifact contract

Every processed row receives stable `tcr_id`, `epitope_id`, and `row_id` values. The embedding
stage writes `epitope_index.tsv` and `tcr_paired_index.tsv` next to each numerical `.npy` array;
the prediction stage joins by those identifiers and refuses ambiguous best-effort alignment.

Each stage also writes `run_metadata.json` and `artifact_manifest.tsv` with configuration,
input hashes, file hashes, and array/table dimensions. Classical fitted models are stored under
`predictions/models/`, while `predictions.tsv`, `iedb_predictions.tsv`, and
`split_assignments.tsv` retain row-level scores and the exact train/test membership. These files
are the minimum evidence needed to reconstruct a reported metric after a notebook rerun. When
the Bayesian model is enabled, its Pyro parameter-store state, architecture, scaler statistics,
seed, and configuration are stored as a `.pt` checkpoint in the same models directory.

## Research-code status

- This is a research prototype, not a clinical or production predictor.
- Raw and intermediate datasets are not committed to git.
- Some workflow paths require external databases, Stitchr, model weights or GPU resources.
- CI checks do not constitute end-to-end scientific reproduction of every reported result.
- Shuffle-epitope negatives can be easy negatives or false negatives; alternative negative construction remains an open methodological question.

## Local setup

```bash
git clone https://github.com/Kweiting-Tao/tcr-epitope-predict.git
cd tcr-epitope-predict
pip install -e .
tcr-predict --help
```

For the workflow interface:

```bash
# Use the default project configuration
nextflow run main.nf --config configs/default.yaml

# With Docker
nextflow run main.nf -profile docker

# With Conda
nextflow run main.nf -profile conda

# Stub run (validate the workflow without executing real commands)
nextflow run main.nf -profile test --skip_download -stub-run
```

The first three commands launch the workflow rather than a dry run. Exact end-to-end execution depends on locally available data and optional tools. Review `configs/default.yaml`, `nextflow.config` and the command help before running a full analysis.

## Repository map

```text
.
├── main.nf
├── nextflow.config
├── configs/
├── workflows/
├── src/tcr_epitope/
├── tests/
├── notebooks/
├── Dockerfile
├── docker-compose.yml
├── environment.yml
└── pyproject.toml
```

The exploratory notebooks, project report, slides and intermediate figures are maintained separately in the private research-workbook repository.

## Selected references

- Grazioli F et al. *Frontiers in Immunology* 13:1014256 (2022). https://doi.org/10.3389/fimmu.2022.1014256
- Lu Y et al. *Nature Methods* (published online 28 November 2025). https://doi.org/10.1038/s41592-025-02910-0
- Heather JM et al. “Stitchr: stitching coding TCR nucleotide sequences.” *Nucleic Acids Research* (2022).
- Montemurro A et al. “NetTCR-2.0 enables accurate prediction of TCR-peptide binding by using paired TCRα and β sequence data.” *Communications Biology* (2021).

## License

MIT — see [LICENSE](LICENSE).

## Author

Kuiting Tao — <kuiting.tao@gmail.com>
