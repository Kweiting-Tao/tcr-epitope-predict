# TCR–epitope prediction

Python tools and workflow prototypes for comparing sequence-based models of TCR–epitope binding. The work began as MSc project coursework at the University of Copenhagen and continued as a reproducibility extension.

My work covered data curation, feature and model comparison, grouped validation and calibration. In the later extension, I added a Python CLI, unit tests and CI configuration, and examined why internal results did not transfer to an IEDB-based evaluation set.

## Academic context

The assessed project ran from **August 2025 to March 2026**, with academic supervision from **Thomas Hamelryck and Wenning Zheng**. It covered 22.5 ECTS of project coursework. The two courses have separate grades on the Danish grading scale:

| Course | ECTS | Grade |
|---|---:|---:|
| Bioinformatics Project 1 | 7.5 | 12 |
| Individual Project in Bioinformatics | 15 | 10 |

These grades apply to the assessed coursework, not to the later software and reproducibility extension.

The related guest research affiliation at **Panum, Department of Immunology and Microbiology, University of Copenhagen**, ran from **August 2025 to March 2026**, supervised by **Wenning Zheng and Jonathan Coquet**. A follow-up repertoire analysis using TCRdist3 and UMAP was delivered in **July 2026**, with code, figures and documentation. That follow-up is part of the research background; this repository does not contain all materials from the Panum collaboration.

## Data and scope

| Stage | Data | Work |
|---|---|---|
| Assessed coursework | Approximately 31,900 paired TCR–epitope sequences | Compare sequence representations and classical/neural models; evaluate grouped splits, calibration and uncertainty |
| Later reproducibility extension | 60,270 positive-labelled pairs across 275 epitopes; 120,540 labelled pairs after adding 1:1 shuffled-epitope negatives | Examine leakage, negative construction and dataset shift |
| External evaluation | A 986-pair IEDB-based evaluation set, including constructed negatives | Test transfer beyond the VDJdb and McPAS-TCR development data |

These are different cohorts. The labelled-pair totals include constructed negatives and should not be read as counts of experimentally confirmed binding and non-binding observations.

## Evaluation summary

Internal performance depended on the split. The stronger internal scores did not carry over to the external evaluation set, where results were close to chance.

| Evaluation | ROC-AUC | What it supports |
|---|---:|---|
| Random 80/20 split | Approximately 0.94 | A leakage-sensitive reference: epitope identities can occur in both training and test data |
| Internal epitope-disjoint split | Approximately 0.77–0.81 | A single held-out-split result, with a concentrated test distribution; not a cross-validation average |
| External IEDB-based evaluation | Approximately 0.49–0.52 | External generalisation was not established across the tested model and feature combinations |

These values summarise saved project evaluation outputs. Comparisons with other studies require matching the split, source composition and negative construction. Shuffled-epitope negatives may be easy to distinguish or may include unrecognised binders, so their construction remains a limitation of the analysis.

## Code and workflows

The Python package includes data harmonisation and paired-chain reconstruction with Stitchr, BLOSUM62 and pretrained ESM-2 embeddings, k-mer and TCRdist-derived features, and model evaluation code. Implemented model options include logistic regression, random forest, FastMLP and a Bayesian neural network. An implemented option is not necessarily represented in every reported benchmark.

The repository contains:

- a Python package and command-line interface in [`src/tcr_epitope/`](src/tcr_epitope/);
- Nextflow workflow prototypes in [`workflows/`](workflows/) and [`main.nf`](main.nf);
- Docker and Conda environment definitions;
- unit tests and GitHub Actions configuration;
- analysis notebooks, including a marked, unexecuted results scaffold.

This is research code. Raw and intermediate datasets are not committed to git, and some paths need external databases, Stitchr, model weights or GPU resources. CI covers software checks; it does not reproduce every scientific result. The repository is not a validated clinical or production predictor.

## Local setup

Python 3.11 or later is required.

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

The first three commands launch the workflow rather than a dry run. Full execution depends on locally available data and optional tools. Review [`configs/default.yaml`](configs/default.yaml), [`nextflow.config`](nextflow.config) and the command help before running an analysis.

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

## Author and current research

**Kuiting Tao** · <kuiting.tao@gmail.com> · [LinkedIn](https://www.linkedin.com/in/kweiting-tao/)

I am an MSc Bioinformatics candidate at the University of Copenhagen, with graduation expected in **January 2027**. Since **August 2026**, I have been working on my MSc thesis, hosted at **DTU Health Tech** and supervised by **Morten Nielsen**. That thesis studies structure-derived features for TCR specificity and is separate from the sequence-based work in this repository.

## License

MIT — see [LICENSE](LICENSE).
