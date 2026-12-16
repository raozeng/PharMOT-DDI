# PharMOT-DDI

**PharMOT-DDI: Motif Partial Optimal Transport and Directed Pharmacokinetic–Pharmacodynamic Role-Crossing for Drug–Drug Interaction Prediction**

Official open-source repository containing the complete reproducible PyTorch codebase, controlled ablation suite, nine same-protocol SOTA baseline implementations, full local raw and pre-processed benchmark datasets, deterministic five-fold partition protocols, **all 201 GPU-trained checkpoints** (`.pt` and `.pth`), and SHA-256 locked experimental results.

---

## Model Architecture

![PharMOT-DDI Architecture](assets/fig1_model_architecture.png)

PharMOT-DDI is a compact, zero-pretraining multi-source fusion architecture (**16.12M** trainable parameters on DrugBank; **16.13M** on TWOSIDES) unifying:

1. **Five Leak-Free Single-Drug Modalities & Cross-Fitted Pharmacological Bridge**: Electronic molecular graphs, BRICS functional motifs, physicochemical descriptors, multi-scale fingerprints, and fold-isolated five-fold cross-fitted ridge imputation of ChEMBL/DrugCentral single-drug targets, enzymes, and transporters (zero pair-level DDI leakage).
2. **Bidirectional Global–Local Interaction (GLI) Graph Encoder**: Three-layer GINE backbone co-evolving atomic electronic states, motif-boundary edges, and global context.
3. **Spectral Prototype Relation Conditioner & Four Calibrated Interaction Experts**:
   - Global directed bilinear + FiLM interaction expert
   - Relation-conditioned **Motif Dustbin Partial Optimal Transport** (actively diverting inert scaffolds into an explicit dustbin channel)
   - Directed **Pharmacokinetic (PK) effector–substrate** and symmetric **Pharmacodynamic (PD)** role-crossing expert
   - Strictly leave-one-drug-out five-view kernel-ridge (**KR-LOO**) partner neighborhood propagation
4. **Endpoint-Masked Running-Bank Calibration & Context-Aware Soft Gate**: Prevents transductive cold-start logit-shift collapse and smoothly rebalances all four experts across warm-start (`S0`), single-cold (`S1`), and double-cold (`S2`) regimes within a single unified model.

---

## Locked Five-Fold Benchmark Results

All metrics below are five-fold mean $\pm$ std (%) from `results/locked_facts.json` under strictly leak-free unordered-pair (`drug-corruption-fivefold-v2`) and pair-free (`twosides-pair-clean-fivefold-v1`) splits.

| Model | Venue | DrugBank Warm (`S0`) Acc | DrugBank One-Cold (`S1`) Acc | DrugBank Two-Cold (`S2`) Acc | TWOSIDES Warm Acc |
| :--- | :--- | :---: | :---: | :---: | :---: |
| SSI-DDI | *Brief. Bioinform.* 2021 | 95.87 ± 0.10 | 73.32 ± 1.05 | 64.32 ± 0.75 | 94.74 ± 0.17 |
| GMPNN-CS | *Brief. Bioinform.* 2022 | 97.41 ± 0.07 | 71.85 ± 1.18 | 62.32 ± 1.80 | 94.96 ± 0.12 |
| SA-DDI | *Chem. Sci.* 2022 | 97.05 ± 0.13 | 73.95 ± 1.09 | 64.13 ± 1.62 | 94.67 ± 0.20 |
| DSN-DDI | *Brief. Bioinform.* 2023 | 96.21 ± 0.12 | 74.41 ± 0.85 | 64.17 ± 1.15 | 95.15 ± 0.15 |
| MeTDDI | *Nat. Mach. Intell.* 2024 | 97.83 ± 0.07 | 73.66 ± 1.63 | 63.93 ± 1.71 | 94.63 ± 0.16 |
| SumGNN | *Bioinformatics* 2021 | 97.88 ± 0.06 | 50.79 ± 0.11 | 51.40 ± 0.59 | 94.68 ± 0.13 |
| MRCGNN | *AAAI* 2023 | 98.26 ± 0.06 | 51.11 ± 0.55 | 50.21 ± 0.21 | 94.70 ± 0.11 |
| EmerGNN | *Nat. Comput. Sci.* 2023 | 97.68 ± 0.09 | 55.71 ± 0.46 | 50.62 ± 0.34 | 94.15 ± 0.09 |
| TIGER | *AAAI* 2024 | 97.91 ± 0.04 | 60.86 ± 2.02 | 52.98 ± 1.11 | 94.60 ± 0.20 |
| **PharMOT-DDI (Ours)** | **Proposed (Zero Pretraining)** | **98.48 ± 0.07** | **81.58 ± 1.49** | **72.75 ± 1.88** | **95.35 ± 0.17** |

- Against the heavier ChemBERTa-77M-MTR pretrained variant (`results/chemberta_comparison/`), zero-pretraining PharMOT-DDI improves accuracy across all four tasks (`+0.06%` DrugBank Warm, `+0.24%` One-Cold, `+0.72%` Two-Cold, `+0.05%` TWOSIDES Warm) with zero external language-model parameters.

---

## Repository Structure

```text
PharMOT-DDI/
├── pharmot_ddi/                 # Core PharMOT-DDI model (dataset.py, model.py, train.py, test.py, run.py)
├── ablation/                    # Controlled 9-variant DrugBank One-Cold ablation suite (CLI F0-F4 = paper C0-C4; M1-M4)
├── baselines/                   # 9 same-protocol SOTA baselines (prepare_data.py .. run_all.sh)
├── scripts/
│   ├── extract_interpretability_and_cases.py  # Reproduces Fold-1 regime-wide interpretability from saved checkpoints
│   ├── extract_detailed_cases.py              # Reproduces Fold-1 BRICS Partial OT plans & baseline case probabilities
│   └── generate_all_figures.py                # Reproduces all publication figures and LaTeX tables from locked_facts.json
├── data/
│   ├── raw/                     # DrugBank, TWOSIDES Top-200, and single-drug ChEMBL/DrugCentral KBs (5 files)
│   └── processed/               # Pre-processed full graph tensors (drugbank.pt, twosides.pt, dataset_manifest.json)
├── protocols/                   # Deterministic DrugBank split caches (4 .npz files; remaining folds regenerate deterministically)
├── checkpoints/
│   ├── best.pth                 # Canonical best baseline checkpoint (3.02 MB)
│   ├── pharmot_ddi/             # All 20 GPU-trained PharMOT-DDI fold checkpoints (.pt: 15 DrugBank + 5 TWOSIDES)
│   └── sota_baselines/          # All 180 GPU-trained SOTA baseline fold checkpoints (.pth: 9 models x 4 tasks x 5 folds)
├── results/
│   ├── locked_facts.json        # SHA-256 locked master experimental metrics & provenance
│   ├── metrics_summary.json     # Aggregated metrics across PharMOT-DDI, ablations, ChemBERTa, and 9 SOTA baselines
│   ├── checkpoint_inventory.json
│   ├── interpretability_and_cases.json
│   ├── results_main_v10.csv
│   ├── pharmot_ddi/             # Per-fold CV configs, manifests, and summaries (DrugBank & TWOSIDES)
│   ├── ablation/                # 45-fold ablation results, variant summaries, and CSV/Markdown tables
│   ├── sota_baselines/          # 180 per-fold JSON runs, summary tables, integrity report, and training logs
│   ├── chemberta_comparison/    # ChemBERTa-77M-MTR comparison archive
│   └── latex_tables/            # Publication-ready booktabs LaTeX tables (Tables 1-5)
├── assets/
│   ├── fig1_model_architecture.png
│   └── fig1_model_architecture.pdf
├── MANIFEST_SHA256.json         # Complete SHA-256 checksums for all 201 checkpoints and 13 data/protocol files
├── requirements.txt
├── .gitattributes               # Git LFS rules for files > 100 MB
└── LICENSE
```

---

## Installation

Python 3.10+ and PyTorch 2.1+ (with CUDA for GPU training) are recommended:

```bash
git lfs install
git clone https://github.com/raozeng/PharMOT-DDI.git
cd PharMOT-DDI
pip install -r requirements.txt
```

> **Note on Large Files (Git LFS):** `data/raw/twosides_top200.csv` (325.94 MB) and `data/processed/twosides.pt` (101.25 MB) are tracked via Git LFS (`.gitattributes`). Make sure `git lfs install` is run before cloning (or run `git lfs pull` after cloning).

---

## Quickstart

### 1. Evaluate Pre-Trained PharMOT-DDI Checkpoints

```bash
# DrugBank Warm-Start (Fold 1)
python3 pharmot_ddi/test.py --checkpoint checkpoints/pharmot_ddi/drugbank/task1_warm/best_fold_1.pt

# DrugBank One-Cold / Two-Cold (Fold 1)
python3 pharmot_ddi/test.py --checkpoint checkpoints/pharmot_ddi/drugbank/task23_shared/best_task2_fold_1.pt
python3 pharmot_ddi/test.py --checkpoint checkpoints/pharmot_ddi/drugbank/task23_shared/best_task3_fold_1.pt

# TWOSIDES Top-200 Warm-Start (Fold 1)
python3 pharmot_ddi/test.py --checkpoint checkpoints/pharmot_ddi/twosides/task1_warm/best_fold_1.pt
```

### 2. Train PharMOT-DDI from Scratch (Five-Fold CV)

```bash
# Full DrugBank 3-task (Warm, One-Cold, Two-Cold) 5-fold cross-validation
python3 pharmot_ddi/run.py cv --dataset drugbank --tasks all

# Full TWOSIDES Top-200 5-fold cross-validation
python3 pharmot_ddi/run.py cv --dataset twosides --batch-size 1024

# End-to-end unattended queue (DrugBank + TWOSIDES)
python3 pharmot_ddi/run.py queue
```

### 3. Run Controlled Ablation Experiments (CLI `F0`–`F4` = Paper `C0`–`C4`; `M1`–`M4`)

```bash
# Inspect all 9 ablation variants
python3 ablation/run.py list

# Run feature ablations (Table 2) or iso-feature mechanism replacements (Table 3)
python3 ablation/run.py batch --group table1
python3 ablation/run.py batch --group table2

# Export ablation summary tables
python3 ablation/run.py export-tables
```

### 4. Verify & Reproduce the Nine Same-Protocol SOTA Baselines

```bash
# Verify all 180 completed fold runs, 181 .pth checkpoints, and zero NaN/Inf
python3 baselines/test.py --verify --strict-all

# Inspect completion dashboard
python3 baselines/run.py status

# Run fast isolated CPU smoke test (does not modify data/processed/)
bash baselines/run_all.sh dry-run

# Re-train all 9 baselines on GPU (supports group1/group2/group3 multi-GPU sharding)
bash baselines/run_all.sh start all
```

### 5. Reproduce Publication Figures and LaTeX Tables

```bash
python3 scripts/generate_all_figures.py
# Outputs all figures and LaTeX tables into results/reproduced_figures/
```

---

## Integrity Verification

All **20 PharMOT-DDI `.pt` checkpoints**, **181 SOTA baseline `.pth` checkpoints**, and **12 dataset and protocol files** are checksummed in [`MANIFEST_SHA256.json`](MANIFEST_SHA256.json).

---

## Contact

For questions regarding the code, datasets, or pretrained checkpoints, please contact:

- **Rao Zeng** (Corresponding Author) — School of Artificial Intelligence & Key Laboratory of Data Science and Smart Education, Ministry of Education, Hainan Normal University, No. 99 Longkun South Road, Haikou 571158, Hainan, China. Email: [rao.zeng@hainnu.edu.cn](mailto:rao.zeng@hainnu.edu.cn)
- **Fang Fang** (Corresponding Author) — School of Information Engineering, Hainan Vocational University of Science and Technology, No. 18 Qiongshan Avenue, Haikou 571126, Hainan, China. Email: [fangf.0110@gmail.com](mailto:fangf.0110@gmail.com)

---

## License

This project is released under the [MIT License](LICENSE).
