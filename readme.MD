# Beyond Morgan Fingerprints: Graph-Based Molecular Embeddings for Predicting Bacterial Inhibition

This repository contains the code and university project report for a study on predicting bacterial growth inhibition in antibacterial drug combinations using learned molecular representations.

**Paper:** [Beyond Morgan Fingerprints: Graph-Based Molecular Embeddings for Predicting Bacterial Inhibition](report/report.pdf)

## Project overview

The study investigates whether graph-based molecular embeddings can improve prediction of bacterial growth inhibition compared with Morgan fingerprints. It uses the DropArray dataset and treats the task as regression: the model receives molecular structures (SMILES), compound concentrations, and the bacterial strain, and predicts the measured growth-inhibition response.

The prediction architecture follows the permutation- and sham-invariant framework of PanThera. Compound embeddings are weighted by their concentrations and summed, then concatenated with a one-hot encoding of the bacterial strain and passed to a residual prediction network.

## Models and results

Three molecular encoders are implemented and compared:

- **GIN (graph)** — a task-specific Graph Isomorphism Network trained from scratch on DropArray.
- **3D InfoMax (3d_infomax)** — a pre-trained graph encoder used as a fixed feature extractor.
- **TrimNet (trimnet)** — a pre-trained graph encoder used as a fixed feature extractor.

Evaluation uses nine held-out-drug folds to test generalization to drugs excluded from training. In the report, GIN achieves the lowest mean MSE (**0.0345**), compared with TrimNet (**0.0731**), 3D InfoMax (**0.0755**), and the PanTheraV2 reference (**0.0420**). GIN also reaches a pooled Pearson correlation of **0.805**. Its fold-to-fold error is less stable, however, and its calibration slope (0.705) indicates predictions are less dispersed than the measured responses. These results are promising but require further validation, especially on unseen drug combinations.

See the [full report](report/report.pdf) for methodology, evaluation details, figures, discussion, and references.

## Environment

Install the project dependencies from the repository root:

~~~bash
bash installing/install.sh
~~~

The installer creates a Python 3.11 virtual environment at .venv unless VENV_DIR is set.

## Dataset

The full training run expects data/droparray_full.pt. This file is tracked with Git LFS; ensure Git LFS is installed and the object is available before running.

## Full training

Run all three models with the configuration in config/train.yaml:

~~~bash
bash scripts/run_full_training.sh
~~~

To train one model only:

~~~bash
MODELS="graph" bash scripts/run_full_training.sh
~~~

The run script uses k-fold training, keeps the configured maximum of 50 epochs with the training loop's early stopping, and stores logs, metadata, predictions, model weights, and statistics under results/full-training-runs/. It also updates results/predictions, results/trained_model_weights, and results/training_statistics to point to the latest run.

## One-epoch diagnostics

For a short one-epoch check of all supported models, run:

~~~bash
bash scripts/test_low_logging.sh
~~~

This is a diagnostic workflow and does not replace the full training run.
