# Early battery cycle-life prediction on BatteryLife: reproduction and DQNet

Code, notebooks, logs and per-run results for the manuscript
"Differential capacity curves improve early cycle-life prediction across battery chemistries:
reproducing and extending the BatteryLife benchmark" (A. Tanweer, M. A. B. Ahmed, Air University).

## Contents
- `phase1_reproduction/`: Kaggle notebooks that reproduce CPMLP and CPTransformer (BatteryLife, KDD 2025)
  with the authors' code (commit 3b17bb5), data release v4, hyperparameters and seeds. `CHANGES.md` lists every change (K1-K10).
- `phase2_notebooks/`: DQNet on BatteryLife v12. `P2_00` builds features (CPU), `P2_02` trains DQNet and ablations
  (main model; GPU T4 x2), `P2_01` is the first round (encoder comparison), `P2_03` reruns the authors' CPMLP on v12.
- `phase2_src/`: the Python code inside the notebooks (`build_features.py`, `dqnet2.py` = final model, `dqnet.py` = round 1).
- `results/`: Kaggle logs and per-run CSVs for both phases.
- `make_figures.py`, `make_tables.py`: rebuild the manuscript figures, tables and statistics from `results/phase2`.

## Data
BatteryLife processed data, CC BY 4.0: v4 https://doi.org/10.5281/zenodo.14969822, v12 https://zenodo.org/records/21149533.
Original code: https://github.com/Ruifeng-Tan/BatteryLife.

## Reproduce the figures
    pip install numpy scipy matplotlib
    python make_figures.py results/phase2 <output_folder>
    python make_tables.py results/phase2
