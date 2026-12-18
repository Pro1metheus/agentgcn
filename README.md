# AgentGCN

**AgentGCN: A Multi-Agent Graph Convolutional Framework for Leak-Resistant Neuroimaging Classification**

## Structure

- `src/` — Deterministic, seeded Python modules (`data.py`, `splits.py`, `baseline.py`)
- `tests/` — Leakage unit tests (`test_leakage.py`)
- `notebooks/` — Lightweight inspection notebooks (`00_gpu_check.ipynb`, `01_baseline.ipynb`)
- `configs/` — YAML experiment configurations (`abide.yaml`)
- `results/` — Metrics and logs (gitignored)

## Setup & Checks

```powershell
.venv\Scripts\activate
python -m unittest discover -s tests -v
python src/baseline.py
```

## First Baseline (ABIDE I, CPAC AAL, N=1035)

Leak-free `Pipeline(StandardScaler -> SelectKBest(f_classif, k=1000) -> Classifier)` evaluated on `6,670` upper-triangle correlation features (`DX_GROUP` recoded to `1=ASD`, `0=Control`):

| Model | Eval | Accuracy | ROC-AUC | Sensitivity | Specificity | Fold Acc Std |
|---|---|---:|---:|---:|---:|---:|
| LogReg | 10-fold pooled | 0.6271 | 0.6755 | 0.6119 | 0.6415 | 0.0396 |
| LogReg | LOSO pooled | 0.6357 | 0.6802 | 0.6634 | 0.6094 | 0.0736 |
| LinearSVC | 10-fold pooled | 0.6019 | 0.6601 | 0.5842 | 0.6189 | 0.0398 |
| LinearSVC | LOSO pooled | 0.6280 | 0.6698 | 0.6475 | 0.6094 | 0.0783 |

- **Site confound check:** Predicting `SITE_ID` (20 sites) from connectivity features under 10-fold CV reached **85.51% accuracy** (balanced accuracy **79.83%**) vs. 16.91% majority-site (`NYU`) and 5.00% uniform chance — confirming strong site effects and motivating ComBat + LOSO evaluation.
- **Per-site LOSO instability:** Cross-site accuracy std nearly doubled compared to 10-fold CV (`0.0736` vs. `0.0396`), ranging from `46.67%` (`SBL`) and `55.43%` (`NYU`, largest site) / `55.77%` (`MAX_MUN`, AUC `0.5000`) up to `76.47%` (`UM_2`).
