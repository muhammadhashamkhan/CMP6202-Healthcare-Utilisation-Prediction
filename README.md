# Historical outpatient healthcare utilisation classification
CMP6202 worked project example (not a clinical decision system).

## Problem
Classify historical records as four or more outpatient doctor visits (`1`) or fewer than four (`0`). The threshold is an analytical choice, not a clinical standard. Data source: RAND HIE public-domain subset; see `data/SOURCE.md`.

## Run
Extract the project, open a terminal inside its folder, and use Python 3.13 (the version used for this run) or a compatible Python version.

```sh
python -m pip install -r requirements.txt
python analysis.py
python -m unittest -v
```

The script saves charts, CSV metrics, split records, predictions, search results and JSON diagnostics into `outputs/`. It does not need network access after dependencies are installed. The saved run and test logs are included. Exact floating-point results may vary slightly by platform. The data file remains unchanged.

## Method
Random sample of 5,000 rows (seed 42); holdout and five-fold model tuning use stratified groups based on all seven retained predictors, so identical feature profiles never cross partitions. Without person or family identifiers this does not ensure independence of people. Repeated rows are retained because their provenance is unknown. The two documented-but-inconsistent columns are excluded, rather than silently reinterpreted. Dummy, scaled logistic regression and random forest are compared using balanced accuracy; additional accuracy, precision, recall, F1 and ROC-AUC are provided. The best model is selected from training CV only. The test-set feature importance is diagnostic, not a further selection step.

## Files
- `analysis.py`: experiment and plotting
- `test_analysis.py`: tests for labels, grouping and saved metrics
- `data/`: raw dataset and provenance
- `outputs/`: reproducible results
- `requirements.txt`: tested dependency versions
- `run.log`, `tests.log`: executed results

## Limitations and attribution
Historical US data does not establish current performance, causation or clinical need. The dataset is a subset without dates, person IDs, or reliable timing of all predictors. Do not deploy for healthcare access decisions. OpenAI ChatGPT (2026) assisted with the code, validation, plots and accompanying report draft. Students must reproduce results, understand the method, write their own reflection, cite assistance and follow their institution's assessment requirements. Do not claim independent authorship of this worked example.
