# Dataset provenance
`randhie.csv` is an unchanged copy of the RAND Health Insurance Experiment subset packaged with statsmodels. Its documentation explicitly states: “This is in the public domain.”
Source documentation: https://www.statsmodels.org/v0.14.6/datasets/generated/randhie.html
Original data collected by RAND Corporation; statsmodels attributes the subset to Cameron and Trivedi (2005), Microeconometrics: Methods and Applications.
No personal identifiers are included. This is historical data; do not use for clinical or insurance eligibility decisions.
The original file is retained unchanged. `analysis.py` samples 5,000 rows and excludes `physlm` and `disea` from modelling because their observed values disagree with the published descriptions. The target is derived from `mdvis`.
