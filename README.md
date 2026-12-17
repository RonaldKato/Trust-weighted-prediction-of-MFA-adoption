# Trust-weighted MFA adoption: analysis that produced every number in the manuscript

Reproduce (about 47 minutes on 2 CPU cores):
    pip install -r requirements.txt
    python trust_mfa_pipeline.py --data FinScope-2023_Dataset_Final.csv --out results

results/results.json holds every reported value; results/table_*.csv and results/figures/ hold the
tables and 300-dpi figures. Seed 42.

Codings verified against the data (see CONFIG at the top of the script):
- Attitude items (h1_1_x, km1_1_x): 1 = agree, 2 = disagree, 3 = don't know.
- Channel-usage items (h2_2_x): 1 = yes, 2 = no, blank = not asked (treated as no).
- Outcome: adopter if more than half of h1_1_6, km1_1_3, km1_1_7 (agree) and h2_2_5, h2_2_8 (yes) are positive.
- Trust score: h1_1_7, km1_1_4, km1_1_5, scored disagree = 1, don't know = 0.5, agree = 0.
- Outcome items are never used as predictors. Mapped items l3_1_6 and c8_1_2 are not in the data file.

Comparison with alternative weighting strategies (Section 3.3, Table 9, Figure 5), about 6 minutes:
    python compare_strategies.py FinScope-2023_Dataset_Final.csv
Writes results/compare_strategies.json and results/compare_strategies_runs.csv (5 seeds x 4 noise rates x 4 strategies).
