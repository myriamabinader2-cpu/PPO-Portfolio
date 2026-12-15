out_main: outputs of the main run (default flags: --rf-csv DTB3.csv, no --btc-shift, no --long).

These are the files exactly as written by ppo_portfolio_revised.py (Dec 9 run). Tables 3, 3b, 4, 5, 6/6b (table_ablation_main_effects.csv)
and the SPA test (python spa_test.py out_main/test_series.npz results_revised/bench_only_series.npz) use them.

Note on the optimizing benchmarks: this run was made before the minimum-variance optimizer fix, so the MinVar row equals EW-monthly and the
risk parity / mean-variance rows differ slightly in the 3rd decimal. The benchmark rows in the paper come from the later benchmark-only run
(results_revised/bench_only_*.csv). Files with those rows merged into the main-run tables are in paper_tables_corrected_benchmarks/.
The DRL rows are identical in both versions.
