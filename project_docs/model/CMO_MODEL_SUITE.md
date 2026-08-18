# CMO predictive-model suite

Run ID: `TX-CMO-SUITE-20260817`. Status: validation candidate.

All preprocessing and hyperparameter selection occur inside nested expanding-cycle folds. The outer test cycle is never used to choose the model or its parameters.

The best candidate-neutral estimator is **elastic_net**, with mean forward MAE **2.624** versus **2.663** for zero CMO. Its 2024 MAE is **3.194** versus **3.197**.

No candidate-neutral model clears the practical-effect and paired-bootstrap promotion gates; the top-ticket baseline remains the production default.

Incumbency and finance families are reported as separate predictive experiments. They cannot redefine candidate-neutral CMO, and finance results are not directly transferable until the 2026 reporting cutoff is comparable.

See `cmo_suite_leaderboard.csv`, `cmo_suite_fold_metrics.csv`, and `cmo_suite_chamber_diagnostics.csv` for full results.
