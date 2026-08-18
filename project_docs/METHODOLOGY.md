# Modeling methodology

Historical Candidate Margin Overperformance follows the Alabama model's layered
design.  The race-level target is:

`raw overperformance = legislative Democratic two-party margin - state top-ticket Democratic margin`

The state top-ticket margin is the simple district-level mean of the available
Texas executive contests (Governor, Lieutenant Governor, Attorney General,
Comptroller, Land Commissioner, Agriculture Commissioner, and Railroad
Commissioner). President is never included in that average. Office-level inputs
are published in `district_top_ticket_offices.csv`, including D/R votes and the
resulting margin, so the aggregate can be reconstructed.

The headline Total CMO model explains raw overperformance with current and prior
presidential margin, presidential trend, demographics, national-environment
movement, and chamber. It deliberately excludes candidate-derived incumbency
and finance: those variables are evaluated in separate predictive and
resource-adjusted layers so that Total CMO remains a candidate performance
measure rather than a control for candidate strength.

Validation must include random folds, district-grouped folds, leave-cycle-out,
and expanding-window forward tests. The latest complete cycle is held out
during development. A candidate layer is eligible for the prospective model
only when it improves both mean and latest-cycle forward MAE relative to the
direct baseline.

The 2026 forecast is a separate baseline-first product:

`allocated 2024 presidential margin + environment movement + promoted layers`

CMO is not a causal candidate effect. Candidate scores are sign reversals
within a race and therefore zero-sum.
## Expanded historical specifications

Forward tests reconstruct legislative margin as state top-ticket margin plus
predicted overperformance. They compare that result with zero-CMO state-ticket
and presidential baselines. A residual layer is promotable only when it improves
both mean expanding-window error and the latest-cycle holdout, with at least
three forward test cycles. The current headline residual does not qualify, so
published 2026 scenarios remain direct-baseline forecasts.

National-environment movement is the change in national Democratic two-party
margin from the preceding presidential election to the current presidential
popular vote in presidential years, or to the national U.S. House popular vote
in midterms. Values and provenance are versioned in
`config/national_environment.csv`.

Historical demographics use the newest ACS five-year vintage available before
each election. The 2012 cycle uses 2011 tracts because the 2011 ACS API does not
support block groups; later cycles use block groups. Source geographies are
assigned by representative point and the approximation is retained in output.

Legislative returns for 2012-2018 now come from archived Texas SOS county race
tables. Every published `ALL COUNTIES` candidate total reconciles exactly to its
county rows; older district pages without that row use the direct county sum.
The 2020, 2022, and 2024 warehouse returns use the SOS Official Canvass Report
workbooks, reconciled against their county canvass workbooks. In 2022, 59
uncontested legislative candidates declared elected appear only in the official
report with zero canvass votes; these are retained as official unopposed records.
Thus all modeled legislative returns from 2012 through 2024 now use official SOS
sources rather than OpenElections.

## 2026 snapshot

The candidate universe comes from Texas SOS election 53815. Finance is the TEC
July 15, 2026 semiannual snapshot. Candidates are resolved through the full TEC
database using filer ID, filing-time or registry office/district, and normalized
name; 297 of 323 candidates have an applicable July report. Unmatched finance is
missing, never zero. The neutral and
plus/minus-five-point environments are explicit scenarios, not polling claims.

The historical finance sensitivity uses TEC cash on hand from the 8-day
pre-general report for every cycle from 2012 through 2024. Filer IDs resolve
2,030 of 2,098 candidate-cycle rows and 1,242 of 1,775 historical candidate rows
have an applicable report. Ambiguous and unmatched candidates remain missing.
The race feature is `log1p(D cash) - log1p(R cash)`. It is kept
out of headline Total CMO and evaluated only as `finance_adjusted`. Replacing
surname-only 2024 records with the SOS canvass restored full candidate names, so
finance validation now includes the 2024 holdout.

With official returns through 2024, the finance-adjusted sensitivity clears the
historical forward-validation gate. It is not yet applied prospectively because
the historical feature is the 8-day pre-general cash-on-hand report, whereas the
available 2026 finance snapshot is July and has incomplete candidate matching.
The TEC SPAC index is exported as a separate candidate/committee relationship
table. SUPPORT, OPPOSE, and ASSIST links are never attributed to candidate cash,
because they do not establish candidate control. Promotion into the forecast
therefore awaits the comparable October 2026 filing.
