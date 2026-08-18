# Texas Basic versus Fundamentals+ tournament

Run ID: `TX-FUND-20260817`. Status: validation candidate.

The best point result is **structural_fundamentals** with mean forward MAE **5.516**. The calibrated Basic 100% transfer model scores **6.081**. Promotion requires practical mean and latest-cycle gains plus a positive paired-bootstrap lower bound.

No Fundamentals+ stage is promoted: structural Fundamentals+ improves the average and 2024 but worsens 2022 from 8.077 to 10.114 MAE. Full Fundamentals+ also worsens 2022 and its bootstrap interval crosses zero.

The 2026 extrapolation also fails a face-validity diagnostic: **58.0%** of structural adjustments hit the six-point cap and **37.6%** of full adjustments hit the nine-point total cap. That saturation means these Fundamentals+ classifications are stress-test outputs, not usable headline forecasts.

For 2026, the point classifications are: Basic 75% **67** Democratic House seats; Basic 100% **70**; Basic 125% **75**; structural Fundamentals+ **62**; and full Fundamentals+ **59**. All five views favor Democrats in **4** of the 16 scheduled Senate seats. These are tournament scenarios, not release-approved forecasts.

The Basic model uses the prior presidential district margin plus certified national movement. This is an oracle environment benchmark because the repository does not yet contain historical final A/B+ poll averages. It tests district transfer, not historical polling error.

Structural Fundamentals+ uses strongly regularized demographic main effects, swing interactions, presidential trend, chamber, and continuous plan-centroid geography, capped at six points. Race-by-education terms are explicit ecological proxies pending joint CVAP tabulations. Full Fundamentals+ adds equivalent-date finance with missingness, incumbency, and returning-candidate history; its incremental departure from the structural model is capped at three points.

No same-cycle statewide or federal outcome is used as a district feature beyond the certified national environment benchmark being evaluated. New candidates receive zero history; missing finance is imputed inside the training fold and accompanied by a missingness indicator.
