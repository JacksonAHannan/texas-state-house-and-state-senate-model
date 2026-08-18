# 2026 political-environment snapshot

Snapshot ID: `TX-ENV-20260817`
Evidence cutoff: 2026-08-17 (America/Chicago)

## Central estimate

The central national environment is **D+7.268 percentage points** on the
two-party generic congressional ballot. Relative to the certified 2024
presidential national Democratic margin of **D-1.500344**, the implied national
movement feature is **D+8.768603**.

This is an input snapshot, not an election prediction. The cross-poll sample
standard deviation is **5.383953 points**, which is retained as a conservative
measure of current methodological disagreement. The forecast should continue to
show alternative environments rather than presenting D+7.268 as certain.

## Construction

The snapshot uses the latest available national generic-ballot result from four
distinct pollster organizations with fieldwork ending between July 12 and
August 10. Each pollster receives equal weight so that the high-frequency
Economist/YouGov series cannot dominate the estimate.

For every poll:

`two-party D margin = 100 × (Democratic % - Republican %) / (Democratic % + Republican %)`

The central estimate is the arithmetic mean of those four margins. It is
exactly reconstructible as the sum of `weighted_margin_component` in
`config/2026_political_environment.csv`.

| Pollster | Population | D | R | Two-party margin |
|---|---:|---:|---:|---:|
| Economist/YouGov | Adult citizens | 40 | 32 | D+11.111 |
| Emerson | Likely voters | 53 | 42 | D+11.579 |
| Echelon Insights | Likely electorate | 50 | 44 | D+6.383 |
| Harvard CAPS/Harris | Registered voters | 50 | 50 | Even |

## Source evidence

- Economist/YouGov, August 7-10 toplines, question 23:
  https://d3nkl3psvxxpe9.cloudfront.net/documents/econtoplines_UPccajD.pdf
- Emerson College Polling, July 19-20 release and methodology:
  https://emersoncollegepolling.com/july-2026-national-poll-democrats-with-11-point-generic-ballot-advantage/
- Echelon Insights, July 9-13 toplines, questions 13-14:
  https://echeloninsights.com/hubfs/_Media%20for%20Insights%20Blog/July%202026%20Voter%20Omnibus%20Topline%20-%20External.pdf
- Harvard CAPS/Harris, July 11-12 key results, question CON2026B:
  https://harvardharrispoll.com/wp-content/uploads/2026/07/HHP_Jul2026_KeyResults.pdf

## Deliberate exclusions

Presidential approval is diagnostic but not separately combined with the
generic ballot because both measure much of the same national environment and
there is no validated conversion coefficient in this model. Texas candidate
polls are also excluded: they mix candidate-specific effects with environment,
whereas this feature is intended to match the historical national House-vote
movement definition.

Refresh the snapshot when a new pollster releases qualifying national
generic-ballot data, and always before a forecast publication.
