# Texas data inventory and authority policy

## Minimum historical CMO

1. Certified general-election candidate totals for Texas House and Senate.
2. Same-cycle statewide-office results and prior presidential results.
3. Candidate identity, party, contest status, incumbency, and Senate schedule.
4. Election-specific precinct/VTD geography and applicable legislative plans.
5. Census block population and ACS race/education estimates.

The canonical key is `(cycle, chamber, district, candidate_id)`. A district
universe row exists independently of whether an election was scheduled.
`not_scheduled`, `uncontested`, `missing_source`, and an observed zero are
different states.

## 2026 forecast

The minimum prospective product requires a certified 2026 ballot roster, the
legally applicable plans, 2024 presidential votes allocated to those plans,
current incumbency, an explicitly dated political-environment snapshot, and
forward-error estimates. Unavailable values remain missing.

## Optional layers

- Texas Ethics Commission fundraising, expenditure, cash, and loan data.
- Candidate websites, biographies, endorsements, and prior CMO.
- CES/YouGov demographic polling transfer and historical polling snapshots.

## Canonical TEC tables

- `bridge_candidate_tec_filer`: one candidate-cycle row per SOS/canvass candidate,
  including the resolved TEC filer ID, match method, and unresolved status.
- `fact_tec_candidate_report`: the applicable historical eight-day/final report
  or 2026 July semiannual report. Missing reports remain null and carry an
  explicit reason; they are never converted to zero.
- `bridge_tec_spac_candidate`: TEC-maintained SUPPORT, OPPOSE, and ASSIST links.
  These links are relationship evidence only and committee money is not
  attributed to the candidate.

The warehouse build reads versioned staging exports from the people/finance
pipeline and publishes all three tables atomically with the election warehouse.

## Authority

Official SOS canvasses outrank normalized third-party returns. Texas
Legislative Council plans and equivalency files outrank inferred geometry.
Sources coexist in the warehouse; lower-authority observations are useful for
bootstrap and reconciliation but never silently replace official facts.

## Redistricting Data Hub

The RDH 2024 VTD and 2020-block products are both retained. The block product is
canonical for derived 2024 candidate totals and presidential allocation; all
205 legislative candidate fields reconcile exactly to the VTD product. Official
TLC PLANH2316 and PLANS2168 block equivalencies assign all 668,757 blocks to the
150 House and 31 Senate districts. The block-derived presidential margins also
reconcile to TLC district workbooks to floating-point precision.

RDH block CVAP is aggregated directly. ACS race and education are block-group
marginals, so split block groups are allocated using block-level CVAP weights;
the method is labeled in every district row. These sources support nonwhite and
race-group shares plus overall college share, not a joint white-college measure.
Equivalent historical-cycle inputs are still needed before demographics can be
used in the cross-cycle CMO regression.
