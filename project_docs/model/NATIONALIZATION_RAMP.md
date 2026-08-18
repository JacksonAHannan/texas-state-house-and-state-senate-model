# Nationalization ramp tournament

## Result

On the currently eligible 2012–2024 district-cycle panel, **flat_75** has the lowest
cycle-balanced MAE (5.030). This is a structural-baseline test, not a
complete CMO tournament: prediction equals prior comparable presidential margin plus the
scheduled share of certified national-environment movement.

| schedule        |   cycle_mean_mae |   pooled_n |   pooled_mae |   pooled_rmse |   pooled_bias |   implied_2026_weight |
|:----------------|-----------------:|-----------:|-------------:|--------------:|--------------:|----------------------:|
| flat_75         |            5.030 |        588 |        4.892 |         6.515 |        -0.058 |                 0.750 |
| dual_break_ramp |            5.070 |        588 |        4.948 |         6.585 |        -0.205 |                 1.062 |
| two_break_step  |            5.100 |        588 |        4.963 |         6.617 |        -0.294 |                 1.000 |
| flat_100        |            5.376 |        588 |        5.250 |         6.956 |        -0.587 |                 1.000 |
| no_transfer     |            5.781 |        588 |        5.606 |         7.108 |         1.528 |                 0.000 |
| flat_125        |            5.989 |        588 |        5.871 |         7.658 |        -1.115 |                 1.250 |

## Prespecified schedules

- `dual_break_ramp`: 0.25 in 2008, rises linearly to 0.75 in 2016, then to 1.00 in 2024;
  mechanical continuation is 1.0625 in 2026.
- `two_break_step`: 0.50 from 2008–2014, 0.75 from 2016–2020, and 1.00 from 2022.
- Flat schedules are controls, including the existing 75%, 100%, and 125% views.

## Interpretation limits

The panel begins in 2012. It can compare the later portions of these schedules but cannot
identify whether 2008 itself was a breakpoint. The national movement input is the certified
election environment, so results measure transfer mechanics rather than real-time polling
forecast error. The ramp should not be promoted until 2008 and 2010 legislative results are
normalized and a genuinely pre/post-2008 forward test is available.
