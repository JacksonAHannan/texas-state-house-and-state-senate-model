# Extended nationalization breakpoint tournament

The panel now covers contested Texas legislative races from 1998 through 2024, providing
five pre-2008 cycles, five cycles from 2008 through 2016, and four post-2016 cycles.

The lowest cycle-balanced MAE is **2008_jump_2016_ramp** at **9.539**.

| schedule                  |   cycle_mean_mae |   cycles |    n |   2008_2016 |   post_2016 |   pre_2008 |
|:--------------------------|-----------------:|---------:|-----:|------------:|------------:|-----------:|
| 2008_jump_2016_ramp       |            9.539 |       14 | 1055 |       8.164 |       4.675 |     14.805 |
| two_break_step            |            9.547 |       14 | 1055 |       8.188 |       4.673 |     14.805 |
| flat_50                   |            9.550 |       14 | 1055 |       8.166 |       4.540 |     14.943 |
| flat_75                   |            9.635 |       14 | 1055 |       7.957 |       4.580 |     15.356 |
| dual_break_ramp           |            9.673 |       14 | 1055 |       8.541 |       4.675 |     14.805 |
| continuous_ramp_2006_2026 |            9.775 |       14 | 1055 |       9.027 |       4.422 |     14.805 |
| flat_100                  |           10.074 |       14 | 1055 |       8.154 |       4.962 |     16.082 |
| no_transfer               |           10.368 |       14 | 1055 |       9.973 |       5.317 |     14.805 |

These are prespecified transfer rules applied to a prior-presidential district baseline and
the certified national environment. They test breakpoint mechanics, not polling error. Results
before 2012 cover contested D/R races only because TLC generally omitted uncontested races before
2008. Independent review is required before any schedule is promoted into the forecast.
