# Pre-2012 district panel

This panel uses TLC returns already normalized to common 2012 general-election VTDs.
For each contested D/R legislative race, its observed VTD set defines the district and
allocates the preceding presidential election into that district. This avoids pretending
that pre-2008 omitted uncontested races have zero votes. The separately supplied cycle-specific
precinct shapefiles remain authoritative geography evidence and will be required to reconstruct
uncontested districts, but no spatial interpolation is needed for these contested model rows.

National presidential and aggregate House margins are two-party margins derived from the
official U.S. House Clerk election-statistics series.

|   cycle |   major_party_legislative_rows |   contested_district_observations |   prior_presidential_year |
|--------:|-------------------------------:|----------------------------------:|--------------------------:|
|    1998 |                          11932 |                                58 |                      1996 |
|    2000 |                           8926 |                                47 |                      1996 |
|    2002 |                          15748 |                                79 |                      2000 |
|    2004 |                          10719 |                                64 |                      2000 |
|    2006 |                          16593 |                                77 |                      2004 |
|    2008 |                          16360 |                                77 |                      2004 |
|    2010 |                          15092 |                                65 |                      2008 |
