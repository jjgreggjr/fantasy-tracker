# Retrospective

What each comparator got most wrong in every completed week, and why, judged on the scoreboard's identical rows (`python -m model.retrospective`, run after `model.scoreboard`). It explains misses; it is not the adoption gate.

Weeks post-mortemed: 2026 wk4, 2026 wk5, 2026 wk6, 2026 wk7, 2026 wk8, 2026 wk9, 2026 wk10, 2026 wk11, 2026 wk12, 2026 wk13. A big miss is |predicted - actual| >= 12 points in the league's scoring, one row per player-week per comparator (the `gooma-s-family-league` row where he is rostered there, else the first other league alphabetically). Comparators: `model_components` (E_pts_model), `sleeper`, `e_pts`.

## Drift: pick accuracy by week

From `data/model_eval.csv`, pooled over leagues (the scoreboard's number). Cumulative mean and the week-to-week standard deviation of the weekly values.

| comparator | 2026 wk04 | 2026 wk05 | 2026 wk06 | 2026 wk07 | 2026 wk08 | 2026 wk09 | 2026 wk10 | 2026 wk11 | 2026 wk12 | 2026 wk13 | mean | week sd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `model_components` | 0.679 | 0.675 | 0.645 | 0.672 | 0.666 | 0.683 | 0.664 | 0.658 | 0.694 | 0.673 | 0.671 | 0.014 |
| `model_flat` | 0.670 | 0.670 | 0.638 | 0.673 | 0.667 | 0.689 | 0.658 | 0.661 | 0.686 | 0.660 | 0.667 | 0.014 |
| `model_blend` | 0.678 | 0.674 | 0.643 | 0.676 | 0.668 | 0.687 | 0.659 | 0.658 | 0.691 | 0.667 | 0.670 | 0.014 |
| `sleeper` | 0.644 | 0.700 | 0.635 | 0.673 | 0.666 | 0.682 | 0.657 | 0.664 | 0.698 | 0.671 | 0.669 | 0.021 |
| `e_pts` | 0.647 | 0.668 | 0.636 | 0.673 | 0.666 | 0.674 | 0.657 | 0.654 | 0.693 | 0.654 | 0.662 | 0.016 |

No comparator is trending: every span move is inside twice its week-to-week standard deviation.

## Why the big misses happened

Share of each comparator's big misses by reason, all weeks pooled. `inactive_missed` (predicted > 5, did not play) is outside the scored rows and is counted apart: it is the status layer's miss, not the model's. Learnable = the pre-kickoff record could in principle have carried the signal (`volume_up`, `volume_down`, `teammate_out`, `blowout_script`); noise = `td_variance`, `left_early`, `unexplained`.

| comparator | big misses | `left_early` | `teammate_out` | `blowout_script` | `volume_up` | `volume_down` | `td_variance` | `unexplained` | learnable | noise | `inactive_missed` (apart) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `model_components` | 151 | 9 (6%) | 6 (4%) | 3 (2%) | 47 (31%) | 9 (6%) | 36 (24%) | 41 (27%) | 43% | 57% | 65 |
| `sleeper` | 146 | 11 (8%) | 7 (5%) | 5 (3%) | 44 (30%) | 12 (8%) | 35 (24%) | 32 (22%) | 47% | 53% | 43 |
| `e_pts` | 164 | 8 (5%) | 8 (5%) | 5 (3%) | 49 (30%) | 16 (10%) | 36 (22%) | 42 (26%) | 48% | 52% | 58 |

Per week, the 95th percentile of |error| on the scored rows (the `top 5%` rule would have cut here instead of at 12):

| season / week | `model_components` | `sleeper` | `e_pts` |
|---|---|---|---|
| 2026 wk04 | 14.7 | 14.9 | 15.8 |
| 2026 wk05 | 15.4 | 15.2 | 15.7 |
| 2026 wk06 | 12.7 | 14.2 | 13.6 |
| 2026 wk07 | 13.3 | 12.6 | 13.1 |
| 2026 wk08 | 15.5 | 14.7 | 15.2 |
| 2026 wk09 | 14.3 | 14.0 | 14.7 |
| 2026 wk10 | 15.4 | 15.0 | 15.4 |
| 2026 wk11 | 11.6 | 11.6 | 11.9 |
| 2026 wk12 | 16.8 | 16.1 | 16.1 |
| 2026 wk13 | 12.7 | 12.4 | 13.1 |

## Band coverage: actuals against the frozen p10 / p90

Share of played rows (PPR, `data/player_weeks.csv` against `data/model_pts.csv`) inside the frozen band, above p90 and below p10, by position and pooled, all post-mortemed weeks. The band is recalibrated with `serving_config.json` `recalibration.mode`; a tail over 10% is where `underage_by_position` would stretch it (model/ensemble.py).

| position | n | inside [p10, p90] | above p90 | below p10 |
|---|---|---|---|---|
| QB | 342 | 81.9% | 10.2% | 7.9% |
| RB | 725 | 80.8% | 10.9% | 8.3% |
| WR | 1239 | 78.9% | 12.7% | 8.5% |
| TE | 724 | 81.2% | 11.2% | 7.6% |
| ALL | 3030 | 80.2% | 11.6% | 8.2% |

Targets: 80% inside, 10% above, 10% below. A tail over 10% is short (stretch it), one under 10% is slack (shrink only on a say-so).

## Top 15 misses, 2026 week 13

Each comparator's largest played misses that week with the evidence behind the reason (expected = trailing mean over his earlier played weeks this season; volume = pass attempts + carries for a QB, carries + targets otherwise; margin = his team's final margin).

**`model_components`** (10 shown)

| player | pos | team | league | predicted | actual | error | reason | secondary | vol exp/act | TD exp/act | snap% trail/act | margin | teammate out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Justin Jefferson | WR | MIN | gooma-s-family-league | 17.3 | 40.9 | -23.6 | `volume_up` |  | 12.0/19 | 0.0/1 | 0.87/0.91 | 13 |  |
| Pat Bryant | WR | DEN | gooma-s-family-league | 8.1 | 31.5 | -23.4 | `td_variance` |  | 5.3/8 | 0.3/2 | 0.61/0.61 | 31 | Courtland Sutton |
| Jayden Daniels | QB | WAS | gooma-s-family-league | 18.6 | 0.4 | 18.2 | `left_early` | `volume_down` | 40.0/5 | 1.0/0 | 0.98/0.17 | -7 |  |
| Rome Odunze | WR | CHI | gooma-s-family-league | 12.4 | 29.9 | -17.5 | `unexplained` |  | 6.7/7 | 1.0/2 | 0.92/0.72 | 18 |  |
| Jaxon Smith-Njigba | WR | SEA | gooma-s-family-league | 22.4 | 5.2 | 17.2 | `blowout_script` | `volume_down` | 9.3/3 | 0.7/0 | 0.83/0.62 | 26 |  |
| Carnell Tate | WR | TEN | gooma-s-family-league | 13.6 | 30.7 | -17.1 | `unexplained` |  | 7.0/9 | 0.3/1 | 0.80/0.90 | 7 |  |
| Michael Penix Jr. | QB | ATL | gooma-s-family-league | 16.9 | 0.0 | 16.9 | `left_early` | `volume_down` | 36.0/1 | 0.7/0 | 1.00/0.05 | -8 |  |
| Keenan Allen | WR | SF | gooma-s-family-league | 9.8 | 22.9 | -13.1 | `unexplained` |  | 4.7/7 | 0.0/1 | 0.53/0.63 | 10 | Deebo Samuel Sr. |
| Saquon Barkley | RB | PHI | gooma-s-family-league | 11.0 | 23.8 | -12.8 | `td_variance` |  | 12.0/14 | 0.7/2 | 0.47/0.38 | -1 |  |
| Chris Olave | WR | NO | gooma-s-family-league | 14.5 | 1.9 | 12.6 | `unexplained` |  | 10.0/7 | 0.0/0 | 0.88/0.82 | -13 |  |

**`sleeper`** (11 shown)

| player | pos | team | league | predicted | actual | error | reason | secondary | vol exp/act | TD exp/act | snap% trail/act | margin | teammate out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Justin Jefferson | WR | MIN | gooma-s-family-league | 17.0 | 40.9 | -23.9 | `volume_up` |  | 12.0/19 | 0.0/1 | 0.87/0.91 | 13 |  |
| Pat Bryant | WR | DEN | gooma-s-family-league | 8.5 | 31.5 | -23.0 | `td_variance` |  | 5.3/8 | 0.3/2 | 0.61/0.61 | 31 | Courtland Sutton |
| Jaxon Smith-Njigba | WR | SEA | gooma-s-family-league | 26.6 | 5.2 | 21.4 | `blowout_script` | `volume_down` | 9.3/3 | 0.7/0 | 0.83/0.62 | 26 |  |
| Jayden Daniels | QB | WAS | gooma-s-family-league | 19.3 | 0.4 | 18.9 | `left_early` | `volume_down` | 40.0/5 | 1.0/0 | 0.98/0.17 | -7 |  |
| Rome Odunze | WR | CHI | gooma-s-family-league | 12.3 | 29.9 | -17.6 | `unexplained` |  | 6.7/7 | 1.0/2 | 0.92/0.72 | 18 |  |
| Carnell Tate | WR | TEN | gooma-s-family-league | 13.3 | 30.7 | -17.4 | `unexplained` |  | 7.0/9 | 0.3/1 | 0.80/0.90 | 7 |  |
| Michael Penix Jr. | QB | ATL | gooma-s-family-league | 16.2 | 0.0 | 16.2 | `left_early` | `volume_down` | 36.0/1 | 0.7/0 | 1.00/0.05 | -8 |  |
| Keenan Allen | WR | SF | gooma-s-family-league | 9.1 | 22.9 | -13.8 | `unexplained` |  | 4.7/7 | 0.0/1 | 0.53/0.63 | 10 | Deebo Samuel Sr. |
| Saquon Barkley | RB | PHI | gooma-s-family-league | 10.8 | 23.8 | -13.0 | `td_variance` |  | 12.0/14 | 0.7/2 | 0.47/0.38 | -1 |  |
| Sam Darnold | QB | SEA | gooma-s-family-league | 18.4 | 6.3 | 12.1 | `blowout_script` | `volume_down` | 31.7/15 | 1.7/0 | 1.00/1.00 | 26 |  |
| Chris Olave | WR | NO | gooma-s-family-league | 13.9 | 1.9 | 12.0 | `unexplained` |  | 10.0/7 | 0.0/0 | 0.88/0.82 | -13 |  |

**`e_pts`** (13 shown)

| player | pos | team | league | predicted | actual | error | reason | secondary | vol exp/act | TD exp/act | snap% trail/act | margin | teammate out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Jaxon Smith-Njigba | WR | SEA | gooma-s-family-league | 28.9 | 5.2 | 23.7 | `blowout_script` | `volume_down` | 9.3/3 | 0.7/0 | 0.83/0.62 | 26 |  |
| Pat Bryant | WR | DEN | gooma-s-family-league | 8.0 | 31.5 | -23.5 | `td_variance` |  | 5.3/8 | 0.3/2 | 0.61/0.61 | 31 | Courtland Sutton |
| Justin Jefferson | WR | MIN | gooma-s-family-league | 18.2 | 40.9 | -22.7 | `volume_up` |  | 12.0/19 | 0.0/1 | 0.87/0.91 | 13 |  |
| Jayden Daniels | QB | WAS | gooma-s-family-league | 21.8 | 0.4 | 21.4 | `left_early` | `volume_down` | 40.0/5 | 1.0/0 | 0.98/0.17 | -7 |  |
| Carnell Tate | WR | TEN | gooma-s-family-league | 12.6 | 30.7 | -18.1 | `unexplained` |  | 7.0/9 | 0.3/1 | 0.80/0.90 | 7 |  |
| Michael Penix Jr. | QB | ATL | gooma-s-family-league | 17.5 | 0.0 | 17.5 | `left_early` | `volume_down` | 36.0/1 | 0.7/0 | 1.00/0.05 | -8 |  |
| Rome Odunze | WR | CHI | gooma-s-family-league | 12.7 | 29.9 | -17.2 | `unexplained` |  | 6.7/7 | 1.0/2 | 0.92/0.72 | 18 |  |
| Sam Darnold | QB | SEA | gooma-s-family-league | 20.4 | 6.3 | 14.1 | `blowout_script` | `volume_down` | 31.7/15 | 1.7/0 | 1.00/1.00 | 26 |  |
| Ja'Marr Chase | WR | CIN | gooma-s-family-league | 15.9 | 29.2 | -13.3 | `volume_up` |  | 9.3/23 | 0.0/0 | 0.89/0.88 | -17 |  |
| Keenan Allen | WR | SF | gooma-s-family-league | 9.9 | 22.9 | -13.0 | `unexplained` |  | 4.7/7 | 0.0/1 | 0.53/0.63 | 10 | Deebo Samuel Sr. |
| Malik Nabers | WR | NYG | gooma-s-family-league | 17.3 | 4.7 | 12.6 | `unexplained` |  | 8.3/6 | 0.3/0 | 0.78/0.67 | -10 |  |
| Saquon Barkley | RB | PHI | gooma-s-family-league | 11.3 | 23.8 | -12.5 | `td_variance` |  | 12.0/14 | 0.7/2 | 0.47/0.38 | -1 |  |
| Chris Olave | WR | NO | gooma-s-family-league | 13.9 | 1.9 | 12.0 | `unexplained` |  | 10.0/7 | 0.0/0 | 0.88/0.82 | -13 |  |

**Did not play, predicted > 5 (`model_components`, 4 players; status layer, not scored)**

Gameday inactive list (nflverse weekly_rosters, posted ~90 min before kickoff; the pre-lock run and serve act on it): 2 of 4 on the gameday inactive list. The rest dressed and did not play, or were never listed.

| player | pos | team | league | predicted | on inactive list |
|---|---|---|---|---|---|
| Tee Higgins | WR | CIN | gooma-s-family-league | 12.0 | yes |
| Keon Coleman | WR | BUF | gooma-s-family-league | 7.2 | yes |
| Courtland Sutton | WR | DEN | gooma-s-family-league | 7.1 | no |
| Kyler Murray | QB | MIN | gooma-s-family-league | 6.5 | no |

## Candidate signals (derived)

For each reason class, the share of the model's played big misses it explains, the features that would carry the signal, and whether each is served (among the 90 frozen `inputs` of `model/serving_config.json`), pruned (built by `model.features`, dropped by the Phase 2 SHAP prune) or not built. A served feature that still misses means the signal is in the inputs but the week's value was not (`tm_out_*` are read from the report as of serve time: a teammate ruled out after the last run is invisible). A reason whose features are all served is not a new-feature candidate; one whose share is high and whose features are pruned or not built is.

| reason | share of model big misses | features that carry the signal | status in `serving_config.json` inputs |
|---|---|---|---|
| `volume_up` | 31% (47) | `opps_l1`, `opps_l2`, `opps_l3`, `target_share_l1`, `carry_share_l1`, `role_score`, `role_rank_pos`, `opps_trend` | served: `opps_l1`, `opps_l2`, `opps_l3`, `target_share_l1`, `carry_share_l1`, `role_score`, `role_rank_pos` ; not built: `opps_trend` |
| `volume_down` | 6% (9) | `opps_l1`, `opps_l2`, `opps_l3`, `target_share_l1`, `carry_share_l1`, `role_score`, `role_rank_pos`, `opps_trend` | served: `opps_l1`, `opps_l2`, `opps_l3`, `target_share_l1`, `carry_share_l1`, `role_score`, `role_rank_pos` ; not built: `opps_trend` |
| `teammate_out` | 4% (6) | `tm_out_above_n`, `tm_out_group_opps`, `tm_out_targets_all`, `tm_out_carries_all`, `tm_group_size` | served: `tm_out_above_n`, `tm_out_group_opps`, `tm_out_targets_all`, `tm_out_carries_all`, `tm_group_size` |
| `blowout_script` | 2% (3) | `team_spread`, `implied_team_total`, `total_line` | served: `team_spread`, `implied_team_total`, `total_line` |
| `left_early` | 6% (9) | `snap_pct_l1`, `inj_weeks_since_report`, `inj_report_status`, `inj_practice_status` | served: `snap_pct_l1`, `inj_weeks_since_report` ; pruned: `inj_report_status`, `inj_practice_status` |
| `td_variance` | 24% (36) | `td_luck_rush_std`, `td_luck_rec_std`, `td_luck_pass_std`, `td_luck_total_std`, `td_luck_total_prev` | served: `td_luck_rush_std`, `td_luck_rec_std`, `td_luck_pass_std`, `td_luck_total_std`, `td_luck_total_prev` |
| `inactive_missed` | 65 rows, counted apart (33 of 65 on the gameday inactive list) | status layer (`ff.status`, Sleeper `injury_status`, the nflverse report, the gameday inactive list), not a feature | n/a |

## Limits

- Rules, not judgment: thresholds are fixed (35% and 3+ opportunities (QB 6+) for a volume call, 25% or 3 opportunities for 'as expected', snap share < 60% of trailing, margin >= 17, TDs 1.5 from the trailing rate). Priority order: left_early, teammate_out, blowout_script, volume, td_variance. A row can satisfy two; the second is `secondary_reason`.
- Expected volume is the trailing mean of his earlier played weeks this season, not E_opps (not frozen per week) and not the model's own component predictions (not frozen either). A player with no earlier week this season can only be `td_variance`-free `unexplained`, `left_early` (never: no trailing snaps) or `inactive_missed`.
- Teammate out is read from that week's depth chart against `data/player_weeks.csv` and `data/lineups_played.csv`; `data/status.csv` is a snapshot of the upcoming week with no week column and is not used. A teammate who is simply untracked (never a stats row this season) is not counted as out.
- Margins come from `data/defense_vs_pos.csv` (points allowed, `ALL` rows); a week without them has no `blowout_script`.
- Two weeks of misses are a list, not a distribution; read the reason shares after six.
