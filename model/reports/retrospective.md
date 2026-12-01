# Retrospective

What each comparator got most wrong in every completed week, and why, judged on the scoreboard's identical rows (`python -m model.retrospective`, run after `model.scoreboard`). It explains misses; it is not the adoption gate.

Weeks post-mortemed: 2026 wk4, 2026 wk5, 2026 wk6, 2026 wk7, 2026 wk8, 2026 wk9, 2026 wk10, 2026 wk11, 2026 wk12. A big miss is |predicted - actual| >= 12 points in the league's scoring, one row per player-week per comparator (the `gooma-s-family-league` row where he is rostered there, else the first other league alphabetically). Comparators: `model_components` (E_pts_model), `sleeper`, `e_pts`.

## Drift: pick accuracy by week

From `data/model_eval.csv`, pooled over leagues (the scoreboard's number). Cumulative mean and the week-to-week standard deviation of the weekly values.

| comparator | 2026 wk04 | 2026 wk05 | 2026 wk06 | 2026 wk07 | 2026 wk08 | 2026 wk09 | 2026 wk10 | 2026 wk11 | 2026 wk12 | mean | week sd |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `model_components` | 0.679 | 0.675 | 0.645 | 0.672 | 0.666 | 0.683 | 0.664 | 0.658 | 0.694 | 0.671 | 0.015 |
| `model_flat` | 0.670 | 0.670 | 0.638 | 0.673 | 0.667 | 0.689 | 0.658 | 0.661 | 0.686 | 0.668 | 0.015 |
| `model_blend` | 0.678 | 0.674 | 0.643 | 0.676 | 0.668 | 0.687 | 0.659 | 0.658 | 0.691 | 0.670 | 0.015 |
| `sleeper` | 0.644 | 0.700 | 0.635 | 0.673 | 0.666 | 0.682 | 0.657 | 0.664 | 0.698 | 0.669 | 0.022 |
| `e_pts` | 0.647 | 0.668 | 0.636 | 0.673 | 0.666 | 0.674 | 0.657 | 0.654 | 0.693 | 0.663 | 0.017 |

No comparator is trending: every span move is inside twice its week-to-week standard deviation.

## Why the big misses happened

Share of each comparator's big misses by reason, all weeks pooled. `inactive_missed` (predicted > 5, did not play) is outside the scored rows and is counted apart: it is the status layer's miss, not the model's. Learnable = the pre-kickoff record could in principle have carried the signal (`volume_up`, `volume_down`, `teammate_out`, `blowout_script`); noise = `td_variance`, `left_early`, `unexplained`.

| comparator | big misses | `left_early` | `teammate_out` | `blowout_script` | `volume_up` | `volume_down` | `td_variance` | `unexplained` | learnable | noise | `inactive_missed` (apart) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `model_components` | 141 | 7 (5%) | 6 (4%) | 2 (1%) | 46 (33%) | 9 (6%) | 34 (24%) | 37 (26%) | 45% | 55% | 61 |
| `sleeper` | 135 | 9 (7%) | 7 (5%) | 3 (2%) | 43 (32%) | 12 (9%) | 33 (24%) | 28 (21%) | 48% | 52% | 40 |
| `e_pts` | 151 | 6 (4%) | 8 (5%) | 3 (2%) | 47 (31%) | 16 (11%) | 34 (23%) | 37 (25%) | 49% | 51% | 53 |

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

## Band coverage: actuals against the frozen p10 / p90

Share of played rows (PPR, `data/player_weeks.csv` against `data/model_pts.csv`) inside the frozen band, above p90 and below p10, by position and pooled, all post-mortemed weeks. The band is recalibrated with `serving_config.json` `recalibration.mode`; a tail over 10% is where `underage_by_position` would stretch it (model/ensemble.py).

| position | n | inside [p10, p90] | above p90 | below p10 |
|---|---|---|---|---|
| QB | 307 | 82.4% | 9.4% | 8.1% |
| RB | 653 | 80.4% | 11.6% | 8.0% |
| WR | 1121 | 79.1% | 12.4% | 8.5% |
| TE | 649 | 80.6% | 11.6% | 7.9% |
| ALL | 2730 | 80.1% | 11.7% | 8.2% |

Targets: 80% inside, 10% above, 10% below. A tail over 10% is short (stretch it), one under 10% is slack (shrink only on a say-so).

## Top 15 misses, 2026 week 12

Each comparator's largest played misses that week with the evidence behind the reason (expected = trailing mean over his earlier played weeks this season; volume = pass attempts + carries for a QB, carries + targets otherwise; margin = his team's final margin).

**`model_components`** (15 shown)

| player | pos | team | league | predicted | actual | error | reason | secondary | vol exp/act | TD exp/act | snap% trail/act | margin | teammate out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DeVonta Smith | WR | PHI | gooma-s-family-league | 13.7 | 43.0 | -29.3 | `td_variance` |  | 11.3/14 | 0.3/2 | 0.82/0.73 | 1 |  |
| Chuba Hubbard | RB | CAR | gooma-s-family-league | 15.0 | 44.0 | -29.0 | `td_variance` |  | 26.7/30 | 1.3/3 | 0.85/0.90 | 18 |  |
| Rhamondre Stevenson | RB | NE | gooma-s-family-league | 13.9 | 42.0 | -28.1 | `volume_up` | `td_variance` | 13.0/23 | 0.3/4 | 0.60/0.74 | 25 |  |
| Jahmyr Gibbs | RB | DET | gooma-s-family-league | 23.6 | 48.2 | -24.6 | `unexplained` |  | 26.3/26 | 1.7/3 | 0.70/0.75 | -4 |  |
| Malachi Fields | WR | NYG | we-can-think-of-something-funny | 7.0 | 26.0 | -19.0 | `volume_up` |  | 4.7/8 | 0.0/1 | 0.87/0.88 | 4 |  |
| Jalen Coker | WR | CAR | gooma-s-family-league | 9.6 | 28.2 | -18.6 | `unexplained` |  | 6.0/7 | 0.0/1 | 0.82/0.74 | 18 |  |
| Jonathan Taylor | RB | IND | gooma-s-family-league | 14.8 | 32.9 | -18.1 | `volume_up` | `td_variance` | 18.0/25 | 0.0/2 | 0.68/0.89 | -4 |  |
| Blake Corum | RB | LA | gooma-s-family-league | 10.8 | 28.5 | -17.7 | `volume_up` |  | 15.3/35 | 1.0/1 | 0.39/0.74 | 13 |  |
| Javonte Williams | RB | DAL | gooma-s-family-league | 15.7 | 33.3 | -17.6 | `volume_up` | `td_variance` | 21.0/32 | 1.0/3 | 0.69/0.84 | -1 |  |
| Joe Milton III | QB | PHI | gooma-s-family-league | 13.7 | 30.7 | -17.1 | `td_variance` |  | 34.5/34 | 0.0/4 | 1.00/1.00 | 1 |  |
| Ja'Marr Chase | WR | CIN | gooma-s-family-league | 19.3 | 2.5 | 16.8 | `volume_down` |  | 11.7/5 | 0.3/0 | 0.90/0.81 | 10 |  |
| Josh Allen | QB | BUF | gooma-s-family-league | 18.4 | 3.5 | 14.8 | `td_variance` |  | 36.0/28 | 1.7/0 | 0.97/1.00 | 3 |  |
| D'Andre Swift | RB | CHI | gooma-s-family-league | 14.6 | 29.2 | -14.6 | `unexplained` |  | 19.3/17 | 1.3/1 | 0.65/0.49 | 4 |  |
| Rome Odunze | WR | CHI | gooma-s-family-league | 13.1 | 26.7 | -13.6 | `volume_up` | `td_variance` | 5.7/9 | 0.3/2 | 0.89/0.99 | 4 |  |
| Bo Nix | QB | DEN | gooma-s-family-league | 14.8 | 1.5 | 13.3 | `td_variance` |  | 39.3/41 | 1.7/0 | 1.00/1.00 | -22 |  |

**`sleeper`** (15 shown)

| player | pos | team | league | predicted | actual | error | reason | secondary | vol exp/act | TD exp/act | snap% trail/act | margin | teammate out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DeVonta Smith | WR | PHI | gooma-s-family-league | 13.9 | 43.0 | -29.1 | `td_variance` |  | 11.3/14 | 0.3/2 | 0.82/0.73 | 1 |  |
| Chuba Hubbard | RB | CAR | gooma-s-family-league | 15.6 | 44.0 | -28.4 | `td_variance` |  | 26.7/30 | 1.3/3 | 0.85/0.90 | 18 |  |
| Rhamondre Stevenson | RB | NE | gooma-s-family-league | 15.4 | 42.0 | -26.6 | `volume_up` | `td_variance` | 13.0/23 | 0.3/4 | 0.60/0.74 | 25 |  |
| Jahmyr Gibbs | RB | DET | gooma-s-family-league | 25.7 | 48.2 | -22.5 | `unexplained` |  | 26.3/26 | 1.7/3 | 0.70/0.75 | -4 |  |
| Malachi Fields | WR | NYG | we-can-think-of-something-funny | 6.3 | 26.0 | -19.7 | `volume_up` |  | 4.7/8 | 0.0/1 | 0.87/0.88 | 4 |  |
| Jonathan Taylor | RB | IND | gooma-s-family-league | 15.7 | 32.9 | -17.2 | `volume_up` | `td_variance` | 18.0/25 | 0.0/2 | 0.68/0.89 | -4 |  |
| Jalen Coker | WR | CAR | gooma-s-family-league | 11.2 | 28.2 | -17.0 | `unexplained` |  | 6.0/7 | 0.0/1 | 0.82/0.74 | 18 |  |
| Blake Corum | RB | LA | gooma-s-family-league | 11.6 | 28.5 | -16.9 | `volume_up` |  | 15.3/35 | 1.0/1 | 0.39/0.74 | 13 |  |
| Joe Milton III | QB | PHI | gooma-s-family-league | 14.0 | 30.7 | -16.7 | `td_variance` |  | 34.5/34 | 0.0/4 | 1.00/1.00 | 1 |  |
| Ja'Marr Chase | WR | CIN | gooma-s-family-league | 18.9 | 2.5 | 16.4 | `volume_down` |  | 11.7/5 | 0.3/0 | 0.90/0.81 | 10 |  |
| Josh Allen | QB | BUF | gooma-s-family-league | 19.6 | 3.5 | 16.1 | `td_variance` |  | 36.0/28 | 1.7/0 | 0.97/1.00 | 3 |  |
| Javonte Williams | RB | DAL | gooma-s-family-league | 18.2 | 33.3 | -15.1 | `volume_up` | `td_variance` | 21.0/32 | 1.0/3 | 0.69/0.84 | -1 |  |
| Saquon Barkley | RB | PHI | gooma-s-family-league | 15.4 | 0.7 | 14.7 | `left_early` | `volume_down` | 15.0/5 | 1.0/0 | 0.52/0.17 | 1 |  |
| Jayden Daniels | QB | WAS | gooma-s-family-league | 21.5 | 7.1 | 14.4 | `td_variance` |  | 41.3/35 | 1.3/0 | 1.00/0.95 | 10 |  |
| D'Andre Swift | RB | CHI | gooma-s-family-league | 15.2 | 29.2 | -14.0 | `unexplained` |  | 19.3/17 | 1.3/1 | 0.65/0.49 | 4 |  |

**`e_pts`** (15 shown)

| player | pos | team | league | predicted | actual | error | reason | secondary | vol exp/act | TD exp/act | snap% trail/act | margin | teammate out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Chuba Hubbard | RB | CAR | gooma-s-family-league | 14.0 | 44.0 | -30.0 | `td_variance` |  | 26.7/30 | 1.3/3 | 0.85/0.90 | 18 |  |
| DeVonta Smith | WR | PHI | gooma-s-family-league | 15.4 | 43.0 | -27.6 | `td_variance` |  | 11.3/14 | 0.3/2 | 0.82/0.73 | 1 |  |
| Rhamondre Stevenson | RB | NE | gooma-s-family-league | 15.4 | 42.0 | -26.6 | `volume_up` | `td_variance` | 13.0/23 | 0.3/4 | 0.60/0.74 | 25 |  |
| Jahmyr Gibbs | RB | DET | gooma-s-family-league | 25.9 | 48.2 | -22.3 | `unexplained` |  | 26.3/26 | 1.7/3 | 0.70/0.75 | -4 |  |
| Malachi Fields | WR | NYG | we-can-think-of-something-funny | 7.0 | 26.0 | -19.0 | `volume_up` |  | 4.7/8 | 0.0/1 | 0.87/0.88 | 4 |  |
| Jonathan Taylor | RB | IND | gooma-s-family-league | 14.2 | 32.9 | -18.7 | `volume_up` | `td_variance` | 18.0/25 | 0.0/2 | 0.68/0.89 | -4 |  |
| Javonte Williams | RB | DAL | gooma-s-family-league | 15.8 | 33.3 | -17.5 | `volume_up` | `td_variance` | 21.0/32 | 1.0/3 | 0.69/0.84 | -1 |  |
| Blake Corum | RB | LA | gooma-s-family-league | 11.5 | 28.5 | -17.0 | `volume_up` |  | 15.3/35 | 1.0/1 | 0.39/0.74 | 13 |  |
| Jalen Coker | WR | CAR | gooma-s-family-league | 11.9 | 28.2 | -16.3 | `unexplained` |  | 6.0/7 | 0.0/1 | 0.82/0.74 | 18 |  |
| Saquon Barkley | RB | PHI | gooma-s-family-league | 16.9 | 0.7 | 16.2 | `left_early` | `volume_down` | 15.0/5 | 1.0/0 | 0.52/0.17 | 1 |  |
| Jayden Daniels | QB | WAS | gooma-s-family-league | 23.2 | 7.1 | 16.1 | `td_variance` |  | 41.3/35 | 1.3/0 | 1.00/0.95 | 10 |  |
| D'Andre Swift | RB | CHI | gooma-s-family-league | 13.8 | 29.2 | -15.4 | `unexplained` |  | 19.3/17 | 1.3/1 | 0.65/0.49 | 4 |  |
| Ja'Marr Chase | WR | CIN | gooma-s-family-league | 17.3 | 2.5 | 14.8 | `volume_down` |  | 11.7/5 | 0.3/0 | 0.90/0.81 | 10 |  |
| Josh Allen | QB | BUF | gooma-s-family-league | 18.3 | 3.5 | 14.8 | `td_variance` |  | 36.0/28 | 1.7/0 | 0.97/1.00 | 3 |  |
| Rome Odunze | WR | CHI | gooma-s-family-league | 12.5 | 26.7 | -14.2 | `volume_up` | `td_variance` | 5.7/9 | 0.3/2 | 0.89/0.99 | 4 |  |

**Did not play, predicted > 5 (`model_components`, 8 players; status layer, not scored)**

Gameday inactive list (nflverse weekly_rosters, posted ~90 min before kickoff; the pre-lock run and serve act on it): 3 of 8 on the gameday inactive list. The rest dressed and did not play, or were never listed.

| player | pos | team | league | predicted | on inactive list |
|---|---|---|---|---|---|
| Tee Higgins | WR | CIN | gooma-s-family-league | 15.0 | yes |
| Aaron Rodgers | QB | PIT | where-you-at | 13.3 | no |
| Tanner McKee | QB | PHI | gooma-s-family-league | 10.5 | no |
| Ryan Flournoy | WR | DAL | gooma-s-family-league | 6.9 | no |
| Brock Bowers | TE | LV | gooma-s-family-league | 6.3 | yes |
| Ja'Kobi Lane | WR | BAL | gooma-s-family-league | 6.1 | no |
| Kyler Murray | QB | MIN | gooma-s-family-league | 6.0 | no |
| Denzel Boston | WR | CLE | gooma-s-family-league | 5.2 | yes |

## Candidate signals (derived)

For each reason class, the share of the model's played big misses it explains, the features that would carry the signal, and whether each is served (among the 90 frozen `inputs` of `model/serving_config.json`), pruned (built by `model.features`, dropped by the Phase 2 SHAP prune) or not built. A served feature that still misses means the signal is in the inputs but the week's value was not (`tm_out_*` are read from the report as of serve time: a teammate ruled out after the last run is invisible). A reason whose features are all served is not a new-feature candidate; one whose share is high and whose features are pruned or not built is.

| reason | share of model big misses | features that carry the signal | status in `serving_config.json` inputs |
|---|---|---|---|
| `volume_up` | 33% (46) | `opps_l1`, `opps_l2`, `opps_l3`, `target_share_l1`, `carry_share_l1`, `role_score`, `role_rank_pos`, `opps_trend` | served: `opps_l1`, `opps_l2`, `opps_l3`, `target_share_l1`, `carry_share_l1`, `role_score`, `role_rank_pos` ; not built: `opps_trend` |
| `volume_down` | 6% (9) | `opps_l1`, `opps_l2`, `opps_l3`, `target_share_l1`, `carry_share_l1`, `role_score`, `role_rank_pos`, `opps_trend` | served: `opps_l1`, `opps_l2`, `opps_l3`, `target_share_l1`, `carry_share_l1`, `role_score`, `role_rank_pos` ; not built: `opps_trend` |
| `teammate_out` | 4% (6) | `tm_out_above_n`, `tm_out_group_opps`, `tm_out_targets_all`, `tm_out_carries_all`, `tm_group_size` | served: `tm_out_above_n`, `tm_out_group_opps`, `tm_out_targets_all`, `tm_out_carries_all`, `tm_group_size` |
| `blowout_script` | 1% (2) | `team_spread`, `implied_team_total`, `total_line` | served: `team_spread`, `implied_team_total`, `total_line` |
| `left_early` | 5% (7) | `snap_pct_l1`, `inj_weeks_since_report`, `inj_report_status`, `inj_practice_status` | served: `snap_pct_l1`, `inj_weeks_since_report` ; pruned: `inj_report_status`, `inj_practice_status` |
| `td_variance` | 24% (34) | `td_luck_rush_std`, `td_luck_rec_std`, `td_luck_pass_std`, `td_luck_total_std`, `td_luck_total_prev` | served: `td_luck_rush_std`, `td_luck_rec_std`, `td_luck_pass_std`, `td_luck_total_std`, `td_luck_total_prev` |
| `inactive_missed` | 61 rows, counted apart (31 of 61 on the gameday inactive list) | status layer (`ff.status`, Sleeper `injury_status`, the nflverse report, the gameday inactive list), not a feature | n/a |

## Limits

- Rules, not judgment: thresholds are fixed (35% and 3+ opportunities (QB 6+) for a volume call, 25% or 3 opportunities for 'as expected', snap share < 60% of trailing, margin >= 17, TDs 1.5 from the trailing rate). Priority order: left_early, teammate_out, blowout_script, volume, td_variance. A row can satisfy two; the second is `secondary_reason`.
- Expected volume is the trailing mean of his earlier played weeks this season, not E_opps (not frozen per week) and not the model's own component predictions (not frozen either). A player with no earlier week this season can only be `td_variance`-free `unexplained`, `left_early` (never: no trailing snaps) or `inactive_missed`.
- Teammate out is read from that week's depth chart against `data/player_weeks.csv` and `data/lineups_played.csv`; `data/status.csv` is a snapshot of the upcoming week with no week column and is not used. A teammate who is simply untracked (never a stats row this season) is not counted as out.
- Margins come from `data/defense_vs_pos.csv` (points allowed, `ALL` rows); a week without them has no `blowout_script`.
- Two weeks of misses are a list, not a distribution; read the reason shares after six.
