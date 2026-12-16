# Retrospective

What each comparator got most wrong in every completed week, and why, judged on the scoreboard's identical rows (`python -m model.retrospective`, run after `model.scoreboard`). It explains misses; it is not the adoption gate.

Weeks post-mortemed: 2026 wk4, 2026 wk5, 2026 wk6, 2026 wk7, 2026 wk8, 2026 wk9, 2026 wk10, 2026 wk11, 2026 wk12, 2026 wk13, 2026 wk14. A big miss is |predicted - actual| >= 12 points in the league's scoring, one row per player-week per comparator (the `gooma-s-family-league` row where he is rostered there, else the first other league alphabetically). Comparators: `model_components` (E_pts_model), `sleeper`, `e_pts`.

## Drift: pick accuracy by week

From `data/model_eval.csv`, pooled over leagues (the scoreboard's number). Cumulative mean and the week-to-week standard deviation of the weekly values.

| comparator | 2026 wk04 | 2026 wk05 | 2026 wk06 | 2026 wk07 | 2026 wk08 | 2026 wk09 | 2026 wk10 | 2026 wk11 | 2026 wk12 | 2026 wk13 | 2026 wk14 | mean | week sd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `model_components` | 0.679 | 0.675 | 0.645 | 0.672 | 0.666 | 0.683 | 0.664 | 0.658 | 0.694 | 0.673 | 0.693 | 0.673 | 0.015 |
| `model_flat` | 0.670 | 0.670 | 0.638 | 0.673 | 0.667 | 0.689 | 0.658 | 0.661 | 0.686 | 0.660 | 0.689 | 0.669 | 0.015 |
| `model_blend` | 0.678 | 0.674 | 0.643 | 0.676 | 0.668 | 0.687 | 0.659 | 0.658 | 0.691 | 0.667 | 0.691 | 0.672 | 0.015 |
| `sleeper` | 0.644 | 0.700 | 0.635 | 0.673 | 0.666 | 0.682 | 0.657 | 0.664 | 0.698 | 0.671 | 0.676 | 0.670 | 0.020 |
| `e_pts` | 0.647 | 0.668 | 0.636 | 0.673 | 0.666 | 0.674 | 0.657 | 0.654 | 0.693 | 0.654 | 0.673 | 0.663 | 0.016 |

No comparator is trending: every span move is inside twice its week-to-week standard deviation.

## Why the big misses happened

Share of each comparator's big misses by reason, all weeks pooled. `inactive_missed` (predicted > 5, did not play) is outside the scored rows and is counted apart: it is the status layer's miss, not the model's. Learnable = the pre-kickoff record could in principle have carried the signal (`volume_up`, `volume_down`, `teammate_out`, `blowout_script`); noise = `td_variance`, `left_early`, `unexplained`.

| comparator | big misses | `left_early` | `teammate_out` | `blowout_script` | `volume_up` | `volume_down` | `td_variance` | `unexplained` | learnable | noise | `inactive_missed` (apart) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `model_components` | 168 | 9 (5%) | 9 (5%) | 5 (3%) | 50 (30%) | 9 (5%) | 41 (24%) | 45 (27%) | 43% | 57% | 76 |
| `sleeper` | 167 | 11 (7%) | 10 (6%) | 7 (4%) | 48 (29%) | 12 (7%) | 41 (25%) | 38 (23%) | 46% | 54% | 53 |
| `e_pts` | 182 | 8 (4%) | 10 (5%) | 7 (4%) | 52 (29%) | 16 (9%) | 41 (23%) | 48 (26%) | 47% | 53% | 69 |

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
| 2026 wk14 | 13.7 | 14.7 | 14.5 |

## Band coverage: actuals against the frozen p10 / p90

Share of played rows (PPR, `data/player_weeks.csv` against `data/model_pts.csv`) inside the frozen band, above p90 and below p10, by position and pooled, all post-mortemed weeks. The band is recalibrated with `serving_config.json` `recalibration.mode`; a tail over 10% is where `underage_by_position` would stretch it (model/ensemble.py).

| position | n | inside [p10, p90] | above p90 | below p10 |
|---|---|---|---|---|
| QB | 376 | 80.1% | 12.0% | 8.0% |
| RB | 798 | 80.6% | 11.2% | 8.3% |
| WR | 1367 | 78.9% | 12.9% | 8.2% |
| TE | 803 | 81.3% | 11.7% | 7.0% |
| ALL | 3344 | 80.0% | 12.1% | 7.9% |

Targets: 80% inside, 10% above, 10% below. A tail over 10% is short (stretch it), one under 10% is slack (shrink only on a say-so).

## Top 15 misses, 2026 week 14

Each comparator's largest played misses that week with the evidence behind the reason (expected = trailing mean over his earlier played weeks this season; volume = pass attempts + carries for a QB, carries + targets otherwise; margin = his team's final margin).

**`model_components`** (15 shown)

| player | pos | team | league | predicted | actual | error | reason | secondary | vol exp/act | TD exp/act | snap% trail/act | margin | teammate out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Jaxon Smith-Njigba | WR | SEA | gooma-s-family-league | 20.8 | 42.1 | -21.3 | `td_variance` |  | 7.0/9 | 0.7/3 | 0.79/0.73 | 28 |  |
| Chuba Hubbard | RB | CAR | gooma-s-family-league | 20.4 | 39.5 | -19.1 | `unexplained` |  | 24.7/33 | 1.7/3 | 0.85/0.76 | 17 |  |
| Ted Hurst III | WR | TB | gooma-s-family-league | 6.7 | 25.5 | -18.8 | `teammate_out` | `volume_up` | 5.3/9 | 0.7/2 | 0.62/0.92 | 1 | Chris Godwin Jr. |
| Spencer Rattler | QB | NO | gooma-s-family-league | 12.8 | 30.9 | -18.1 | `teammate_out` | `volume_up` | 14.5/39 | 1.0/4 | 0.55/1.00 | -17 | Tyler Shough |
| Jameson Williams | WR | DET | gooma-s-family-league | 13.7 | 31.5 | -17.8 | `volume_up` | `td_variance` | 5.7/11 | 0.3/2 | 0.81/0.89 | 7 |  |
| Quentin Johnston | WR | LAC | gooma-s-family-league | 7.1 | 24.6 | -17.5 | `volume_up` |  | 3.3/8 | 0.0/1 | 0.75/0.69 | 23 |  |
| Justin Herbert | QB | LAC | gooma-s-family-league | 15.2 | 32.6 | -17.4 | `td_variance` |  | 28.3/35 | 1.3/4 | 1.00/1.00 | 23 |  |
| Sam Darnold | QB | SEA | gooma-s-family-league | 13.7 | 29.4 | -15.7 | `unexplained` |  | 26.7/18 | 1.3/5 | 1.00/0.80 | 28 |  |
| Josh Allen | QB | BUF | gooma-s-family-league | 20.5 | 35.1 | -14.7 | `td_variance` |  | 37.3/44 | 1.0/5 | 1.00/1.00 | 3 |  |
| DeVonta Smith | WR | PHI | gooma-s-family-league | 13.8 | 0.0 | 13.8 | `blowout_script` | `volume_down` | 11.3/4 | 1.0/0 | 0.80/0.76 | -27 |  |
| Joe Milton III | QB | PHI | gooma-s-family-league | 15.7 | 2.0 | 13.7 | `blowout_script` | `volume_down` | 31.0/20 | 2.0/0 | 1.00/0.76 | -27 |  |
| Raheim Sanders | RB | CLE | gooma-s-family-league | 9.0 | 22.7 | -13.7 | `teammate_out` | `volume_up` | 4.0/24 | 0.0/2 | 0.23/0.51 | 14 | Quinshon Judkins |
| Cade Otton | TE | TB | gooma-s-family-league | 7.9 | 21.5 | -13.6 | `volume_up` |  | 5.0/9 | 0.0/1 | 0.90/0.90 | 1 |  |
| Baker Mayfield | QB | TB | gooma-s-family-league | 15.2 | 28.2 | -13.1 | `td_variance` |  | 40.3/47 | 1.7/4 | 1.00/1.00 | 1 |  |
| Chris Olave | WR | NO | gooma-s-family-league | 14.7 | 27.6 | -12.9 | `unexplained` |  | 11.0/11 | 0.0/1 | 0.86/0.86 | -17 |  |

**`sleeper`** (15 shown)

| player | pos | team | league | predicted | actual | error | reason | secondary | vol exp/act | TD exp/act | snap% trail/act | margin | teammate out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Jaxon Smith-Njigba | WR | SEA | gooma-s-family-league | 21.7 | 42.1 | -20.4 | `td_variance` |  | 7.0/9 | 0.7/3 | 0.79/0.73 | 28 |  |
| Chuba Hubbard | RB | CAR | gooma-s-family-league | 19.3 | 39.5 | -20.2 | `unexplained` |  | 24.7/33 | 1.7/3 | 0.85/0.76 | 17 |  |
| Ted Hurst III | WR | TB | gooma-s-family-league | 6.2 | 25.5 | -19.3 | `teammate_out` | `volume_up` | 5.3/9 | 0.7/2 | 0.62/0.92 | 1 | Chris Godwin Jr. |
| Jameson Williams | WR | DET | gooma-s-family-league | 13.2 | 31.5 | -18.3 | `volume_up` | `td_variance` | 5.7/11 | 0.3/2 | 0.81/0.89 | 7 |  |
| Spencer Rattler | QB | NO | gooma-s-family-league | 12.6 | 30.9 | -18.3 | `teammate_out` | `volume_up` | 14.5/39 | 1.0/4 | 0.55/1.00 | -17 | Tyler Shough |
| Justin Herbert | QB | LAC | gooma-s-family-league | 15.3 | 32.6 | -17.3 | `td_variance` |  | 28.3/35 | 1.3/4 | 1.00/1.00 | 23 |  |
| Quentin Johnston | WR | LAC | gooma-s-family-league | 7.5 | 24.6 | -17.2 | `volume_up` |  | 3.3/8 | 0.0/1 | 0.75/0.69 | 23 |  |
| Josh Allen | QB | BUF | gooma-s-family-league | 19.6 | 35.1 | -15.6 | `td_variance` |  | 37.3/44 | 1.0/5 | 1.00/1.00 | 3 |  |
| Sam Darnold | QB | SEA | gooma-s-family-league | 14.2 | 29.4 | -15.2 | `unexplained` |  | 26.7/18 | 1.3/5 | 1.00/0.80 | 28 |  |
| DeVonta Smith | WR | PHI | gooma-s-family-league | 14.9 | 0.0 | 14.9 | `blowout_script` | `volume_down` | 11.3/4 | 1.0/0 | 0.80/0.76 | -27 |  |
| Cade Otton | TE | TB | gooma-s-family-league | 6.8 | 21.5 | -14.7 | `volume_up` |  | 5.0/9 | 0.0/1 | 0.90/0.90 | 1 |  |
| Chris Olave | WR | NO | gooma-s-family-league | 13.3 | 27.6 | -14.3 | `unexplained` |  | 11.0/11 | 0.0/1 | 0.86/0.86 | -17 |  |
| Jakobi Meyers | WR | JAX | gooma-s-family-league | 9.8 | 23.8 | -14.1 | `unexplained` |  | 11.0/12 | 0.0/1 | 0.88/0.78 | 18 | Parker Washington |
| Baker Mayfield | QB | TB | gooma-s-family-league | 14.4 | 28.2 | -13.8 | `td_variance` |  | 40.3/47 | 1.7/4 | 1.00/1.00 | 1 |  |
| Raheim Sanders | RB | CLE | gooma-s-family-league | 9.2 | 22.7 | -13.5 | `teammate_out` | `volume_up` | 4.0/24 | 0.0/2 | 0.23/0.51 | 14 | Quinshon Judkins |

**`e_pts`** (15 shown)

| player | pos | team | league | predicted | actual | error | reason | secondary | vol exp/act | TD exp/act | snap% trail/act | margin | teammate out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Chuba Hubbard | RB | CAR | gooma-s-family-league | 16.9 | 39.5 | -22.6 | `unexplained` |  | 24.7/33 | 1.7/3 | 0.85/0.76 | 17 |  |
| Jaxon Smith-Njigba | WR | SEA | gooma-s-family-league | 21.1 | 42.1 | -21.0 | `td_variance` |  | 7.0/9 | 0.7/3 | 0.79/0.73 | 28 |  |
| Spencer Rattler | QB | NO | gooma-s-family-league | 9.9 | 30.9 | -21.0 | `teammate_out` | `volume_up` | 14.5/39 | 1.0/4 | 0.55/1.00 | -17 | Tyler Shough |
| Ted Hurst III | WR | TB | gooma-s-family-league | 6.3 | 25.5 | -19.2 | `teammate_out` | `volume_up` | 5.3/9 | 0.7/2 | 0.62/0.92 | 1 | Chris Godwin Jr. |
| Jameson Williams | WR | DET | gooma-s-family-league | 13.5 | 31.5 | -18.0 | `volume_up` | `td_variance` | 5.7/11 | 0.3/2 | 0.81/0.89 | 7 |  |
| Josh Allen | QB | BUF | gooma-s-family-league | 17.7 | 35.1 | -17.4 | `td_variance` |  | 37.3/44 | 1.0/5 | 1.00/1.00 | 3 |  |
| Quentin Johnston | WR | LAC | gooma-s-family-league | 7.7 | 24.6 | -16.9 | `volume_up` |  | 3.3/8 | 0.0/1 | 0.75/0.69 | 23 |  |
| Justin Herbert | QB | LAC | gooma-s-family-league | 16.0 | 32.6 | -16.6 | `td_variance` |  | 28.3/35 | 1.3/4 | 1.00/1.00 | 23 |  |
| DeVonta Smith | WR | PHI | gooma-s-family-league | 16.1 | 0.0 | 16.1 | `blowout_script` | `volume_down` | 11.3/4 | 1.0/0 | 0.80/0.76 | -27 |  |
| Jakobi Meyers | WR | JAX | gooma-s-family-league | 9.1 | 23.8 | -14.7 | `unexplained` |  | 11.0/12 | 0.0/1 | 0.88/0.78 | 18 | Parker Washington |
| Joe Milton III | QB | PHI | gooma-s-family-league | 16.5 | 2.0 | 14.5 | `blowout_script` | `volume_down` | 31.0/20 | 2.0/0 | 1.00/0.76 | -27 |  |
| Sam Darnold | QB | SEA | gooma-s-family-league | 15.4 | 29.4 | -14.0 | `unexplained` |  | 26.7/18 | 1.3/5 | 1.00/0.80 | 28 |  |
| Jordan Love | QB | GB | gooma-s-family-league | 15.7 | 29.3 | -13.6 | `td_variance` |  | 29.7/37 | 1.7/4 | 0.98/1.00 | -3 |  |
| Drake London | WR | ATL | gooma-s-family-league | 13.4 | 26.6 | -13.2 | `unexplained` |  | 11.0/12 | 0.3/1 | 0.87/0.94 | -14 |  |
| Cade Otton | TE | TB | gooma-s-family-league | 8.5 | 21.5 | -13.0 | `volume_up` |  | 5.0/9 | 0.0/1 | 0.90/0.90 | 1 |  |

**Did not play, predicted > 5 (`model_components`, 11 players; status layer, not scored)**

Gameday inactive list (nflverse weekly_rosters, posted ~90 min before kickoff; the pre-lock run and serve act on it): 8 of 11 on the gameday inactive list. The rest dressed and did not play, or were never listed.

| player | pos | team | league | predicted | on inactive list |
|---|---|---|---|---|---|
| Jahmyr Gibbs | RB | DET | gooma-s-family-league | 22.9 | yes |
| D'Andre Swift | RB | CHI | gooma-s-family-league | 14.6 | yes |
| Kyler Murray | QB | MIN | gooma-s-family-league | 13.3 | no |
| Ollie Gordon II | RB | MIA | gooma-s-family-league | 9.7 | yes |
| Tre Harris | WR | LAC | we-can-think-of-something-funny | 8.1 | yes |
| Eli Raridon | TE | NE | we-can-think-of-something-funny | 7.8 | no |
| Darren Waller | TE | CAR | gooma-s-family-league | 7.7 | yes |
| Chris Godwin Jr. | WR | TB | gooma-s-family-league | 7.0 | yes |
| Chris Rodriguez Jr. | RB | JAX | gooma-s-family-league | 6.2 | yes |
| Rashod Bateman | WR | BAL | gooma-s-family-league | 6.1 | yes |
| Daniel Jones | QB | IND | we-can-think-of-something-funny | 5.3 | no |

## Candidate signals (derived)

For each reason class, the share of the model's played big misses it explains, the features that would carry the signal, and whether each is served (among the 90 frozen `inputs` of `model/serving_config.json`), pruned (built by `model.features`, dropped by the Phase 2 SHAP prune) or not built. A served feature that still misses means the signal is in the inputs but the week's value was not (`tm_out_*` are read from the report as of serve time: a teammate ruled out after the last run is invisible). A reason whose features are all served is not a new-feature candidate; one whose share is high and whose features are pruned or not built is.

| reason | share of model big misses | features that carry the signal | status in `serving_config.json` inputs |
|---|---|---|---|
| `volume_up` | 30% (50) | `opps_l1`, `opps_l2`, `opps_l3`, `target_share_l1`, `carry_share_l1`, `role_score`, `role_rank_pos`, `opps_trend` | served: `opps_l1`, `opps_l2`, `opps_l3`, `target_share_l1`, `carry_share_l1`, `role_score`, `role_rank_pos` ; not built: `opps_trend` |
| `volume_down` | 5% (9) | `opps_l1`, `opps_l2`, `opps_l3`, `target_share_l1`, `carry_share_l1`, `role_score`, `role_rank_pos`, `opps_trend` | served: `opps_l1`, `opps_l2`, `opps_l3`, `target_share_l1`, `carry_share_l1`, `role_score`, `role_rank_pos` ; not built: `opps_trend` |
| `teammate_out` | 5% (9) | `tm_out_above_n`, `tm_out_group_opps`, `tm_out_targets_all`, `tm_out_carries_all`, `tm_group_size` | served: `tm_out_above_n`, `tm_out_group_opps`, `tm_out_targets_all`, `tm_out_carries_all`, `tm_group_size` |
| `blowout_script` | 3% (5) | `team_spread`, `implied_team_total`, `total_line` | served: `team_spread`, `implied_team_total`, `total_line` |
| `left_early` | 5% (9) | `snap_pct_l1`, `inj_weeks_since_report`, `inj_report_status`, `inj_practice_status` | served: `snap_pct_l1`, `inj_weeks_since_report` ; pruned: `inj_report_status`, `inj_practice_status` |
| `td_variance` | 24% (41) | `td_luck_rush_std`, `td_luck_rec_std`, `td_luck_pass_std`, `td_luck_total_std`, `td_luck_total_prev` | served: `td_luck_rush_std`, `td_luck_rec_std`, `td_luck_pass_std`, `td_luck_total_std`, `td_luck_total_prev` |
| `inactive_missed` | 76 rows, counted apart (41 of 76 on the gameday inactive list) | status layer (`ff.status`, Sleeper `injury_status`, the nflverse report, the gameday inactive list), not a feature | n/a |

## Limits

- Rules, not judgment: thresholds are fixed (35% and 3+ opportunities (QB 6+) for a volume call, 25% or 3 opportunities for 'as expected', snap share < 60% of trailing, margin >= 17, TDs 1.5 from the trailing rate). Priority order: left_early, teammate_out, blowout_script, volume, td_variance. A row can satisfy two; the second is `secondary_reason`.
- Expected volume is the trailing mean of his earlier played weeks this season, not E_opps (not frozen per week) and not the model's own component predictions (not frozen either). A player with no earlier week this season can only be `td_variance`-free `unexplained`, `left_early` (never: no trailing snaps) or `inactive_missed`.
- Teammate out is read from that week's depth chart against `data/player_weeks.csv` and `data/lineups_played.csv`; `data/status.csv` is a snapshot of the upcoming week with no week column and is not used. A teammate who is simply untracked (never a stats row this season) is not counted as out.
- Margins come from `data/defense_vs_pos.csv` (points allowed, `ALL` rows); a week without them has no `blowout_script`.
- Two weeks of misses are a list, not a distribution; read the reason shares after six.
