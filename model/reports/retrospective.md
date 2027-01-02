# Retrospective

What each comparator got most wrong in every completed week, and why, judged on the scoreboard's identical rows (`python -m model.retrospective`, run after `model.scoreboard`). It explains misses; it is not the adoption gate.

Weeks post-mortemed: 2026 wk4, 2026 wk5, 2026 wk6, 2026 wk7, 2026 wk8, 2026 wk9, 2026 wk10, 2026 wk11, 2026 wk12, 2026 wk13, 2026 wk14, 2026 wk15, 2026 wk16. A big miss is |predicted - actual| >= 12 points in the league's scoring, one row per player-week per comparator (the `gooma-s-family-league` row where he is rostered there, else the first other league alphabetically). Comparators: `model_components` (E_pts_model), `sleeper`, `e_pts`.

## Drift: pick accuracy by week

From `data/model_eval.csv`, pooled over leagues (the scoreboard's number). Cumulative mean and the week-to-week standard deviation of the weekly values.

| comparator | 2026 wk04 | 2026 wk05 | 2026 wk06 | 2026 wk07 | 2026 wk08 | 2026 wk09 | 2026 wk10 | 2026 wk11 | 2026 wk12 | 2026 wk13 | 2026 wk14 | 2026 wk15 | 2026 wk16 | mean | week sd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `model_components` | 0.679 | 0.675 | 0.645 | 0.672 | 0.666 | 0.683 | 0.664 | 0.658 | 0.694 | 0.673 | 0.693 | 0.679 | 0.661 | 0.672 | 0.014 |
| `model_flat` | 0.670 | 0.670 | 0.638 | 0.673 | 0.667 | 0.689 | 0.658 | 0.661 | 0.686 | 0.660 | 0.689 | 0.683 | 0.668 | 0.670 | 0.014 |
| `model_blend` | 0.678 | 0.674 | 0.643 | 0.676 | 0.668 | 0.687 | 0.659 | 0.658 | 0.691 | 0.667 | 0.691 | 0.682 | 0.663 | 0.672 | 0.014 |
| `sleeper` | 0.644 | 0.700 | 0.635 | 0.673 | 0.666 | 0.682 | 0.657 | 0.664 | 0.698 | 0.671 | 0.676 | 0.681 | 0.667 | 0.670 | 0.018 |
| `e_pts` | 0.647 | 0.668 | 0.636 | 0.673 | 0.666 | 0.674 | 0.657 | 0.654 | 0.693 | 0.654 | 0.673 | 0.674 | 0.663 | 0.664 | 0.015 |

No comparator is trending: every span move is inside twice its week-to-week standard deviation.

## Why the big misses happened

Share of each comparator's big misses by reason, all weeks pooled. `inactive_missed` (predicted > 5, did not play) is outside the scored rows and is counted apart: it is the status layer's miss, not the model's. Learnable = the pre-kickoff record could in principle have carried the signal (`volume_up`, `volume_down`, `teammate_out`, `blowout_script`); noise = `td_variance`, `left_early`, `unexplained`.

| comparator | big misses | `left_early` | `teammate_out` | `blowout_script` | `volume_up` | `volume_down` | `td_variance` | `unexplained` | learnable | noise | `inactive_missed` (apart) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `model_components` | 195 | 10 (5%) | 10 (5%) | 5 (3%) | 59 (30%) | 11 (6%) | 48 (25%) | 52 (27%) | 44% | 56% | 91 |
| `sleeper` | 196 | 13 (7%) | 11 (6%) | 7 (4%) | 57 (29%) | 14 (7%) | 48 (24%) | 46 (23%) | 45% | 55% | 61 |
| `e_pts` | 215 | 9 (4%) | 11 (5%) | 7 (3%) | 61 (28%) | 18 (8%) | 49 (23%) | 60 (28%) | 45% | 55% | 85 |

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
| 2026 wk15 | 13.5 | 13.8 | 13.0 |
| 2026 wk16 | 12.4 | 13.0 | 13.2 |

## Band coverage: actuals against the frozen p10 / p90

Share of played rows (PPR, `data/player_weeks.csv` against `data/model_pts.csv`) inside the frozen band, above p90 and below p10, by position and pooled, all post-mortemed weeks. The band is recalibrated with `serving_config.json` `recalibration.mode`; a tail over 10% is where `underage_by_position` would stretch it (model/ensemble.py).

| position | n | inside [p10, p90] | above p90 | below p10 |
|---|---|---|---|---|
| QB | 454 | 80.2% | 11.5% | 8.4% |
| RB | 966 | 81.9% | 10.2% | 7.9% |
| WR | 1645 | 78.9% | 12.7% | 8.4% |
| TE | 953 | 81.1% | 11.6% | 7.2% |
| ALL | 4018 | 80.3% | 11.7% | 8.0% |

Targets: 80% inside, 10% above, 10% below. A tail over 10% is short (stretch it), one under 10% is slack (shrink only on a say-so).

## Top 15 misses, 2026 week 16

Each comparator's largest played misses that week with the evidence behind the reason (expected = trailing mean over his earlier played weeks this season; volume = pass attempts + carries for a QB, carries + targets otherwise; margin = his team's final margin).

**`model_components`** (13 shown)

| player | pos | team | league | predicted | actual | error | reason | secondary | vol exp/act | TD exp/act | snap% trail/act | margin | teammate out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Samaje Perine | RB | CIN | gooma-s-family-league | 9.7 | 31.6 | -21.9 | `teammate_out` | `volume_up` | 6.3/24 | 0.3/2 | 0.32/0.72 | 18 | Chase Brown |
| Pat Bryant | WR | DEN | gooma-s-family-league | 10.4 | 27.1 | -16.7 | `volume_up` |  | 7.7/11 | 1.3/1 | 0.70/0.73 | -4 |  |
| Brock Purdy | QB | SF | gooma-s-family-league | 19.2 | 2.6 | 16.5 | `td_variance` |  | 36.7/35 | 3.0/0 | 0.97/1.00 | -11 |  |
| Audric Estime | RB | NO | we-can-think-of-something-funny | 7.2 | 23.7 | -16.5 | `volume_up` | `td_variance` | 10.0/18 | 0.7/2 | 0.41/0.45 | 25 |  |
| Caleb Douglas | WR | MIA | gooma-s-family-league | 10.6 | 26.0 | -15.4 | `volume_up` |  | 3.7/13 | 0.3/0 | 0.67/0.83 | -2 |  |
| George Pickens | WR | DAL | gooma-s-family-league | 16.4 | 31.3 | -14.9 | `volume_up` | `td_variance` | 8.3/15 | 0.0/2 | 0.75/0.87 | -6 |  |
| Savion Williams | WR | GB | where-you-at | 5.0 | 19.5 | -14.5 | `unexplained` |  | 5.3/8 | 0.0/1 | 0.62/0.60 | -2 |  |
| Antonio Williams | WR | WAS | we-can-think-of-something-funny | 9.3 | 23.3 | -14.0 | `unexplained` |  | 6.7/6 | 0.3/1 | 0.66/0.79 | 7 |  |
| Parker Washington | WR | JAX | gooma-s-family-league | 14.9 | 1.4 | 13.5 | `volume_down` |  | 11.3/7 | 0.3/0 | 0.74/0.73 | 6 |  |
| Derrick Henry | RB | BAL | gooma-s-family-league | 13.7 | 0.4 | 13.3 | `td_variance` |  | 17.7/17 | 0.7/0 | 0.55/0.46 | 3 |  |
| Emeka Egbuka | WR | TB | gooma-s-family-league | 10.5 | 22.9 | -12.4 | `volume_up` |  | 5.3/9 | 0.0/1 | 0.83/0.78 | 17 |  |
| Caleb Williams | QB | CHI | gooma-s-family-league | 19.7 | 7.4 | 12.3 | `unexplained` |  | 36.0/33 | 2.3/1 | 1.00/1.00 | 2 |  |
| Jacory Croskey-Merritt | RB | WAS | gooma-s-family-league | 8.9 | 21.2 | -12.3 | `volume_up` |  | 15.0/24 | 0.3/1 | 0.51/0.60 | 7 |  |

**`sleeper`** (14 shown)

| player | pos | team | league | predicted | actual | error | reason | secondary | vol exp/act | TD exp/act | snap% trail/act | margin | teammate out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Samaje Perine | RB | CIN | gooma-s-family-league | 10.9 | 31.6 | -20.7 | `teammate_out` | `volume_up` | 6.3/24 | 0.3/2 | 0.32/0.72 | 18 | Chase Brown |
| Brock Purdy | QB | SF | gooma-s-family-league | 20.1 | 2.6 | 17.4 | `td_variance` |  | 36.7/35 | 3.0/0 | 0.97/1.00 | -11 |  |
| George Pickens | WR | DAL | gooma-s-family-league | 14.9 | 31.3 | -16.4 | `volume_up` | `td_variance` | 8.3/15 | 0.0/2 | 0.75/0.87 | -6 |  |
| Audric Estime | RB | NO | we-can-think-of-something-funny | 7.8 | 23.7 | -15.9 | `volume_up` | `td_variance` | 10.0/18 | 0.7/2 | 0.41/0.45 | 25 |  |
| Parker Washington | WR | JAX | gooma-s-family-league | 16.2 | 1.4 | 14.8 | `volume_down` |  | 11.3/7 | 0.3/0 | 0.74/0.73 | 6 |  |
| Savion Williams | WR | GB | where-you-at | 5.0 | 19.5 | -14.5 | `unexplained` |  | 5.3/8 | 0.0/1 | 0.62/0.60 | -2 |  |
| Antonio Williams | WR | WAS | we-can-think-of-something-funny | 9.3 | 23.3 | -14.0 | `unexplained` |  | 6.7/6 | 0.3/1 | 0.66/0.79 | 7 |  |
| Caleb Douglas | WR | MIA | gooma-s-family-league | 12.2 | 26.0 | -13.8 | `volume_up` |  | 3.7/13 | 0.3/0 | 0.67/0.83 | -2 |  |
| Derrick Henry | RB | BAL | gooma-s-family-league | 14.1 | 0.4 | 13.7 | `td_variance` |  | 17.7/17 | 0.7/0 | 0.55/0.46 | 3 |  |
| Emeka Egbuka | WR | TB | gooma-s-family-league | 9.4 | 22.9 | -13.5 | `volume_up` |  | 5.3/9 | 0.0/1 | 0.83/0.78 | 17 |  |
| Pat Bryant | WR | DEN | gooma-s-family-league | 14.1 | 27.1 | -13.0 | `volume_up` |  | 7.7/11 | 1.3/1 | 0.70/0.73 | -4 |  |
| Marvin Harrison Jr. | WR | HOU | we-can-think-of-something-funny | 5.7 | 18.6 | -12.9 | `unexplained` |  | 6.3/8 | 0.3/1 | 0.60/0.72 | 4 |  |
| Jacory Croskey-Merritt | RB | WAS | gooma-s-family-league | 8.7 | 21.2 | -12.5 | `volume_up` |  | 15.0/24 | 0.3/1 | 0.51/0.60 | 7 |  |
| Khalil Shakir | WR | BUF | gooma-s-family-league | 11.1 | 23.3 | -12.2 | `unexplained` |  | 7.7/10 | 1.0/1 | 0.69/0.66 | 4 |  |

**`e_pts`** (15 shown)

| player | pos | team | league | predicted | actual | error | reason | secondary | vol exp/act | TD exp/act | snap% trail/act | margin | teammate out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Samaje Perine | RB | CIN | gooma-s-family-league | 9.7 | 31.6 | -21.9 | `teammate_out` | `volume_up` | 6.3/24 | 0.3/2 | 0.32/0.72 | 18 | Chase Brown |
| Audric Estime | RB | NO | we-can-think-of-something-funny | 7.9 | 23.7 | -15.8 | `volume_up` | `td_variance` | 10.0/18 | 0.7/2 | 0.41/0.45 | 25 |  |
| George Pickens | WR | DAL | gooma-s-family-league | 15.8 | 31.3 | -15.5 | `volume_up` | `td_variance` | 8.3/15 | 0.0/2 | 0.75/0.87 | -6 |  |
| Brock Purdy | QB | SF | gooma-s-family-league | 17.8 | 2.6 | 15.2 | `td_variance` |  | 36.7/35 | 3.0/0 | 0.97/1.00 | -11 |  |
| Antonio Williams | WR | WAS | we-can-think-of-something-funny | 8.6 | 23.3 | -14.7 | `unexplained` |  | 6.7/6 | 0.3/1 | 0.66/0.79 | 7 |  |
| Caleb Douglas | WR | MIA | gooma-s-family-league | 11.7 | 26.0 | -14.3 | `volume_up` |  | 3.7/13 | 0.3/0 | 0.67/0.83 | -2 |  |
| Derrick Henry | RB | BAL | gooma-s-family-league | 14.7 | 0.4 | 14.3 | `td_variance` |  | 17.7/17 | 0.7/0 | 0.55/0.46 | 3 |  |
| Pat Bryant | WR | DEN | gooma-s-family-league | 13.1 | 27.1 | -14.0 | `volume_up` |  | 7.7/11 | 1.3/1 | 0.70/0.73 | -4 |  |
| Savion Williams | WR | GB | where-you-at | 5.8 | 19.5 | -13.7 | `unexplained` |  | 5.3/8 | 0.0/1 | 0.62/0.60 | -2 |  |
| Emeka Egbuka | WR | TB | gooma-s-family-league | 9.5 | 22.9 | -13.4 | `volume_up` |  | 5.3/9 | 0.0/1 | 0.83/0.78 | 17 |  |
| Khalil Shakir | WR | BUF | gooma-s-family-league | 10.1 | 23.3 | -13.2 | `unexplained` |  | 7.7/10 | 1.0/1 | 0.69/0.66 | 4 |  |
| Jacory Croskey-Merritt | RB | WAS | gooma-s-family-league | 8.1 | 21.2 | -13.1 | `volume_up` |  | 15.0/24 | 0.3/1 | 0.51/0.60 | 7 |  |
| Parker Washington | WR | JAX | gooma-s-family-league | 14.3 | 1.4 | 12.9 | `volume_down` |  | 11.3/7 | 0.3/0 | 0.74/0.73 | 6 |  |
| Garrett Wilson | WR | NYJ | gooma-s-family-league | 13.0 | 25.6 | -12.6 | `unexplained` |  | 7.0/8 | 0.3/1 | 0.82/0.76 | 34 |  |
| Marvin Harrison Jr. | WR | HOU | we-can-think-of-something-funny | 6.0 | 18.6 | -12.6 | `unexplained` |  | 6.3/8 | 0.3/1 | 0.60/0.72 | 4 |  |

**Did not play, predicted > 5 (`model_components`, 11 players; status layer, not scored)**

Gameday inactive list (nflverse weekly_rosters, posted ~90 min before kickoff; the pre-lock run and serve act on it): 4 of 11 on the gameday inactive list. The rest dressed and did not play, or were never listed.

| player | pos | team | league | predicted | on inactive list |
|---|---|---|---|---|---|
| Chase Brown | RB | CIN | gooma-s-family-league | 14.2 | yes |
| Zach Charbonnet | RB | SEA | gooma-s-family-league | 13.0 | yes |
| Jawhar Jordan | RB | HOU | we-can-think-of-something-funny | 8.4 | no |
| Eli Raridon | TE | NE | we-can-think-of-something-funny | 7.9 | no |
| Mack Hollins | WR | NE | gooma-s-family-league | 7.9 | no |
| Tank Dell | WR | HOU | gooma-s-family-league | 6.5 | yes |
| Kyler Murray | QB | MIN | gooma-s-family-league | 6.3 | no |
| Ty Simpson | QB | LA | we-can-think-of-something-funny | 5.3 | no |
| Isaac TeSlaa | WR | DET | we-can-think-of-something-funny | 5.2 | yes |
| Kyle McCord | QB | MIA | gooma-s-family-league | 5.1 | no |
| MarShawn Lloyd | RB | GB | gooma-s-family-league | 5.1 | no |

## Candidate signals (derived)

For each reason class, the share of the model's played big misses it explains, the features that would carry the signal, and whether each is served (among the 90 frozen `inputs` of `model/serving_config.json`), pruned (built by `model.features`, dropped by the Phase 2 SHAP prune) or not built. A served feature that still misses means the signal is in the inputs but the week's value was not (`tm_out_*` are read from the report as of serve time: a teammate ruled out after the last run is invisible). A reason whose features are all served is not a new-feature candidate; one whose share is high and whose features are pruned or not built is.

| reason | share of model big misses | features that carry the signal | status in `serving_config.json` inputs |
|---|---|---|---|
| `volume_up` | 30% (59) | `opps_l1`, `opps_l2`, `opps_l3`, `target_share_l1`, `carry_share_l1`, `role_score`, `role_rank_pos`, `opps_trend` | served: `opps_l1`, `opps_l2`, `opps_l3`, `target_share_l1`, `carry_share_l1`, `role_score`, `role_rank_pos` ; not built: `opps_trend` |
| `volume_down` | 6% (11) | `opps_l1`, `opps_l2`, `opps_l3`, `target_share_l1`, `carry_share_l1`, `role_score`, `role_rank_pos`, `opps_trend` | served: `opps_l1`, `opps_l2`, `opps_l3`, `target_share_l1`, `carry_share_l1`, `role_score`, `role_rank_pos` ; not built: `opps_trend` |
| `teammate_out` | 5% (10) | `tm_out_above_n`, `tm_out_group_opps`, `tm_out_targets_all`, `tm_out_carries_all`, `tm_group_size` | served: `tm_out_above_n`, `tm_out_group_opps`, `tm_out_targets_all`, `tm_out_carries_all`, `tm_group_size` |
| `blowout_script` | 3% (5) | `team_spread`, `implied_team_total`, `total_line` | served: `team_spread`, `implied_team_total`, `total_line` |
| `left_early` | 5% (10) | `snap_pct_l1`, `inj_weeks_since_report`, `inj_report_status`, `inj_practice_status` | served: `snap_pct_l1`, `inj_weeks_since_report` ; pruned: `inj_report_status`, `inj_practice_status` |
| `td_variance` | 25% (48) | `td_luck_rush_std`, `td_luck_rec_std`, `td_luck_pass_std`, `td_luck_total_std`, `td_luck_total_prev` | served: `td_luck_rush_std`, `td_luck_rec_std`, `td_luck_pass_std`, `td_luck_total_std`, `td_luck_total_prev` |
| `inactive_missed` | 91 rows, counted apart (46 of 91 on the gameday inactive list) | status layer (`ff.status`, Sleeper `injury_status`, the nflverse report, the gameday inactive list), not a feature | n/a |

## Limits

- Rules, not judgment: thresholds are fixed (35% and 3+ opportunities (QB 6+) for a volume call, 25% or 3 opportunities for 'as expected', snap share < 60% of trailing, margin >= 17, TDs 1.5 from the trailing rate). Priority order: left_early, teammate_out, blowout_script, volume, td_variance. A row can satisfy two; the second is `secondary_reason`.
- Expected volume is the trailing mean of his earlier played weeks this season, not E_opps (not frozen per week) and not the model's own component predictions (not frozen either). A player with no earlier week this season can only be `td_variance`-free `unexplained`, `left_early` (never: no trailing snaps) or `inactive_missed`.
- Teammate out is read from that week's depth chart against `data/player_weeks.csv` and `data/lineups_played.csv`; `data/status.csv` is a snapshot of the upcoming week with no week column and is not used. A teammate who is simply untracked (never a stats row this season) is not counted as out.
- Margins come from `data/defense_vs_pos.csv` (points allowed, `ALL` rows); a week without them has no `blowout_script`.
- Two weeks of misses are a list, not a distribution; read the reason shares after six.
