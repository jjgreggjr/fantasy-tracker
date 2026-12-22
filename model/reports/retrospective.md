# Retrospective

What each comparator got most wrong in every completed week, and why, judged on the scoreboard's identical rows (`python -m model.retrospective`, run after `model.scoreboard`). It explains misses; it is not the adoption gate.

Weeks post-mortemed: 2026 wk4, 2026 wk5, 2026 wk6, 2026 wk7, 2026 wk8, 2026 wk9, 2026 wk10, 2026 wk11, 2026 wk12, 2026 wk13, 2026 wk14, 2026 wk15. A big miss is |predicted - actual| >= 12 points in the league's scoring, one row per player-week per comparator (the `gooma-s-family-league` row where he is rostered there, else the first other league alphabetically). Comparators: `model_components` (E_pts_model), `sleeper`, `e_pts`.

## Drift: pick accuracy by week

From `data/model_eval.csv`, pooled over leagues (the scoreboard's number). Cumulative mean and the week-to-week standard deviation of the weekly values.

| comparator | 2026 wk04 | 2026 wk05 | 2026 wk06 | 2026 wk07 | 2026 wk08 | 2026 wk09 | 2026 wk10 | 2026 wk11 | 2026 wk12 | 2026 wk13 | 2026 wk14 | 2026 wk15 | mean | week sd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `model_components` | 0.679 | 0.675 | 0.645 | 0.672 | 0.666 | 0.683 | 0.664 | 0.658 | 0.694 | 0.673 | 0.693 | 0.679 | 0.673 | 0.014 |
| `model_flat` | 0.670 | 0.670 | 0.638 | 0.673 | 0.667 | 0.689 | 0.658 | 0.661 | 0.686 | 0.660 | 0.689 | 0.683 | 0.670 | 0.015 |
| `model_blend` | 0.678 | 0.674 | 0.643 | 0.676 | 0.668 | 0.687 | 0.659 | 0.658 | 0.691 | 0.667 | 0.691 | 0.682 | 0.673 | 0.015 |
| `sleeper` | 0.644 | 0.700 | 0.635 | 0.673 | 0.666 | 0.682 | 0.657 | 0.664 | 0.698 | 0.671 | 0.676 | 0.681 | 0.671 | 0.019 |
| `e_pts` | 0.647 | 0.668 | 0.636 | 0.673 | 0.666 | 0.674 | 0.657 | 0.654 | 0.693 | 0.654 | 0.673 | 0.674 | 0.664 | 0.015 |

No comparator is trending: every span move is inside twice its week-to-week standard deviation.

## Why the big misses happened

Share of each comparator's big misses by reason, all weeks pooled. `inactive_missed` (predicted > 5, did not play) is outside the scored rows and is counted apart: it is the status layer's miss, not the model's. Learnable = the pre-kickoff record could in principle have carried the signal (`volume_up`, `volume_down`, `teammate_out`, `blowout_script`); noise = `td_variance`, `left_early`, `unexplained`.

| comparator | big misses | `left_early` | `teammate_out` | `blowout_script` | `volume_up` | `volume_down` | `td_variance` | `unexplained` | learnable | noise | `inactive_missed` (apart) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `model_components` | 182 | 10 (5%) | 9 (5%) | 5 (3%) | 53 (29%) | 10 (5%) | 46 (25%) | 49 (27%) | 42% | 58% | 80 |
| `sleeper` | 182 | 13 (7%) | 10 (5%) | 7 (4%) | 51 (28%) | 13 (7%) | 46 (25%) | 42 (23%) | 45% | 55% | 54 |
| `e_pts` | 198 | 9 (5%) | 10 (5%) | 7 (4%) | 55 (28%) | 17 (9%) | 46 (23%) | 54 (27%) | 45% | 55% | 76 |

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

## Band coverage: actuals against the frozen p10 / p90

Share of played rows (PPR, `data/player_weeks.csv` against `data/model_pts.csv`) inside the frozen band, above p90 and below p10, by position and pooled, all post-mortemed weeks. The band is recalibrated with `serving_config.json` `recalibration.mode`; a tail over 10% is where `underage_by_position` would stretch it (model/ensemble.py).

| position | n | inside [p10, p90] | above p90 | below p10 |
|---|---|---|---|---|
| QB | 416 | 80.0% | 12.3% | 7.7% |
| RB | 883 | 81.7% | 10.4% | 7.9% |
| WR | 1510 | 78.7% | 12.8% | 8.5% |
| TE | 878 | 81.2% | 11.7% | 7.1% |
| ALL | 3687 | 80.2% | 11.9% | 7.9% |

Targets: 80% inside, 10% above, 10% below. A tail over 10% is short (stretch it), one under 10% is slack (shrink only on a say-so).

## Top 15 misses, 2026 week 15

Each comparator's largest played misses that week with the evidence behind the reason (expected = trailing mean over his earlier played weeks this season; volume = pass attempts + carries for a QB, carries + targets otherwise; margin = his team's final margin).

**`model_components`** (14 shown)

| player | pos | team | league | predicted | actual | error | reason | secondary | vol exp/act | TD exp/act | snap% trail/act | margin | teammate out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Drake London | WR | ATL | gooma-s-family-league | 17.1 | 0.0 | 17.1 | `left_early` | `volume_down` | 11.0/1 | 0.7/0 | 0.91/0.28 | 1 |  |
| Tetairoa McMillan | WR | CAR | gooma-s-family-league | 17.4 | 34.1 | -16.7 | `td_variance` |  | 7.3/6 | 0.7/2 | 0.84/0.85 | 25 |  |
| DJ Moore | WR | BUF | gooma-s-family-league | 12.7 | 29.3 | -16.6 | `td_variance` |  | 6.7/8 | 0.3/2 | 0.70/0.56 | 6 |  |
| Audric Estime | RB | NO | we-can-think-of-something-funny | 5.9 | 22.3 | -16.4 | `td_variance` |  | 9.7/7 | 0.0/2 | 0.43/0.35 | 12 |  |
| CeeDee Lamb | WR | DAL | gooma-s-family-league | 19.2 | 4.1 | 15.1 | `volume_down` |  | 10.3/4 | 0.7/0 | 0.84/0.93 | -7 |  |
| Fernando Mendoza | QB | LV | gooma-s-family-league | 12.9 | 28.0 | -15.1 | `td_variance` |  | 33.0/28 | 1.3/3 | 0.93/1.00 | -1 |  |
| Reggie Virgil | WR | ARI | we-can-think-of-something-funny | 4.9 | 18.9 | -14.0 | `volume_up` |  | 3.7/9 | 0.7/1 | 0.49/0.74 | -21 |  |
| Caleb Williams | QB | CHI | gooma-s-family-league | 18.7 | 32.5 | -13.9 | `unexplained` |  | 38.0/41 | 2.3/2 | 1.00/1.00 | -6 |  |
| Baker Mayfield | QB | TB | gooma-s-family-league | 17.6 | 3.9 | 13.8 | `td_variance` |  | 43.0/38 | 2.3/0 | 1.00/1.00 | -12 |  |
| Eli Raridon | TE | NE | we-can-think-of-something-funny | 5.3 | 19.0 | -13.7 | `volume_up` |  | 2.3/7 | 0.3/1 | 0.62/0.61 | 3 |  |
| Khalil Shakir | WR | BUF | gooma-s-family-league | 11.4 | 25.0 | -13.6 | `unexplained` |  | 7.7/6 | 0.7/1 | 0.71/0.57 | 6 |  |
| Joe Milton III | QB | PHI | gooma-s-family-league | 9.3 | 22.8 | -13.5 | `unexplained` |  | 29.0/27 | 2.0/2 | 0.92/0.87 | -8 |  |
| Jordan Addison | WR | MIN | gooma-s-family-league | 10.1 | 23.6 | -13.5 | `volume_up` |  | 4.7/10 | 0.0/1 | 0.69/0.89 | -3 |  |
| Zachariah Branch | WR | ATL | we-can-think-of-something-funny | 3.8 | 17.1 | -13.3 | `unexplained` |  | 4.0/4 | 0.0/1 | 0.41/0.58 | 1 |  |

**`sleeper`** (15 shown)

| player | pos | team | league | predicted | actual | error | reason | secondary | vol exp/act | TD exp/act | snap% trail/act | margin | teammate out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Drake London | WR | ATL | gooma-s-family-league | 18.1 | 0.0 | 18.1 | `left_early` | `volume_down` | 11.0/1 | 0.7/0 | 0.91/0.28 | 1 |  |
| Tetairoa McMillan | WR | CAR | gooma-s-family-league | 16.5 | 34.1 | -17.6 | `td_variance` |  | 7.3/6 | 0.7/2 | 0.84/0.85 | 25 |  |
| Audric Estime | RB | NO | we-can-think-of-something-funny | 6.2 | 22.3 | -16.1 | `td_variance` |  | 9.7/7 | 0.0/2 | 0.43/0.35 | 12 |  |
| CeeDee Lamb | WR | DAL | gooma-s-family-league | 19.4 | 4.1 | 15.3 | `volume_down` |  | 10.3/4 | 0.7/0 | 0.84/0.93 | -7 |  |
| DJ Moore | WR | BUF | gooma-s-family-league | 14.2 | 29.3 | -15.1 | `td_variance` |  | 6.7/8 | 0.3/2 | 0.70/0.56 | 6 |  |
| Zachariah Branch | WR | ATL | we-can-think-of-something-funny | 2.9 | 17.1 | -14.2 | `unexplained` |  | 4.0/4 | 0.0/1 | 0.41/0.58 | 1 |  |
| Caleb Williams | QB | CHI | gooma-s-family-league | 18.4 | 32.5 | -14.1 | `unexplained` |  | 38.0/41 | 2.3/2 | 1.00/1.00 | -6 |  |
| Baker Mayfield | QB | TB | gooma-s-family-league | 17.9 | 3.9 | 14.0 | `td_variance` |  | 43.0/38 | 2.3/0 | 1.00/1.00 | -12 |  |
| Khalil Shakir | WR | BUF | gooma-s-family-league | 11.1 | 25.0 | -13.9 | `unexplained` |  | 7.7/6 | 0.7/1 | 0.71/0.57 | 6 |  |
| Eli Raridon | TE | NE | we-can-think-of-something-funny | 5.1 | 19.0 | -13.9 | `volume_up` |  | 2.3/7 | 0.3/1 | 0.62/0.61 | 3 |  |
| Reggie Virgil | WR | ARI | we-can-think-of-something-funny | 5.0 | 18.9 | -13.9 | `volume_up` |  | 3.7/9 | 0.7/1 | 0.49/0.74 | -21 |  |
| Jordan Addison | WR | MIN | gooma-s-family-league | 9.8 | 23.6 | -13.8 | `volume_up` |  | 4.7/10 | 0.0/1 | 0.69/0.89 | -3 |  |
| Joe Milton III | QB | PHI | gooma-s-family-league | 9.8 | 22.8 | -13.0 | `unexplained` |  | 29.0/27 | 2.0/2 | 0.92/0.87 | -8 |  |
| Fernando Mendoza | QB | LV | gooma-s-family-league | 15.6 | 28.0 | -12.4 | `td_variance` |  | 33.0/28 | 1.3/3 | 0.93/1.00 | -1 |  |
| Amon-Ra St. Brown | WR | DET | gooma-s-family-league | 18.7 | 6.4 | 12.3 | `left_early` | `volume_down` | 10.7/3 | 0.3/0 | 0.86/0.42 | 3 |  |

**`e_pts`** (15 shown)

| player | pos | team | league | predicted | actual | error | reason | secondary | vol exp/act | TD exp/act | snap% trail/act | margin | teammate out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Drake London | WR | ATL | gooma-s-family-league | 19.6 | 0.0 | 19.6 | `left_early` | `volume_down` | 11.0/1 | 0.7/0 | 0.91/0.28 | 1 |  |
| Tetairoa McMillan | WR | CAR | gooma-s-family-league | 16.1 | 34.1 | -18.0 | `td_variance` |  | 7.3/6 | 0.7/2 | 0.84/0.85 | 25 |  |
| Baker Mayfield | QB | TB | gooma-s-family-league | 20.0 | 3.9 | 16.1 | `td_variance` |  | 43.0/38 | 2.3/0 | 1.00/1.00 | -12 |  |
| Audric Estime | RB | NO | we-can-think-of-something-funny | 6.4 | 22.3 | -15.9 | `td_variance` |  | 9.7/7 | 0.0/2 | 0.43/0.35 | 12 |  |
| DJ Moore | WR | BUF | gooma-s-family-league | 14.0 | 29.3 | -15.3 | `td_variance` |  | 6.7/8 | 0.3/2 | 0.70/0.56 | 6 |  |
| Reggie Virgil | WR | ARI | we-can-think-of-something-funny | 3.6 | 18.9 | -15.3 | `volume_up` |  | 3.7/9 | 0.7/1 | 0.49/0.74 | -21 |  |
| CeeDee Lamb | WR | DAL | gooma-s-family-league | 18.9 | 4.1 | 14.8 | `volume_down` |  | 10.3/4 | 0.7/0 | 0.84/0.93 | -7 |  |
| Eli Raridon | TE | NE | we-can-think-of-something-funny | 4.7 | 19.0 | -14.3 | `volume_up` |  | 2.3/7 | 0.3/1 | 0.62/0.61 | 3 |  |
| Zachariah Branch | WR | ATL | we-can-think-of-something-funny | 3.5 | 17.1 | -13.6 | `unexplained` |  | 4.0/4 | 0.0/1 | 0.41/0.58 | 1 |  |
| Khalil Shakir | WR | BUF | gooma-s-family-league | 11.4 | 25.0 | -13.6 | `unexplained` |  | 7.7/6 | 0.7/1 | 0.71/0.57 | 6 |  |
| Caleb Williams | QB | CHI | gooma-s-family-league | 19.4 | 32.5 | -13.1 | `unexplained` |  | 38.0/41 | 2.3/2 | 1.00/1.00 | -6 |  |
| Jordan Addison | WR | MIN | gooma-s-family-league | 10.6 | 23.6 | -13.0 | `volume_up` |  | 4.7/10 | 0.0/1 | 0.69/0.89 | -3 |  |
| Joe Milton III | QB | PHI | gooma-s-family-league | 9.8 | 22.8 | -13.0 | `unexplained` |  | 29.0/27 | 2.0/2 | 0.92/0.87 | -8 |  |
| Jacory Croskey-Merritt | RB | WAS | gooma-s-family-league | 14.1 | 1.4 | 12.7 | `unexplained` |  | 16.3/12 | 1.0/0 | 0.51/0.42 | -1 |  |
| Fernando Mendoza | QB | LV | gooma-s-family-league | 15.4 | 28.0 | -12.6 | `td_variance` |  | 33.0/28 | 1.3/3 | 0.93/1.00 | -1 |  |

**Did not play, predicted > 5 (`model_components`, 4 players; status layer, not scored)**

Gameday inactive list (nflverse weekly_rosters, posted ~90 min before kickoff; the pre-lock run and serve act on it): 1 of 4 on the gameday inactive list. The rest dressed and did not play, or were never listed.

| player | pos | team | league | predicted | on inactive list |
|---|---|---|---|---|---|
| Jake Ferguson | TE | DAL | gooma-s-family-league | 6.9 | yes |
| Kyler Murray | QB | MIN | gooma-s-family-league | 6.1 | no |
| Kyle McCord | QB | MIA | gooma-s-family-league | 5.6 | no |
| Daniel Jones | QB | ATL | we-can-think-of-something-funny | 5.1 | no |

## Candidate signals (derived)

For each reason class, the share of the model's played big misses it explains, the features that would carry the signal, and whether each is served (among the 90 frozen `inputs` of `model/serving_config.json`), pruned (built by `model.features`, dropped by the Phase 2 SHAP prune) or not built. A served feature that still misses means the signal is in the inputs but the week's value was not (`tm_out_*` are read from the report as of serve time: a teammate ruled out after the last run is invisible). A reason whose features are all served is not a new-feature candidate; one whose share is high and whose features are pruned or not built is.

| reason | share of model big misses | features that carry the signal | status in `serving_config.json` inputs |
|---|---|---|---|
| `volume_up` | 29% (53) | `opps_l1`, `opps_l2`, `opps_l3`, `target_share_l1`, `carry_share_l1`, `role_score`, `role_rank_pos`, `opps_trend` | served: `opps_l1`, `opps_l2`, `opps_l3`, `target_share_l1`, `carry_share_l1`, `role_score`, `role_rank_pos` ; not built: `opps_trend` |
| `volume_down` | 5% (10) | `opps_l1`, `opps_l2`, `opps_l3`, `target_share_l1`, `carry_share_l1`, `role_score`, `role_rank_pos`, `opps_trend` | served: `opps_l1`, `opps_l2`, `opps_l3`, `target_share_l1`, `carry_share_l1`, `role_score`, `role_rank_pos` ; not built: `opps_trend` |
| `teammate_out` | 5% (9) | `tm_out_above_n`, `tm_out_group_opps`, `tm_out_targets_all`, `tm_out_carries_all`, `tm_group_size` | served: `tm_out_above_n`, `tm_out_group_opps`, `tm_out_targets_all`, `tm_out_carries_all`, `tm_group_size` |
| `blowout_script` | 3% (5) | `team_spread`, `implied_team_total`, `total_line` | served: `team_spread`, `implied_team_total`, `total_line` |
| `left_early` | 5% (10) | `snap_pct_l1`, `inj_weeks_since_report`, `inj_report_status`, `inj_practice_status` | served: `snap_pct_l1`, `inj_weeks_since_report` ; pruned: `inj_report_status`, `inj_practice_status` |
| `td_variance` | 25% (46) | `td_luck_rush_std`, `td_luck_rec_std`, `td_luck_pass_std`, `td_luck_total_std`, `td_luck_total_prev` | served: `td_luck_rush_std`, `td_luck_rec_std`, `td_luck_pass_std`, `td_luck_total_std`, `td_luck_total_prev` |
| `inactive_missed` | 80 rows, counted apart (42 of 80 on the gameday inactive list) | status layer (`ff.status`, Sleeper `injury_status`, the nflverse report, the gameday inactive list), not a feature | n/a |

## Limits

- Rules, not judgment: thresholds are fixed (35% and 3+ opportunities (QB 6+) for a volume call, 25% or 3 opportunities for 'as expected', snap share < 60% of trailing, margin >= 17, TDs 1.5 from the trailing rate). Priority order: left_early, teammate_out, blowout_script, volume, td_variance. A row can satisfy two; the second is `secondary_reason`.
- Expected volume is the trailing mean of his earlier played weeks this season, not E_opps (not frozen per week) and not the model's own component predictions (not frozen either). A player with no earlier week this season can only be `td_variance`-free `unexplained`, `left_early` (never: no trailing snaps) or `inactive_missed`.
- Teammate out is read from that week's depth chart against `data/player_weeks.csv` and `data/lineups_played.csv`; `data/status.csv` is a snapshot of the upcoming week with no week column and is not used. A teammate who is simply untracked (never a stats row this season) is not counted as out.
- Margins come from `data/defense_vs_pos.csv` (points allowed, `ALL` rows); a week without them has no `blowout_script`.
- Two weeks of misses are a list, not a distribution; read the reason shares after six.
