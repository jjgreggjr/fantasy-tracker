# Live scoreboard

## Summary

- Gate: MET, 12 of 6 completed weeks scored (model minus Sleeper +0.004 pick accuracy).
- Pick accuracy, pooled on identical rows: model 0.675, sleeper 0.671, e_pts 0.665.
- Lineup efficiency (points / hindsight-best lineup, pooled over 44 league-weeks): e_pts 83.3%, model 85.4%, sleeper 84.3%, call 84.2%, actual 92.1%.
- Offense-only efficiency (QB/RB/WR/TE, the like-for-like number): e_pts 84.2%, model 86.4%, sleeper 85.2%, call 85.2%, actual 83.9%.
- Lineup wins (highest total of e_pts / model / sleeper / call): e_pts 25, model 28, sleeper 26, call 29.

**Adoption gate: the model earns recipe preference only when it beats Sleeper's projection on pick accuracy over at least 6 completed 2026 weeks.**

**Gate status: MET.** 12 of 6 completed weeks scored (2026 wk4, 2026 wk5, 2026 wk6, 2026 wk7, 2026 wk8, 2026 wk9, 2026 wk10, 2026 wk11, 2026 wk12, 2026 wk13, 2026 wk14, 2026 wk15). Pooled pick accuracy on identical rows: model (E_pts_model) 0.675, Sleeper 0.671 (difference 0.004). 

Week-blocked 95% interval for that difference: [-0.005, +0.012] (informational; the gate is the point estimate over 6+ weeks, as written).

## What is scored

Each completed week, each league, every rostered QB/RB/WR/TE who played, against the platform's own points in that league's scoring (`data/lineups_played.csv`). Five predictions, all frozen before kickoff in `data/model_pts.csv`, all in that league's scoring, scored on the **identical rows**:

| comparator | what it is |
|---|---|
| `model_components` | E_pts_model: the 14 component models composed under the league's scoring (the gate's model) |
| `model_flat` | the 3-library PPR average, moved to the league's scoring by the components' scoring difference |
| `model_blend` | 50/50 average of the two |
| `sleeper` | Sleeper's projection in the league's scoring, captured at serve time |
| `e_pts` | the pipeline's E_pts for the league, captured at serve time (a ranking of opportunity, not a point projection) |

Metrics: **pick accuracy** = over all same-position pairs in a league-week with different actual points, the share where the higher prediction scored more (ties count half); **Spearman** = rank correlation within position-week-league, averaged. Played = an nflverse stats row that week or nonzero points: the model predicts points if he plays, availability is a separate layer, and a player ruled Out has no model row.

## Results, all scored weeks pooled

| comparator | players | pairs | pick accuracy | Spearman |
|---|---|---|---|---|
| `model_components` | 7292 | 163904 | 0.675 | 0.432 |
| `model_flat` | 7292 | 163904 | 0.672 | 0.424 |
| `model_blend` | 7292 | 163904 | 0.674 | 0.430 |
| `sleeper` | 7292 | 163904 | 0.671 | 0.425 |
| `e_pts` | 7292 | 163904 | 0.665 | 0.393 |

### By position

**QB**

| comparator | players | pairs | pick accuracy | Spearman |
|---|---|---|---|---|
| `model_components` | 1123 | 13003 | 0.626 | 0.345 |
| `model_flat` | 1123 | 13003 | 0.629 | 0.352 |
| `model_blend` | 1123 | 13003 | 0.629 | 0.355 |
| `sleeper` | 1123 | 13003 | 0.633 | 0.360 |
| `e_pts` | 1123 | 13003 | 0.609 | 0.296 |

**RB**

| comparator | players | pairs | pick accuracy | Spearman |
|---|---|---|---|---|
| `model_components` | 2151 | 48511 | 0.713 | 0.566 |
| `model_flat` | 2151 | 48511 | 0.712 | 0.563 |
| `model_blend` | 2151 | 48511 | 0.716 | 0.571 |
| `sleeper` | 2151 | 48511 | 0.711 | 0.561 |
| `e_pts` | 2151 | 48511 | 0.706 | 0.549 |

**WR**

| comparator | players | pairs | pick accuracy | Spearman |
|---|---|---|---|---|
| `model_components` | 2901 | 89335 | 0.669 | 0.467 |
| `model_flat` | 2901 | 89335 | 0.665 | 0.458 |
| `model_blend` | 2901 | 89335 | 0.667 | 0.465 |
| `sleeper` | 2901 | 89335 | 0.664 | 0.454 |
| `e_pts` | 2901 | 89335 | 0.660 | 0.444 |

**TE**

| comparator | players | pairs | pick accuracy | Spearman |
|---|---|---|---|---|
| `model_components` | 1117 | 13055 | 0.621 | 0.349 |
| `model_flat` | 1117 | 13055 | 0.609 | 0.322 |
| `model_blend` | 1117 | 13055 | 0.612 | 0.328 |
| `sleeper` | 1117 | 13055 | 0.610 | 0.326 |
| `e_pts` | 1117 | 13055 | 0.598 | 0.284 |

### By week (pick accuracy, pooled over leagues)

| season / week | model_components | model_flat | model_blend | sleeper | e_pts |
|---|---|---|---|---|---|
| 2026 wk04 | 0.679 | 0.670 | 0.678 | 0.644 | 0.647 |
| 2026 wk05 | 0.675 | 0.670 | 0.674 | 0.700 | 0.668 |
| 2026 wk06 | 0.645 | 0.638 | 0.643 | 0.635 | 0.636 |
| 2026 wk07 | 0.672 | 0.673 | 0.676 | 0.673 | 0.673 |
| 2026 wk08 | 0.666 | 0.667 | 0.668 | 0.666 | 0.666 |
| 2026 wk09 | 0.683 | 0.689 | 0.687 | 0.682 | 0.674 |
| 2026 wk10 | 0.664 | 0.658 | 0.659 | 0.657 | 0.657 |
| 2026 wk11 | 0.658 | 0.661 | 0.658 | 0.664 | 0.654 |
| 2026 wk12 | 0.694 | 0.686 | 0.691 | 0.698 | 0.693 |
| 2026 wk13 | 0.673 | 0.660 | 0.667 | 0.671 | 0.654 |
| 2026 wk14 | 0.693 | 0.689 | 0.691 | 0.676 | 0.673 |
| 2026 wk15 | 0.679 | 0.683 | 0.682 | 0.681 | 0.674 |

### By league (pick accuracy, pooled over weeks)

| league | model_components | model_flat | model_blend | sleeper | e_pts |
|---|---|---|---|---|---|
| gooma-s-family-league | 0.672 | 0.668 | 0.671 | 0.668 | 0.661 |
| james-gregg-espn | 0.652 | 0.648 | 0.651 | 0.647 | 0.638 |
| we-can-think-of-something-funny | 0.688 | 0.685 | 0.687 | 0.685 | 0.678 |
| where-you-at | 0.673 | 0.671 | 0.674 | 0.670 | 0.666 |

## Coverage

Played rostered skill players per week (summed over leagues), how many had a model row, and how many made the identical-rows set (a player missing the model, Sleeper or E_pts is dropped from every comparator):

| season | week | played | with a model row | scored |
|---|---|---|---|---|
| 2026 | 4 | 675 | 675 | 675 |
| 2026 | 5 | 631 | 624 | 624 |
| 2026 | 6 | 609 | 596 | 596 |
| 2026 | 7 | 609 | 583 | 583 |
| 2026 | 8 | 610 | 590 | 590 |
| 2026 | 9 | 622 | 608 | 608 |
| 2026 | 10 | 597 | 575 | 570 |
| 2026 | 11 | 578 | 506 | 505 |
| 2026 | 12 | 657 | 651 | 647 |
| 2026 | 13 | 596 | 575 | 571 |
| 2026 | 14 | 653 | 640 | 639 |
| 2026 | 15 | 694 | 689 | 684 |

## Which comparators exist

Non-blank frozen values per league-week in `data/model_pts.csv` (the actual-points column is the recorded league rows):

| season | week | league | model rows | actual rows | model_components | model_flat | model_blend | sleeper | e_pts |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | 4 | gooma-s-family-league | 495 | 211 | 495 | 495 | 495 | 492 | 492 |
| 2026 | 4 | james-gregg-espn | 495 | 143 | 495 | 495 | 495 | 492 | 492 |
| 2026 | 4 | we-can-think-of-something-funny | 495 | 242 | 495 | 495 | 495 | 492 | 492 |
| 2026 | 4 | where-you-at | 495 | 253 | 495 | 495 | 495 | 492 | 492 |
| 2026 | 5 | gooma-s-family-league | 457 | 210 | 457 | 457 | 457 | 454 | 454 |
| 2026 | 5 | james-gregg-espn | 457 | 142 | 457 | 457 | 457 | 454 | 454 |
| 2026 | 5 | we-can-think-of-something-funny | 457 | 242 | 457 | 457 | 457 | 454 | 454 |
| 2026 | 5 | where-you-at | 457 | 253 | 457 | 457 | 457 | 454 | 454 |
| 2026 | 6 | gooma-s-family-league | 424 | 219 | 424 | 424 | 424 | 422 | 422 |
| 2026 | 6 | james-gregg-espn | 424 | 142 | 424 | 424 | 424 | 422 | 422 |
| 2026 | 6 | we-can-think-of-something-funny | 424 | 241 | 424 | 424 | 424 | 422 | 422 |
| 2026 | 6 | where-you-at | 424 | 255 | 424 | 424 | 424 | 422 | 422 |
| 2026 | 7 | gooma-s-family-league | 435 | 218 | 435 | 435 | 435 | 432 | 432 |
| 2026 | 7 | james-gregg-espn | 435 | 143 | 435 | 435 | 435 | 432 | 432 |
| 2026 | 7 | we-can-think-of-something-funny | 435 | 240 | 435 | 435 | 435 | 432 | 432 |
| 2026 | 7 | where-you-at | 435 | 253 | 435 | 435 | 435 | 432 | 432 |
| 2026 | 8 | gooma-s-family-league | 416 | 218 | 416 | 416 | 416 | 414 | 414 |
| 2026 | 8 | james-gregg-espn | 416 | 141 | 416 | 416 | 416 | 414 | 414 |
| 2026 | 8 | we-can-think-of-something-funny | 416 | 242 | 416 | 416 | 416 | 414 | 414 |
| 2026 | 8 | where-you-at | 416 | 251 | 416 | 416 | 416 | 414 | 414 |
| 2026 | 9 | gooma-s-family-league | 433 | 218 | 433 | 433 | 433 | 429 | 427 |
| 2026 | 9 | james-gregg-espn | 433 | 139 | 433 | 433 | 433 | 429 | 427 |
| 2026 | 9 | we-can-think-of-something-funny | 433 | 241 | 433 | 433 | 433 | 429 | 427 |
| 2026 | 9 | where-you-at | 433 | 252 | 433 | 433 | 433 | 429 | 427 |
| 2026 | 10 | gooma-s-family-league | 430 | 221 | 430 | 430 | 430 | 346 | 404 |
| 2026 | 10 | james-gregg-espn | 430 | 141 | 430 | 430 | 430 | 346 | 404 |
| 2026 | 10 | we-can-think-of-something-funny | 430 | 241 | 430 | 430 | 430 | 346 | 404 |
| 2026 | 10 | where-you-at | 430 | 256 | 430 | 430 | 430 | 346 | 404 |
| 2026 | 11 | gooma-s-family-league | 378 | 222 | 378 | 378 | 378 | 316 | 362 |
| 2026 | 11 | james-gregg-espn | 378 | 139 | 378 | 378 | 378 | 316 | 362 |
| 2026 | 11 | we-can-think-of-something-funny | 378 | 241 | 378 | 378 | 378 | 316 | 362 |
| 2026 | 11 | where-you-at | 378 | 254 | 378 | 378 | 378 | 316 | 362 |
| 2026 | 12 | gooma-s-family-league | 492 | 217 | 492 | 492 | 492 | 397 | 466 |
| 2026 | 12 | james-gregg-espn | 492 | 140 | 492 | 492 | 492 | 397 | 466 |
| 2026 | 12 | we-can-think-of-something-funny | 492 | 244 | 492 | 492 | 492 | 397 | 466 |
| 2026 | 12 | where-you-at | 492 | 253 | 492 | 492 | 492 | 397 | 466 |
| 2026 | 13 | gooma-s-family-league | 426 | 221 | 426 | 426 | 426 | 354 | 401 |
| 2026 | 13 | james-gregg-espn | 426 | 139 | 426 | 426 | 426 | 354 | 401 |
| 2026 | 13 | we-can-think-of-something-funny | 426 | 245 | 426 | 426 | 426 | 354 | 401 |
| 2026 | 13 | where-you-at | 426 | 250 | 426 | 426 | 426 | 354 | 401 |
| 2026 | 14 | gooma-s-family-league | 467 | 222 | 467 | 467 | 467 | 394 | 446 |
| 2026 | 14 | james-gregg-espn | 467 | 138 | 467 | 467 | 467 | 394 | 446 |
| 2026 | 14 | we-can-think-of-something-funny | 467 | 246 | 467 | 467 | 467 | 394 | 446 |
| 2026 | 14 | where-you-at | 467 | 251 | 467 | 467 | 467 | 394 | 446 |
| 2026 | 15 | gooma-s-family-league | 509 | 219 | 509 | 509 | 509 | 425 | 482 |
| 2026 | 15 | james-gregg-espn | 509 | 139 | 509 | 509 | 509 | 425 | 482 |
| 2026 | 15 | we-can-think-of-something-funny | 509 | 245 | 509 | 509 | 509 | 425 | 482 |
| 2026 | 15 | where-you-at | 509 | 253 | 509 | 509 | 509 | 425 | 482 |
| 2026 | 16 | gooma-s-family-league | 443 | 0 | 443 | 443 | 443 | 381 | 432 |
| 2026 | 16 | james-gregg-espn | 443 | 0 | 443 | 443 | 443 | 381 | 432 |
| 2026 | 16 | we-can-think-of-something-funny | 443 | 0 | 443 | 443 | 443 | 381 | 432 |
| 2026 | 16 | where-you-at | 443 | 0 | 443 | 443 | 443 | 381 | 432 |

## Lineups: which number should pick my lineup

Each week the pipeline records four lineups per league: optimal by E_pts, by the model, by Sleeper's projection, and the call (frozen slot by slot at kickoff), then scores them with the platform's real points next to the lineup actually started and the `perfect` lineup (the best his roster could have started, in hindsight). Efficiency = points / perfect points. A win is the highest total of e_pts / model / sleeper / call in a league-week (a tie counts for each). `actual` and `perfect` also count K / DEF / IDP slots the recorded lineups may leave empty, so compare lineups on the offense columns (QB/RB/WR/TE). A recorded player with no played row scores 0.

### All leagues pooled

| lineup | total points | offense points | efficiency | offense efficiency | league-weeks | wins | points vs actual |
|---|---|---|---|---|---|---|---|
| e_pts | 5947.4 | 5674.9 | 83.3% | 84.2% | 44 | 25 | -624.2 |
| model | 6094.4 | 5821.9 | 85.4% | 86.4% | 44 | 28 | -477.1 |
| sleeper | 6014.1 | 5741.6 | 84.3% | 85.2% | 44 | 26 | -557.5 |
| call | 6011.2 | 5738.7 | 84.2% | 85.2% | 44 | 29 | -560.3 |
| actual | 6571.6 | 5652.0 | 92.1% | 83.9% | 44 | - | - |
| perfect | 7136.6 | 6737.1 | 100.0% | 100.0% | 44 | - | +565.0 |

### gooma-s-family-league

| season / week | e_pts | model | sleeper | call | actual | perfect | winner |
|---|---|---|---|---|---|---|---|
| 2026 wk04 (b) | 121.8 (67.0%) | 159.9 (88.0%) | 151.1 (83.2%) | 121.8 (67.0%) | 120.8 (66.5%) | 181.7 (100.0%) | model |
| 2026 wk05 (b) | 159.4 (92.6%) | 159.4 (92.6%) | 164.6 (95.6%) | 159.4 (92.6%) | 172.4 (100.1%) | 172.2 (100.0%) | sleeper |
| 2026 wk07 (b) | 134.3 (76.3%) | 157.3 (89.4%) | 157.3 (89.4%) | 157.3 (89.4%) | 174.1 (98.9%) | 176.0 (100.0%) | model / sleeper / call |
| 2026 wk08 | 155.5 (95.1%) | 155.5 (95.1%) | 155.5 (95.1%) | 155.5 (95.1%) | 165.5 (101.2%) | 163.5 (100.0%) | e_pts / model / sleeper / call |
| 2026 wk09 | 136.1 (94.8%) | 136.1 (94.8%) | 136.1 (94.8%) | 136.1 (94.8%) | 157.0 (109.3%) | 143.6 (100.0%) | e_pts / model / sleeper / call |
| 2026 wk10 | 160.9 (98.2%) | 141.9 (86.6%) | 141.9 (86.6%) | 160.9 (98.2%) | 138.1 (84.3%) | 163.8 (100.0%) | e_pts / call |
| 2026 wk11 | 113.6 (73.1%) | 124.9 (80.4%) | 112.4 (72.3%) | 113.6 (73.1%) | 145.9 (93.9%) | 155.4 (100.0%) | model |
| 2026 wk12 | 133.6 (85.0%) | 133.6 (85.0%) | 133.6 (85.0%) | 133.6 (85.0%) | 155.1 (98.7%) | 157.2 (100.0%) | e_pts / model / sleeper / call |
| 2026 wk13 | 108.2 (99.6%) | 108.2 (99.6%) | 108.2 (99.6%) | 108.2 (99.6%) | 113.4 (104.4%) | 108.6 (100.0%) | e_pts / model / sleeper / call |
| 2026 wk14 | 120.0 (78.6%) | 125.0 (81.9%) | 118.4 (77.6%) | 125.0 (81.9%) | 132.4 (86.8%) | 152.6 (100.0%) | model / call |
| 2026 wk15 | 127.3 (95.9%) | 124.9 (94.1%) | 127.3 (95.9%) | 127.3 (95.9%) | 129.9 (97.9%) | 132.7 (100.0%) | e_pts / sleeper / call |

Selected team efficiency, season to date (points / hindsight-best lineup): e_pts 86.1% (offense 86.1%), model 89.4% (offense 89.4%), sleeper 88.2% (offense 88.2%), call 87.8% (offense 87.8%), actual 94.0% (offense 86.3%).

### james-gregg-espn

| season / week | e_pts | model | sleeper | call | actual | perfect | winner |
|---|---|---|---|---|---|---|---|
| 2026 wk04 (b) | 137.6 (80.5%) | 152.2 (89.1%) | 152.2 (89.1%) | 152.2 (89.1%) | 164.2 (96.1%) | 170.9 (100.0%) | model / sleeper / call |
| 2026 wk05 (b) | 162.6 (99.1%) | 162.6 (99.1%) | 162.6 (99.1%) | 162.6 (99.1%) | 168.6 (102.7%) | 164.1 (100.0%) | e_pts / model / sleeper / call |
| 2026 wk07 (b) | 77.8 (66.4%) | 55.8 (47.6%) | 77.8 (66.4%) | 77.8 (66.4%) | 109.5 (93.4%) | 117.2 (100.0%) | e_pts / sleeper / call |
| 2026 wk08 | 83.4 (80.9%) | 83.4 (80.9%) | 83.4 (80.9%) | 83.4 (80.9%) | 91.4 (88.6%) | 103.1 (100.0%) | e_pts / model / sleeper / call |
| 2026 wk09 | 112.2 (92.9%) | 105.7 (87.5%) | 114.3 (94.6%) | 112.2 (92.9%) | 122.7 (101.6%) | 120.7 (100.0%) | sleeper |
| 2026 wk10 | 58.1 (59.6%) | 71.4 (73.2%) | 58.1 (59.6%) | 58.1 (59.6%) | 97.4 (99.8%) | 97.6 (100.0%) | model |
| 2026 wk11 | 80.8 (79.4%) | 80.8 (79.4%) | 80.8 (79.4%) | 80.8 (79.4%) | 90.8 (89.2%) | 101.8 (100.0%) | e_pts / model / sleeper / call |
| 2026 wk12 | 125.9 (81.9%) | 125.9 (81.9%) | 125.9 (81.9%) | 125.9 (81.9%) | 109.9 (71.5%) | 153.7 (100.0%) | e_pts / model / sleeper / call |
| 2026 wk13 | 111.7 (88.2%) | 111.7 (88.2%) | 111.7 (88.2%) | 111.7 (88.2%) | 118.7 (93.7%) | 126.7 (100.0%) | e_pts / model / sleeper / call |
| 2026 wk14 | 117.3 (90.6%) | 116.5 (90.0%) | 117.3 (90.6%) | 117.3 (90.6%) | 129.9 (100.4%) | 129.4 (100.0%) | e_pts / sleeper / call |
| 2026 wk15 | 63.9 (69.5%) | 63.9 (69.5%) | 74.4 (80.9%) | 63.9 (69.5%) | 85.9 (93.4%) | 92.0 (100.0%) | sleeper |

Selected team efficiency, season to date (points / hindsight-best lineup): e_pts 82.1% (offense 82.1%), model 82.0% (offense 82.0%), sleeper 84.1% (offense 84.1%), call 83.2% (offense 83.2%), actual 93.6% (offense 82.0%).

### we-can-think-of-something-funny

| season / week | e_pts | model | sleeper | call | actual | perfect | winner |
|---|---|---|---|---|---|---|---|
| 2026 wk04 (b) | 172.9 (76.0%) | 184.2 (80.9%) | 164.4 (72.2%) | 181.7 (79.8%) | 179.9 (79.0%) | 227.6 (100.0%) | model |
| 2026 wk05 (b) | 147.0 (81.0%) | 145.3 (80.1%) | 133.1 (73.3%) | 145.3 (80.1%) | 156.1 (86.0%) | 181.5 (100.0%) | e_pts |
| 2026 wk07 (b) | 168.7 (69.0%) | 219.1 (89.6%) | 202.3 (82.8%) | 186.3 (76.2%) | 237.4 (97.1%) | 244.4 (100.0%) | model |
| 2026 wk08 | 220.3 (94.2%) | 211.2 (90.3%) | 220.3 (94.2%) | 220.3 (94.2%) | 231.6 (99.0%) | 233.9 (100.0%) | e_pts / sleeper / call |
| 2026 wk09 | 142.7 (89.8%) | 141.0 (88.7%) | 141.0 (88.7%) | 143.3 (90.1%) | 157.3 (98.9%) | 159.0 (100.0%) | call |
| 2026 wk10 | 205.6 (93.5%) | 205.6 (93.5%) | 198.5 (90.3%) | 205.6 (93.5%) | 185.3 (84.3%) | 219.8 (100.0%) | e_pts / model / call |
| 2026 wk11 | 143.1 (88.3%) | 143.1 (88.3%) | 143.1 (88.3%) | 143.1 (88.3%) | 171.1 (105.6%) | 162.1 (100.0%) | e_pts / model / sleeper / call |
| 2026 wk12 | 178.1 (82.7%) | 192.5 (89.3%) | 192.5 (89.3%) | 178.1 (82.7%) | 176.2 (81.8%) | 215.4 (100.0%) | model / sleeper |
| 2026 wk13 | 204.2 (94.0%) | 204.2 (94.0%) | 204.2 (94.0%) | 204.2 (94.0%) | 211.9 (97.6%) | 217.2 (100.0%) | e_pts / model / sleeper / call |
| 2026 wk14 | 197.9 (95.0%) | 197.9 (95.0%) | 189.0 (90.7%) | 197.9 (95.0%) | 201.1 (96.5%) | 208.4 (100.0%) | e_pts / model / call |
| 2026 wk15 | 201.1 (89.5%) | 190.5 (84.7%) | 190.5 (84.7%) | 201.1 (89.5%) | 212.7 (94.6%) | 224.8 (100.0%) | e_pts / call |

Selected team efficiency, season to date (points / hindsight-best lineup): e_pts 86.4% (offense 86.4%), model 88.7% (offense 88.7%), sleeper 86.3% (offense 86.3%), call 87.5% (offense 87.5%), actual 92.4% (offense 85.2%).

### where-you-at

| season / week | e_pts | model | sleeper | call | actual | perfect | winner |
|---|---|---|---|---|---|---|---|
| 2026 wk04 (b) | 89.0 (56.2%) | 84.7 (53.5%) | 67.0 (42.3%) | 84.7 (53.5%) | 177.5 (112.1%) | 158.4 (100.0%) | e_pts |
| 2026 wk05 (b) | 120.7 (69.1%) | 126.5 (72.4%) | 108.3 (62.0%) | 126.5 (72.4%) | 150.2 (86.0%) | 174.7 (100.0%) | model / call |
| 2026 wk07 (b) | 86.2 (57.9%) | 86.2 (57.9%) | 86.2 (57.9%) | 86.2 (57.9%) | 151.6 (101.8%) | 148.9 (100.0%) | e_pts / model / sleeper / call |
| 2026 wk08 | 147.6 (89.7%) | 141.5 (86.0%) | 146.1 (88.8%) | 147.6 (89.7%) | 153.1 (93.0%) | 164.6 (100.0%) | e_pts / call |
| 2026 wk09 | 129.5 (75.7%) | 130.1 (76.1%) | 130.1 (76.1%) | 129.5 (75.7%) | 162.5 (95.0%) | 171.0 (100.0%) | model / sleeper |
| 2026 wk10 | 154.4 (76.7%) | 162.6 (80.8%) | 175.8 (87.4%) | 139.2 (69.2%) | 128.8 (64.0%) | 201.2 (100.0%) | sleeper |
| 2026 wk11 | 116.0 (79.1%) | 125.3 (85.5%) | 123.7 (84.4%) | 126.8 (86.5%) | 113.8 (77.6%) | 146.6 (100.0%) | call |
| 2026 wk12 | 108.0 (65.2%) | 135.1 (81.6%) | 121.9 (73.7%) | 108.0 (65.2%) | 128.6 (77.7%) | 165.5 (100.0%) | model |
| 2026 wk13 | 143.0 (111.9%) | 134.4 (105.2%) | 134.4 (105.2%) | 134.4 (105.2%) | 114.4 (89.5%) | 127.8 (100.0%) | e_pts |
| 2026 wk14 | 135.4 (95.6%) | 135.4 (95.6%) | 135.4 (95.6%) | 135.4 (95.6%) | 140.4 (99.2%) | 141.6 (100.0%) | e_pts / model / sleeper / call |
| 2026 wk15 | 134.1 (85.0%) | 141.6 (89.8%) | 141.6 (89.8%) | 141.6 (89.8%) | 136.6 (86.6%) | 157.7 (100.0%) | model / sleeper / call |

Selected team efficiency, season to date (points / hindsight-best lineup): e_pts 77.6% (offense 80.3%), model 79.8% (offense 83.2%), sleeper 78.0% (offense 80.8%), call 77.3% (offense 80.0%), actual 88.6% (offense 80.5%).

(b) = backfilled week (12 league-weeks): built after the fact from the pre-game roster snapshot and the predictions frozen before kickoff in `data/model_pts.csv`. Backfilled `call` lineups had no status rule (no historical practice / play_prob), and K / DEF / IDP slots have no frozen projection, so they are empty there. A league-week where a serve at kickoff overwrote the frozen rows (under 80% of his projected offensive players still frozen) is not backfilled.

Frozen coverage: gooma-s-family-league 2026 week 6 skipped, only 25% of its projected offensive players have a pre-kickoff prediction (need 80%).

Frozen coverage: james-gregg-espn 2026 week 6 skipped, only 30% of its projected offensive players have a pre-kickoff prediction (need 80%).

Frozen coverage: we-can-think-of-something-funny 2026 week 6 skipped, only 48% of its projected offensive players have a pre-kickoff prediction (need 80%).

Frozen coverage: where-you-at 2026 week 6 skipped, only 68% of its projected offensive players have a pre-kickoff prediction (need 80%).

## Limits

- Frozen means frozen at the last run before each game's kickoff; weeks served before this file existed have no rows and are not scored.
- Few weeks are noise. Pick accuracy moves by several points from week to week; read the interval, not the ranking.
- Snap-only appearances (a player who played and scored zero without a stats row) and non-appearances are not scored.
- The IDP league is scored on skill positions only, like everything else in the repo; bonuses the composition cannot express (`python -m model.serve --columns`) are in the platform's actual points but not in the model's.
