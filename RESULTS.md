# Kursor 3.1 alpha 1 evaluation

We ran 32 full games on eight openings with reversed colors against both baselines at the 2000 setting, using Balanced style and the same adaptive node rules. Both sides used independent one-thread Stockfish 19 instances. The games began after ten fixed plies and included claimable draws.

| Opponent | 3.1 wins | Draws | Losses | Points | Opening-pair bootstrap 95% interval |
|---|---:|---:|---:|---:|---:|
| 2.1 | 5 | 8 | 3 | 9/16 | 40.6%–68.8% |
| 3.0 Outcome | 3 | 4 | 9 | 5/16 | 15.6%–43.8% |

The match does not establish a strength improvement. Intervals resample only eight opening pairs and should be treated as exploratory. No absolute Elo was measured.

## Move comparison

427 non-forced positions came from 64 other January 2024 Lichess games where both players were rated 1900–2100. Rankings measure the recorded move in each distribution with memory reset and the game history supplied. Both 3.x versions had the same aggregate match rates at this precision.

| Version | Top 1 | Top 3 | Mean probability assigned to the human move |
|---|---:|---:|---:|
| 2.1 | 44.5% | 78.2% | 37.45% |
| 3.0 | 43.3% | 75.9% | 37.98% |
| 3.1 | 43.3% | 75.9% | 37.96% |

A separate 18,000-node Stockfish review counted drops of at least 200 centipawns as blunders. The 3.1 blunder rates were 4.67% against 2.1 and 3.33% against 3.0. The humans in the eight original games supplying the openings had an 11.39% rate. These games reached different positions, and the small human sample limits generalization. Move agreement alone cannot establish human equivalence.

## Training check

The fit used 609 paired comparisons covering 1,218 terminal games. 367 pairs had unequal results. On the 51 comparisons from 17 unseen roots, mean squared score-difference error was 0.30418 with plan features and 0.30423 with the engine gap alone. The incremental signal is weak.
