# Kursor Engine 3.1 alpha 1

A UCI chess engine with a rating-conditioned move policy, strategic forecasts, a value network and a small plan preference model trained from paired self-play. This experimental release uses Stockfish for tactical search. The stable branch stays on 2.1.

## Portable build for Apple Silicon

Download the **macOS arm64 ZIP** from the [prerelease](https://github.com/jaxels1/kursor-engine/releases/tag/v3.1.0-alpha.1). Extract the whole folder and point your UCI chess GUI at the KursorEngine executable. Keep the adjacent _internal directory in place. Python, libraries, weights and Stockfish 19 are bundled. The executable is ad hoc signed and has no Apple notarization. The automatic source archives are separate and require setup.

## From source

Use Python 3.10 or newer with Stockfish on PATH or set STOCKFISH to its executable path. In the project folder run

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python kursor.py
```

Send the following commands one line at a time. Wait for readyok after isready and for bestmove after go.

```text
uci
isready
ucinewgame
setoption name UCI_Elo value 2000
setoption name Style value Balanced
position startpos moves e2e4 e7e5
go nodes 140000
quit
```

GoalSearch defaults to true and uses 3.1. Switch it off to use the 2.1 planner. ExplainPlans prints a trace for completed strategic searches. The 850–2199 setting is a training input. The engine scales node budgets approximately, supports short-clock fallbacks and does not support pondering. It handles standard chess only.

## Paired self-play

From 360 candidate positions, 203 had two distinct strategic continuations that passed the tactical and balance filters. We paired the top engine move with a strategically different move within 100 centipawns. Each pair used the same random seed for both arms and three seeds in total. A lower-cost policy used three Stockfish candidates at 900 nodes and the value network to play both sides until a terminal result or claimable draw. A branch commits only to the first move. Its forecast continuation is not forced.

The new regression learns how differences in 32 plan features relate to score differences. A separate control accounts for the initial engine score gap. The released checkpoint adds a bounded adjustment to each candidate within 100 centipawns, relative to the search leader. All existing neural networks stayed frozen. This is a small pilot with 168 training, 18 validation and 17 test roots. See [results](RESULTS.md).

## License

Source and model weights use GPLv3. The project uses NumPy and [python-chess](https://github.com/niklasf/python-chess). The portable archive includes the [Stockfish 19 source reference](https://github.com/official-stockfish/Stockfish/tree/sf_19), build information and license notices. Training drew on [Lichess game data](https://database.lichess.org/).
