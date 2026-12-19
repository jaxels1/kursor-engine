# Kursor Engine

Kursor 2.1 is a UCI chess engine combining a rating-conditioned neural move policy, a learned forecast of strategic events, a small value network and adaptive Stockfish search. It outputs legal moves over standard input and output.

## Setup

Install Python 3.10 or newer, NumPy, python-chess and Stockfish. Stockfish is a separate executable and is not bundled.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python kursor.py
```

Enter `uci` to see the supported options. Set `STOCKFISH` to an executable path before launch. To run from a chess GUI, configure it to launch `kursor.py` using the Python environment with the dependencies installed. On macOS and Linux the script is executable. A GUI that only accepts an executable may need a launcher script pointing to the virtual environment's Python.

## Options and behavior

- `UCI_Elo` sets the model's conditioning input from 850 to 2199. It is not a certified rating.
- `Style` selects Balanced, Attacker, Builder or Trader.

The engine supports the standard position commands, legal root move restrictions, clocks, move times, stop and new game. It uses adaptive node budgets. The `nodes` and `depth` settings scale those budgets approximately and are not strict depth or total-node limits. With a short time limit or an interrupted search, it returns the highest-ranked policy move available, or the first legal allowed move if the policy has not finished. Infinite analysis holds the result until stop. Pondering is not supported.

The included networks are the Kursor 2.1 policy, strategy and Colab value checkpoints. The evaluator's contribution uses the tested 2× weighting. Results depend on settings, Stockfish version, time control and opponent. Historical benchmarks are exploratory and do not certify Elo or human similarity.

## Tests

```sh
python test_uci.py
```

The tests require Stockfish on PATH or set through `STOCKFISH`.

## License and data

The source and included weights are distributed under GPL-3.0. The engine uses [python-chess](https://github.com/niklasf/python-chess) under GPL-3.0-or-later and communicates with [Stockfish](https://github.com/official-stockfish/Stockfish), which is GPL-3.0. The opening profile and model training drew on publicly available Lichess game data. The exact composition and redistribution rights of original training data have not been independently audited.
