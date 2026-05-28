# Buy/Sell Calculator

This repo now has a two-step workflow:

1. `trainer` downloads or reads historical daily price CSVs and trains a model.
2. `buy_sell_calculator` loads the saved model and scores a CSV with buy, sell, or hold signals.

The model is intentionally simple and transparent:

- CSV input with `Date,Open,High,Low,Close,Volume`
- Intraday-aware features such as VWAP deviation, ATR-normalized range, RSI divergence, overnight gap, and volume surge
- A two-hidden-layer MLP trained with mini-batch SGD, learning-rate decay, and early stopping
- MFE/MAE-based labeling over a forward bar horizon instead of plain future-close labels
- Confidence gating, transaction costs, and max-drawdown tracking in backtests
- Saved scaler and model weights in a portable text file

Important: model files created by older versions of this repo use `BUYSELL_MODEL_V1`. The current code writes `BUYSELL_MODEL_V2`, so retrain your models before running live inference.

This project is for education and experimentation. It is not financial advice.

## Build on Windows

Recommended for `cmd.exe` with CMake and Visual Studio Build Tools:

```bat
cmake -S . -B build
cmake --build build --config Release
```

If you prefer MinGW-w64, use a recent toolchain with C++17 filesystem support. Very old GCC builds such as `6.x` are too old for this repo.

## Train a model

Train from one or more downloaded symbols:

```bat
.\build\trainer.exe --symbols-file data\sample_symbols.txt --model-out models\model.txt
```

Train from existing CSV files on disk:

```bat
.\build\trainer.exe --data-dir data\downloads --model-out models\model.txt
```

Useful trainer options:

```text
--symbol <ticker>       Download daily history for one symbol and include it
--alpaca-bars-symbol <ticker>  Download Alpaca historical bars for one symbol
--symbols-file <path>   Text file with one ticker per line
--data <path>           Existing CSV to include in training
--data-dir <path>       Directory of CSV files to include in training
--download-dir <path>   Where downloaded CSV files are stored
--alpaca-timeframe <tf> Alpaca timeframe such as 1Min or 5Min
--alpaca-start <utc>    Alpaca start time in ISO-8601 UTC format
--alpaca-end <utc>      Alpaca end time in ISO-8601 UTC format
--alpaca-feed <feed>    Alpaca feed: iex, sip, or otc
--alpaca-limit <count>  Max bars per Alpaca page
--model-out <path>      Output model file
--train-ratio <0-1>     Chronological train split per dataset
--horizon <bars>        Forward labeling horizon in bars
--threshold <decimal>   Return threshold for buy/sell labels
--min-confidence <0-1>  Confidence gate for live and backtest actions
--round-trip-cost <x>   Total round-trip trading cost fraction
--epochs <count>        Gradient descent steps
--learning-rate <rate>  Training learning rate
--l2 <value>            L2 regularization strength
--batch-size <count>    Mini-batch size for SGD
--patience <count>      Early stopping patience in epochs
--hidden1 <count>       Width of the first hidden layer
--hidden2 <count>       Width of the second hidden layer
--signal-confirmations <count>  Live bar confirmations before acting
```

## Train on intraday Alpaca bars

Set credentials in environment variables:

```bat
set ALPACA_CLIENT_ID=your-client-id
set ALPACA_CLIENT_SECRET=your-client-secret
```

Download 1-minute bars for one symbol and train an intraday model:

```bat
.\build\trainer.exe --alpaca-bars-symbol AAPL --alpaca-timeframe 1Min --alpaca-start 2024-05-01T13:30:00Z --alpaca-end 2024-05-31T20:00:00Z --alpaca-feed iex --download-dir data\intraday --model-out models\model_intraday.txt --horizon 5 --threshold 0.001 --min-confidence 0.60 --round-trip-cost 0.0002 --epochs 2500 --learning-rate 0.05 --l2 0.001 --batch-size 32 --patience 20 --hidden1 32 --hidden2 16 --signal-confirmations 3
```

What this means:

- `1Min` trains on 1-minute bars
- `--horizon 5` predicts 5 bars ahead, which is 5 minutes for `1Min`
- `--threshold 0.001` means buy or sell labels kick in around a 0.10% move using MFE/MAE labeling
- `--min-confidence 0.60` prevents low-confidence trades from triggering live actions or backtest entries
- `--round-trip-cost 0.0002` models 2 bps of total trading friction per round trip
- the downloaded CSV is written into `data\intraday`

You can repeat `--alpaca-bars-symbol` to include more than one ticker in the same training run.

## Run the signal program

```bat
.\build\buy_sell_calculator.exe --model models\model.txt --data data\sample_prices.csv
```

Run continuously and print updates as the input file changes:

```bat
.\build\buy_sell_calculator.exe --model models\model.txt --data data\sample_prices.csv --watch --poll-ms 1000
```

This mode is useful when another process keeps refreshing the CSV with newer market bars.

## Live brokerage data

The executable can now watch a CSV and rescore it every second or every few seconds, and it also supports direct Alpaca polling for live trade updates.

Set credentials in environment variables:

```bat
set ALPACA_CLIENT_ID=your-client-id
set ALPACA_CLIENT_SECRET=your-client-secret
```

Then start live polling for one symbol:

```bat
.\build\buy_sell_calculator.exe --model models\model_intraday.txt --data data\intraday\AAPL_1Min_2024-05-01T13_30_00Z_2024-05-31T20_00_00Z.csv --alpaca-symbol AAPL --alpaca-feed iex --poll-ms 250 --starting-capital 10000 --stop-loss 0.005 --exit-buy-prob 0.25
```

Optional live-tracker setting:

```text
--starting-capital <n>  Paper tracker starting cash (default 10000)
--stop-loss <x>         Fractional stop-loss for live paper exits
--exit-buy-prob <x>     Exit a long when buy probability falls below this
--entry-live-bars <n>   Start acting after n live bars instead of waiting for full live-only warmup
--status-ms <n>         Print a live heartbeat every n ms when no new trade arrives (0 disables)
```

How live Alpaca mode works:

- `--data` still supplies the historical seed bars needed to build features
- the program uses your Alpaca paper key and secret from environment variables
- it polls Alpaca's latest trade endpoint for the chosen symbol
- each new trade updates an in-memory 1-minute bar inside a rolling deque instead of one ever-growing bar
- it runs the ML model and a simple `10MA vs 20MA` crossover strategy side by side on the same live bars
- live actions use the model's confidence gate plus bar confirmations before entering or exiting
- the live console keeps a fixed comparison dashboard on screen instead of scrolling every update
- the dashboard shows summary status above, then the ML model and the `10MA/20MA` method side by side with actions, positions, equity, and PnL
- when no new trade arrives, the console can emit a lightweight heartbeat instead of going silent
- backoff is applied automatically after repeated Alpaca request failures

This implementation does not log keys or secrets.

On startup, live mode first asks Alpaca for recent completed `1Min` bars so it does not always begin from zero. If Alpaca returns enough recent bars, the signal can start in `live-only` mode immediately. If not, the output will still say `seed+live` until enough live bars accumulate.

By default, live actions wait for the full live-only warmup before trading. On a 1-minute model with a 20-bar lookback, that is currently 40 live bars, or about 40 minutes if Alpaca cannot backfill enough recent bars for your current time of day. For quicker testing, you can shorten the trading gate while keeping the same feature scoring:

```bat
.\build\buy_sell_calculator.exe --model models\model_intraday.txt --data data\intraday\AAPL_1Min_2024-05-01T13_30_00Z_2024-05-31T20_00_00Z.csv --alpaca-symbol AAPL --alpaca-feed iex --poll-ms 250 --starting-capital 10000 --stop-loss 0.005 --exit-buy-prob 0.25 --entry-live-bars 10
```

That starts acting after 10 live bars instead of 40, but those early trades may still be based on `seed+live` context rather than fully live-only bars if startup backfill did not already fill the full window.

Note: `--poll-ms 250` means four polls per second. This repo still uses Alpaca's REST latest-trade endpoint, not a websocket stream, so true millisecond-by-millisecond updates are not realistic.

Also note that `--alpaca-feed iex` is a narrower feed than `sip`, so it can naturally look burstier even for active names. If your Alpaca plan includes SIP access, `--alpaca-feed sip` usually yields more frequent trade updates.

## What you need to do

1. Build the executables.
2. Set `ALPACA_CLIENT_ID` and `ALPACA_CLIENT_SECRET` in your shell.
3. Retrain your model with the current `trainer.exe` so you get a `BUYSELL_MODEL_V2` file.
4. Use `--min-confidence`, `--round-trip-cost`, and `--signal-confirmations` instead of relying on raw class probabilities alone.
5. Run `buy_sell_calculator.exe` with that intraday model and the downloaded intraday CSV as `--data`.
6. Keep the symbol the same between training and live polling at first, so the seed bars match the live feed.

## About NASDAQ-wide training

A local CLI should not blindly try to fetch every stock ever listed on NASDAQ. That dataset is very large, provider-dependent, and usually rate-limited or paid.

The practical path in this repo is:

- Start with one ticker or a small symbols file.
- Let `trainer` download each symbol's daily history.
- Scale up by adding more symbols or training from a directory of CSV files.

## Included sample files

- `data/sample_prices.csv`: local example CSV in the required format
- `data/sample_symbols.txt`: small starter watchlist for training
