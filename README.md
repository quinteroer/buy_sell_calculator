# Buy/Sell Calculator

This repo now has a two-step workflow:

1. `trainer` downloads or reads historical daily price CSVs and trains a model.
2. `buy_sell_calculator` loads the saved model and scores a CSV with buy, sell, or hold signals.

The model is intentionally simple and transparent:

- CSV input with `Date,Open,High,Low,Close,Volume`
- Technical indicators such as moving-average gaps, momentum, RSI, volatility, and volume ratio
- A multiclass softmax regression model trained with gradient descent
- Saved scaler and model weights in a portable text file

This project is for education and experimentation. It is not financial advice.

## Build

```powershell
cmake -S . -B build
cmake --build build --config Release
```

## Train a model

Train from one or more downloaded symbols:

```powershell
.\build\trainer.exe --symbols-file data\sample_symbols.txt --model-out models\model.txt
.\build\trainer.exe --alpaca-bars-symbol AAPL --alpaca-timeframe 1Min --alpaca-start 2024-05-01T13:30:00Z --alpaca-end 2024-05-31T20:00:00Z --alpaca-feed iex --download-dir data\intraday --model-out models\model_intraday.txt --horizon 5 --threshold 0.001 --epochs 2500 --learning-rate 0.05 --l2 0.001
```

Train from existing CSV files on disk:

```powershell
.\build\trainer.exe --data-dir data --model-out models\model.txt
```

Useful trainer options:

```text
--symbol <ticker>       Download daily history for one symbol and include it
--symbols-file <path>   Text file with one ticker per line
--data <path>           Existing CSV to include in training
--data-dir <path>       Directory of CSV files to include in training
--download-dir <path>   Where downloaded CSV files are stored
--model-out <path>      Output model file
--train-ratio <0-1>     Chronological train split per dataset
--horizon <days>        Forward labeling horizon
--threshold <decimal>   Return threshold for buy/sell labels
--epochs <count>        Gradient descent steps
--learning-rate <rate>  Training learning rate
--l2 <value>            L2 regularization strength
```

## Run the signal program

```powershell
.\build\buy_sell_calculator.exe --model models\model.txt --data data\sample_prices.csv
```

## About NASDAQ-wide training

A local CLI should not blindly try to fetch every stock ever listed on NASDAQ. That dataset is very large, provider-dependent, and usually rate-limited or paid.

The practical path in this repo is:

- Start with one ticker or a small symbols file.
- Let `trainer` download each symbol's daily history.
- Scale up by adding more symbols or training from a directory of CSV files.

## Included sample files

- `data/sample_prices.csv`: local example CSV in the required format
- `data/sample_symbols.txt`: small starter watchlist for training
