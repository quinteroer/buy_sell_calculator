#include "market_data.hpp"
#include "ml_core.hpp"
#include "moving_average_strategy.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <deque>
#include <exception>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <thread>
#endif

using namespace buy_sell;

namespace {

constexpr std::size_t kMaxLiveBarsToKeep = 512;
constexpr std::size_t kMaxBackoffMs = 10000;
constexpr int kFieldLabelWidth = 20;
constexpr std::size_t kDashboardMetricWidth = 16;
constexpr std::size_t kDashboardMethodWidth = 34;

struct RunOptions {
    std::string dataPath = "data/sample_prices.csv";
    std::string modelPath = "models/model.txt";
    std::size_t recentSignals = 6;
    bool watch = false;
    std::size_t pollIntervalMs = 5000;
    std::size_t statusIntervalMs = 1000;
    std::string alpacaSymbol;
    std::string alpacaFeed = "iex";
    double startingCapital = 10000.0;
    double stopLossFraction = 0.005;
    double exitBuyProbability = 0.25;
    std::size_t entryLiveBars = 0;
};

struct SignalSnapshot {
    std::string date;
    double close = 0.0;
    SignalClass rawSignal = SignalClass::Hold;
    SignalClass signal = SignalClass::Hold;
    std::array<double, kClassCount> probabilities{};
    double confidence = 0.0;
    std::size_t barCount = 0;
};

struct LiveTradeState {
    std::string timestamp;
    double price = 0.0;
    double size = 0.0;
};

struct PaperPortfolio {
    double startingCapital = 10000.0;
    double cash = 10000.0;
    double shares = 0.0;
    double benchmarkEntryPrice = 0.0;
    double positionEntryPrice = 0.0;
    double peakEquity = 10000.0;
    double maxDrawdown = 0.0;
    std::size_t executedTrades = 0;
};

struct PortfolioSnapshot {
    double equity = 0.0;
    double profitLoss = 0.0;
    double percentChange = 0.0;
    double benchmarkEquity = 0.0;
    double benchmarkPercentChange = 0.0;
    double maxDrawdown = 0.0;
};

enum class PortfolioAction {
    EnterLong,
    ExitSignal,
    ExitStopLoss,
    ExitWeakBuy,
    HoldLong,
    StayInCash,
};

struct SignalConfirmationState {
    std::string lastEvaluatedBar;
    SignalClass pendingSignal = SignalClass::Hold;
    std::size_t confirmationCount = 0;
    SignalClass confirmedSignal = SignalClass::Hold;
};

struct StrategyDashboardColumn {
    std::string name;
    std::string recommendation;
    std::string actingSignal;
    std::string action;
    std::string detail;
    std::string equity;
    std::string profitLoss;
    std::string position;
    std::string shares;
    std::string trades;
};

void PrintUsage(const char* executable) {
    std::cout << "Usage: " << executable << " [options]\n"
              << "  --data <path>           CSV containing Date,Open,High,Low,Close,Volume\n"
              << "  --model <path>          Trained model file produced by trainer.exe\n"
              << "  --recent-signals <n>    Number of rows to print (default 6)\n"
              << "  --watch                 Continuously rescore the CSV and print updates\n"
              << "  --poll-ms <ms>          Delay between rescoring passes in watch mode\n"
              << "  --status-ms <ms>        Heartbeat interval in live mode when no new trade arrives (0 disables)\n"
              << "  --alpaca-symbol <sym>   Poll Alpaca latest trades for one symbol\n"
              << "  --alpaca-feed <feed>    Alpaca market data feed (default iex)\n"
              << "  --starting-capital <n>  Paper tracker starting cash (default 10000)\n"
              << "  --stop-loss <x>         Fractional stop-loss for live paper exits (default 0.005)\n"
              << "  --exit-buy-prob <x>     Exit a long when buy probability falls below this (default 0.25)\n"
              << "  --entry-live-bars <n>   Live bars required before acting (default: full live-only warmup)\n"
              << "  --help                  Show this message\n";
}

RunOptions ParseArguments(int argc, char** argv) {
    RunOptions options;
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        auto requireValue = [&](const std::string& name) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing value for " + name);
            }
            return argv[++i];
        };

        if (argument == "--help") {
            PrintUsage(argv[0]);
            std::exit(0);
        } else if (argument == "--data") {
            options.dataPath = requireValue(argument);
        } else if (argument == "--model") {
            options.modelPath = requireValue(argument);
        } else if (argument == "--recent-signals") {
            options.recentSignals = static_cast<std::size_t>(std::stoul(requireValue(argument)));
        } else if (argument == "--watch") {
            options.watch = true;
        } else if (argument == "--poll-ms") {
            options.pollIntervalMs = static_cast<std::size_t>(std::stoul(requireValue(argument)));
        } else if (argument == "--status-ms") {
            options.statusIntervalMs = static_cast<std::size_t>(std::stoul(requireValue(argument)));
        } else if (argument == "--alpaca-symbol") {
            options.alpacaSymbol = requireValue(argument);
        } else if (argument == "--alpaca-feed") {
            options.alpacaFeed = requireValue(argument);
        } else if (argument == "--starting-capital") {
            options.startingCapital = std::stod(requireValue(argument));
        } else if (argument == "--stop-loss") {
            options.stopLossFraction = std::stod(requireValue(argument));
        } else if (argument == "--exit-buy-prob") {
            options.exitBuyProbability = std::stod(requireValue(argument));
        } else if (argument == "--entry-live-bars") {
            options.entryLiveBars = static_cast<std::size_t>(std::stoul(requireValue(argument)));
        } else {
            throw std::runtime_error("Unknown argument: " + argument);
        }
    }

    if (options.pollIntervalMs == 0) {
        throw std::runtime_error("poll-ms must be at least 1.");
    }
    if (!std::isfinite(options.startingCapital) || options.startingCapital <= 0.0) {
        throw std::runtime_error("starting-capital must be greater than 0.");
    }
    if (!std::isfinite(options.stopLossFraction) || options.stopLossFraction < 0.0 || options.stopLossFraction >= 0.10) {
        throw std::runtime_error("stop-loss must be between 0 and 0.10.");
    }
    if (!std::isfinite(options.exitBuyProbability) || options.exitBuyProbability < 0.0 || options.exitBuyProbability >= 1.0) {
        throw std::runtime_error("exit-buy-prob must be between 0 and 1.");
    }
    return options;
}

std::string ReadRequiredEnvironmentVariable(const char* name) {
#if defined(_MSC_VER)
    char* value = nullptr;
    std::size_t length = 0;
    if (_dupenv_s(&value, &length, name) != 0 || value == nullptr || length == 0 || *value == '\0') {
        if (value != nullptr) {
            free(value);
        }
        throw std::runtime_error(std::string("Missing required environment variable: ") + name);
    }
    std::string result(value);
    free(value);
    return result;
#else
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') {
        throw std::runtime_error(std::string("Missing required environment variable: ") + name);
    }
    return value;
#endif
}

std::vector<PriceBar> TailBars(const std::vector<PriceBar>& bars, std::size_t count) {
    if (bars.size() <= count) {
        return bars;
    }
    return std::vector<PriceBar>(bars.end() - static_cast<std::ptrdiff_t>(count), bars.end());
}

std::vector<PriceBar> TailBars(const std::deque<PriceBar>& bars, std::size_t count) {
    if (bars.size() <= count) {
        return std::vector<PriceBar>(bars.begin(), bars.end());
    }
    return std::vector<PriceBar>(bars.end() - static_cast<std::ptrdiff_t>(count), bars.end());
}

void ReplaceLiveBarsWithRecentBars(std::deque<PriceBar>* liveBars, const std::vector<PriceBar>& bars) {
    if (liveBars == nullptr) {
        throw std::runtime_error("Live bar state is required.");
    }

    liveBars->clear();
    const auto recentBars = TailBars(bars, kMaxLiveBarsToKeep);
    liveBars->insert(liveBars->end(), recentBars.begin(), recentBars.end());
}

std::chrono::system_clock::time_point FloorUtcToMinute(std::chrono::system_clock::time_point timestamp) {
    const auto wholeMinutes = std::chrono::duration_cast<std::chrono::minutes>(timestamp.time_since_epoch());
    const auto minuteDuration = std::chrono::duration_cast<std::chrono::system_clock::duration>(wholeMinutes);
    return std::chrono::system_clock::time_point(minuteDuration);
}

std::string FormatUtcIso8601(std::chrono::system_clock::time_point timestamp) {
    const std::time_t epochSeconds = std::chrono::system_clock::to_time_t(timestamp);
    std::tm utcTime{};
#ifdef _WIN32
    if (gmtime_s(&utcTime, &epochSeconds) != 0) {
#else
    if (gmtime_r(&epochSeconds, &utcTime) == nullptr) {
#endif
        throw std::runtime_error("Unable to format UTC timestamp.");
    }

    std::ostringstream formatted;
    formatted << std::put_time(&utcTime, "%Y-%m-%dT%H:%M:%SZ");
    return formatted.str();
}

std::string MinuteBucketFromTimestamp(const std::string& timestamp) {
    if (timestamp.size() < 16 || timestamp[4] != '-' || timestamp[7] != '-' ||
        timestamp[10] != 'T' || timestamp[13] != ':') {
        throw std::runtime_error("Unexpected Alpaca timestamp format.");
    }
    return timestamp.substr(0, 16) + ":00Z";
}

void UpdateLiveBars(std::deque<PriceBar>* liveBars, const AlpacaTrade& trade) {
    if (liveBars == nullptr) {
        throw std::runtime_error("Live bar state is required.");
    }

    const std::string bucket = MinuteBucketFromTimestamp(trade.timestamp);
    const bool startedNewBar = liveBars->empty() || liveBars->back().date != bucket;
    if (startedNewBar) {
        PriceBar bar;
        bar.date = bucket;
        bar.open = trade.price;
        bar.high = trade.price;
        bar.low = trade.price;
        bar.close = trade.price;
        bar.volume = trade.size;
        liveBars->push_back(bar);
        while (liveBars->size() > kMaxLiveBarsToKeep) {
            liveBars->pop_front();
        }
        return;
    }

    PriceBar& bar = liveBars->back();
    bar.high = std::max(bar.high, trade.price);
    bar.low = std::min(bar.low, trade.price);
    bar.close = trade.price;
    bar.volume += trade.size;
}

std::size_t RequiredLiveInferenceBars(const ModelMetadata& metadata) {
    return std::max(metadata.lookbackBars * 2, metadata.lookbackBars + 10);
}

std::size_t StartupBackfillWindowMinutes(const ModelMetadata& metadata) {
    return RequiredLiveInferenceBars(metadata) + 10;
}

std::size_t ResolveEntryLiveBars(const RunOptions& options, const ModelMetadata& metadata) {
    const std::size_t defaultEntryBars = RequiredLiveInferenceBars(metadata);
    if (options.entryLiveBars == 0) {
        return defaultEntryBars;
    }
    return options.entryLiveBars;
}

std::vector<PriceBar> BuildLiveInferenceBars(const std::vector<PriceBar>& historicalBars,
                                             const std::deque<PriceBar>& liveBars,
                                             std::size_t requiredLiveBars) {
    if (liveBars.size() >= requiredLiveBars) {
        return TailBars(liveBars, requiredLiveBars);
    }

    const std::size_t requiredSeedBars = requiredLiveBars - liveBars.size();
    std::vector<PriceBar> combined = TailBars(historicalBars, requiredSeedBars);
    combined.insert(combined.end(), liveBars.begin(), liveBars.end());
    return combined;
}

std::string LiveContextLabel(std::size_t liveBarCount, std::size_t requiredLiveBars) {
    if (liveBarCount >= requiredLiveBars) {
        return "live-only";
    }
    return "seed+live (" + std::to_string(liveBarCount) + "/" +
           std::to_string(requiredLiveBars) + " live bars)";
}

SignalSnapshot ScoreLatestSignal(const TrainedModel& model, const std::vector<PriceBar>& bars) {
    const auto inferenceRows = BuildInferenceRows(bars);
    if (inferenceRows.empty()) {
        throw std::runtime_error("No inference rows were created.");
    }

    const auto latestFeatures = model.scaler.Transform(inferenceRows.back().features);
    SignalSnapshot snapshot;
    snapshot.date = inferenceRows.back().date;
    snapshot.close = inferenceRows.back().currentClose;
    snapshot.probabilities = model.classifier.PredictProbabilities(latestFeatures);
    snapshot.rawSignal = model.classifier.Predict(latestFeatures);
    snapshot.confidence = SignalConfidence(snapshot.probabilities);
    snapshot.signal = ApplyConfidenceThreshold(snapshot.probabilities,
                                               snapshot.rawSignal,
                                               model.metadata.minConfidence);
    snapshot.barCount = bars.size();
    return snapshot;
}

PortfolioAction ApplySignalToPortfolio(PaperPortfolio* portfolio,
                                       SignalClass signal,
                                       const SignalSnapshot& snapshot,
                                       double roundTripCostFraction,
                                       double stopLossFraction,
                                       double exitBuyProbability,
                                       bool allowNewEntries) {
    if (portfolio == nullptr) {
        throw std::runtime_error("Portfolio state is required.");
    }
    const double price = snapshot.close;
    if (!(price > 0.0) || !std::isfinite(price)) {
        throw std::runtime_error("Price must be positive and finite.");
    }

    const double sideCostFraction = roundTripCostFraction * 0.5;
    if (portfolio->benchmarkEntryPrice <= 0.0) {
        portfolio->benchmarkEntryPrice = price;
    }

    if (portfolio->shares > 0.0 && portfolio->positionEntryPrice > 0.0 && stopLossFraction > 0.0) {
        const double drawdownFromEntry = (portfolio->positionEntryPrice - price) / portfolio->positionEntryPrice;
        if (drawdownFromEntry >= stopLossFraction) {
            portfolio->cash = portfolio->shares * price * (1.0 - sideCostFraction);
            portfolio->shares = 0.0;
            portfolio->positionEntryPrice = 0.0;
            ++portfolio->executedTrades;
            return PortfolioAction::ExitStopLoss;
        }
    }

    const double buyProbability = snapshot.probabilities[static_cast<std::size_t>(SignalClass::Buy)];
    if (portfolio->shares > 0.0 &&
        signal != SignalClass::Buy &&
        buyProbability <= exitBuyProbability) {
        portfolio->cash = portfolio->shares * price * (1.0 - sideCostFraction);
        portfolio->shares = 0.0;
        portfolio->positionEntryPrice = 0.0;
        ++portfolio->executedTrades;
        return PortfolioAction::ExitWeakBuy;
    }

    if (signal == SignalClass::Buy && portfolio->shares <= 0.0 && portfolio->cash > 0.0 && allowNewEntries) {
        portfolio->shares = (portfolio->cash * (1.0 - sideCostFraction)) / price;
        portfolio->cash = 0.0;
        portfolio->positionEntryPrice = price;
        ++portfolio->executedTrades;
        return PortfolioAction::EnterLong;
    }
    if (signal == SignalClass::Sell && portfolio->shares > 0.0) {
        portfolio->cash = portfolio->shares * price * (1.0 - sideCostFraction);
        portfolio->shares = 0.0;
        portfolio->positionEntryPrice = 0.0;
        ++portfolio->executedTrades;
        return PortfolioAction::ExitSignal;
    }
    return (portfolio->shares > 0.0) ? PortfolioAction::HoldLong : PortfolioAction::StayInCash;
}

PortfolioAction ApplySimpleSignalToPortfolio(PaperPortfolio* portfolio,
                                             SignalClass signal,
                                             double price,
                                             double roundTripCostFraction,
                                             bool allowNewEntries) {
    if (portfolio == nullptr) {
        throw std::runtime_error("Portfolio state is required.");
    }
    if (!(price > 0.0) || !std::isfinite(price)) {
        throw std::runtime_error("Price must be positive and finite.");
    }

    const double sideCostFraction = roundTripCostFraction * 0.5;
    if (portfolio->benchmarkEntryPrice <= 0.0) {
        portfolio->benchmarkEntryPrice = price;
    }

    if (signal == SignalClass::Buy && portfolio->shares <= 0.0 && portfolio->cash > 0.0 && allowNewEntries) {
        portfolio->shares = (portfolio->cash * (1.0 - sideCostFraction)) / price;
        portfolio->cash = 0.0;
        portfolio->positionEntryPrice = price;
        ++portfolio->executedTrades;
        return PortfolioAction::EnterLong;
    }
    if (signal == SignalClass::Sell && portfolio->shares > 0.0) {
        portfolio->cash = portfolio->shares * price * (1.0 - sideCostFraction);
        portfolio->shares = 0.0;
        portfolio->positionEntryPrice = 0.0;
        ++portfolio->executedTrades;
        return PortfolioAction::ExitSignal;
    }
    return (portfolio->shares > 0.0) ? PortfolioAction::HoldLong : PortfolioAction::StayInCash;
}

PortfolioSnapshot SummarizePortfolio(PaperPortfolio* portfolio, double currentPrice) {
    if (portfolio == nullptr) {
        throw std::runtime_error("Portfolio state is required.");
    }

    PortfolioSnapshot summary;
    summary.equity = portfolio->cash + (portfolio->shares * currentPrice);
    summary.profitLoss = summary.equity - portfolio->startingCapital;
    summary.percentChange = ((summary.equity / portfolio->startingCapital) - 1.0) * 100.0;
    summary.benchmarkEquity = portfolio->startingCapital;
    if (portfolio->benchmarkEntryPrice > 0.0) {
        const double benchmarkRatio = currentPrice / portfolio->benchmarkEntryPrice;
        summary.benchmarkEquity = portfolio->startingCapital * benchmarkRatio;
        summary.benchmarkPercentChange = (benchmarkRatio - 1.0) * 100.0;
    }

    portfolio->peakEquity = std::max(portfolio->peakEquity, summary.equity);
    portfolio->maxDrawdown = std::max(portfolio->maxDrawdown,
                                      1.0 - (summary.equity / std::max(portfolio->peakEquity, 1.0)));
    summary.maxDrawdown = portfolio->maxDrawdown * 100.0;
    return summary;
}

SignalClass UpdateConfirmedSignal(SignalConfirmationState* state,
                                  const SignalSnapshot& snapshot,
                                  std::size_t requiredConfirmations) {
    if (state == nullptr) {
        throw std::runtime_error("Signal confirmation state is required.");
    }
    if (snapshot.date == state->lastEvaluatedBar) {
        return SignalClass::Hold;
    }

    state->lastEvaluatedBar = snapshot.date;
    if (snapshot.signal == SignalClass::Hold) {
        state->pendingSignal = SignalClass::Hold;
        state->confirmationCount = 0;
        state->confirmedSignal = SignalClass::Hold;
        return SignalClass::Hold;
    }

    if (snapshot.signal == state->confirmedSignal) {
        state->pendingSignal = snapshot.signal;
        state->confirmationCount = requiredConfirmations;
        return SignalClass::Hold;
    }

    if (snapshot.signal == state->pendingSignal) {
        if (state->confirmationCount < requiredConfirmations) {
            ++state->confirmationCount;
        }
    } else {
        state->pendingSignal = snapshot.signal;
        state->confirmationCount = 1;
    }

    if (state->confirmationCount >= requiredConfirmations) {
        state->confirmedSignal = snapshot.signal;
        state->confirmationCount = requiredConfirmations;
        return snapshot.signal;
    }
    return SignalClass::Hold;
}

SignalClass UpdateSignalOnNewBar(std::string* lastEvaluatedBar,
                                 const std::string& currentBar,
                                 SignalClass signal) {
    if (lastEvaluatedBar == nullptr) {
        throw std::runtime_error("Last-evaluated bar state is required.");
    }
    if (currentBar.empty()) {
        throw std::runtime_error("Current bar date is required.");
    }
    if (*lastEvaluatedBar == currentBar) {
        return SignalClass::Hold;
    }

    *lastEvaluatedBar = currentBar;
    return signal;
}

const char* PortfolioPosition(const PaperPortfolio& portfolio) {
    return (portfolio.shares > 0.0) ? "LONG" : "CASH";
}

const char* PortfolioActionLabel(PortfolioAction action) {
    switch (action) {
        case PortfolioAction::EnterLong: return "ENTER_LONG";
        case PortfolioAction::ExitSignal: return "EXIT_ON_SIGNAL";
        case PortfolioAction::ExitStopLoss: return "EXIT_STOP_LOSS";
        case PortfolioAction::ExitWeakBuy: return "EXIT_WEAK_BUY";
        case PortfolioAction::HoldLong: return "HOLD_LONG";
        case PortfolioAction::StayInCash: return "STAY_IN_CASH";
    }
    return "STAY_IN_CASH";
}

std::string ConfirmationLabel(const SignalConfirmationState& state, std::size_t requiredConfirmations) {
    if (state.pendingSignal == SignalClass::Hold || state.confirmationCount == 0) {
        return "idle";
    }
    const std::size_t cappedCount = std::min(state.confirmationCount, requiredConfirmations);
    return SignalToString(state.pendingSignal) + " " +
        std::to_string(cappedCount) + "/" + std::to_string(requiredConfirmations);
}

bool SnapshotChanged(const SignalSnapshot& previous, const SignalSnapshot& current) {
    constexpr double kTolerance = 1e-9;
    if (previous.date != current.date || previous.signal != current.signal || previous.rawSignal != current.rawSignal) {
        return true;
    }
    if (std::fabs(previous.close - current.close) > kTolerance ||
        std::fabs(previous.confidence - current.confidence) > 0.0025) {
        return true;
    }
    for (std::size_t i = 0; i < current.probabilities.size(); ++i) {
        if (std::fabs(previous.probabilities[i] - current.probabilities[i]) > 0.0025) {
            return true;
        }
    }
    return false;
}

bool MovingAverageSnapshotChanged(const MovingAverageSnapshot& previous,
                                  const MovingAverageSnapshot& current) {
    constexpr double kTolerance = 1e-9;
    return previous.date != current.date ||
           previous.signal != current.signal ||
           previous.isReady != current.isReady ||
           std::fabs(previous.close - current.close) > kTolerance ||
           std::fabs(previous.shortAverage - current.shortAverage) > kTolerance ||
           std::fabs(previous.longAverage - current.longAverage) > kTolerance;
}

bool TradeChanged(const LiveTradeState& previous, const LiveTradeState& current) {
    constexpr double kTolerance = 1e-9;
    return previous.timestamp != current.timestamp ||
           std::fabs(previous.price - current.price) > kTolerance ||
           std::fabs(previous.size - current.size) > kTolerance;
}

std::size_t ComputeBackoffMs(std::size_t baseDelayMs, std::size_t consecutiveErrors) {
    std::size_t factor = 1;
    for (std::size_t i = 1; i < consecutiveErrors && factor < (kMaxBackoffMs / std::max<std::size_t>(1, baseDelayMs)); ++i) {
        factor *= 2;
    }
    return std::min(kMaxBackoffMs, baseDelayMs * factor);
}

void PrintTitle(const std::string& title, char underline = '=') {
    std::cout << title << "\n" << std::string(title.size(), underline) << "\n";
}

void PrintSection(const std::string& title) {
    std::cout << "\n" << title << "\n" << std::string(title.size(), '-') << "\n";
}

void PrintField(const std::string& label, const std::string& value) {
    std::cout << "  " << std::left << std::setw(kFieldLabelWidth) << label << std::right << " " << value << "\n";
}

std::string FormatFixed(double value, int decimals) {
    std::ostringstream stream;
    stream << std::fixed << std::setprecision(decimals) << value;
    return stream.str();
}

std::string FormatCurrency(double value, bool forceSign = false) {
    std::ostringstream stream;
    const double magnitude = std::fabs(value);
    if (value < 0.0) {
        stream << "-";
    } else if (forceSign) {
        stream << "+";
    }
    stream << "$" << std::fixed << std::setprecision(2) << magnitude;
    return stream.str();
}

std::string FormatPercent(double value, int decimals = 1, bool forceSign = false) {
    std::ostringstream stream;
    if (forceSign && value >= 0.0) {
        stream << "+";
    }
    stream << std::fixed << std::setprecision(decimals) << value << "%";
    return stream.str();
}

std::string FormatProbabilitySummary(const std::array<double, kClassCount>& probabilities) {
    return "SELL " + FormatPercent(probabilities[0] * 100.0, 1) +
           " | HOLD " + FormatPercent(probabilities[1] * 100.0, 1) +
           " | BUY " + FormatPercent(probabilities[2] * 100.0, 1);
}

std::string FormatTradeSummary(const LiveTradeState& trade) {
    return FormatCurrency(trade.price) + " x " + FormatFixed(trade.size, 0);
}

std::string FormatQuietDuration(std::chrono::milliseconds quietFor) {
    return FormatFixed(static_cast<double>(quietFor.count()) / 1000.0, 1) + "s";
}

std::string FormatCompactTimestamp(const std::string& timestamp) {
    if (timestamp.size() >= 19 && timestamp[10] == 'T') {
        return timestamp.substr(0, 10) + " " + timestamp.substr(11, 8) + "Z";
    }
    return timestamp;
}

std::string FitTextToWidth(const std::string& text, std::size_t width) {
    if (text.size() <= width) {
        return text + std::string(width - text.size(), ' ');
    }
    if (width <= 3) {
        return text.substr(0, width);
    }
    return text.substr(0, width - 3) + "...";
}

std::string BuildComparisonTableRow(const std::string& metric,
                                    const std::string& leftValue,
                                    const std::string& rightValue) {
    return "  " + FitTextToWidth(metric, kDashboardMetricWidth) +
           " | " + FitTextToWidth(leftValue, kDashboardMethodWidth) +
           " | " + FitTextToWidth(rightValue, kDashboardMethodWidth);
}

std::string BuildComparisonTableSeparator() {
    return "  " + std::string(kDashboardMetricWidth, '-') +
           "-+-" + std::string(kDashboardMethodWidth, '-') +
           "-+-" + std::string(kDashboardMethodWidth, '-');
}

std::string FormatCompactProbabilityDetails(const SignalSnapshot& snapshot) {
    return "conf " + FormatPercent(snapshot.confidence * 100.0, 1) +
           " | B/H/S " + FormatFixed(snapshot.probabilities[2] * 100.0, 1) + "/" +
           FormatFixed(snapshot.probabilities[1] * 100.0, 1) + "/" +
           FormatFixed(snapshot.probabilities[0] * 100.0, 1);
}

std::string FormatMovingAverageDetails(const MovingAverageSnapshot& snapshot) {
    if (!snapshot.isReady) {
        return "waiting for " + std::to_string(snapshot.longWindow) + " bars";
    }
    return std::to_string(snapshot.shortWindow) + "MA " + FormatCurrency(snapshot.shortAverage) +
           " | " + std::to_string(snapshot.longWindow) + "MA " + FormatCurrency(snapshot.longAverage);
}

std::string CompareMethodSignals(const SignalSnapshot& modelSnapshot,
                                 const MovingAverageSnapshot& movingAverageSnapshot) {
    if (!movingAverageSnapshot.isReady) {
        return "SMA waiting for " + std::to_string(movingAverageSnapshot.longWindow) + " bars";
    }
    if (modelSnapshot.signal == movingAverageSnapshot.signal) {
        return "MATCH [" + SignalToString(modelSnapshot.signal) + "]";
    }
    return "DIFFERENT [ML " + SignalToString(modelSnapshot.signal) +
           " vs SMA " + SignalToString(movingAverageSnapshot.signal) + "]";
}

StrategyDashboardColumn BuildModelDashboardColumn(const SignalSnapshot& snapshot,
                                                  const PaperPortfolio& portfolio,
                                                  const PortfolioSnapshot& portfolioSummary,
                                                  PortfolioAction action,
                                                  SignalClass confirmedSignal,
                                                  const SignalConfirmationState& confirmationState,
                                                  bool entryReady,
                                                  std::size_t liveBarCount,
                                                  std::size_t entryLiveBars,
                                                  std::size_t requiredConfirmations) {
    StrategyDashboardColumn column;
    column.name = "ML Model";
    column.recommendation = SignalToString(snapshot.signal) +
                            " @ " + FormatPercent(snapshot.confidence * 100.0, 1);
    if (!entryReady) {
        column.actingSignal = "HOLD [warmup " + std::to_string(std::min(liveBarCount, entryLiveBars)) +
                              "/" + std::to_string(entryLiveBars) + "]";
    } else {
        column.actingSignal = SignalToString(confirmedSignal) +
                              " [" + ConfirmationLabel(confirmationState, requiredConfirmations) + "]";
    }
    column.action = PortfolioActionLabel(action);
    column.detail = FormatCompactProbabilityDetails(snapshot);
    column.equity = FormatCurrency(portfolioSummary.equity);
    column.profitLoss = FormatCurrency(portfolioSummary.profitLoss, true) +
                        " (" + FormatPercent(portfolioSummary.percentChange, 2, true) + ")";
    column.position = PortfolioPosition(portfolio);
    column.shares = FormatFixed(portfolio.shares, 4);
    column.trades = std::to_string(portfolio.executedTrades);
    return column;
}

StrategyDashboardColumn BuildMovingAverageDashboardColumn(const MovingAverageSnapshot& snapshot,
                                                          const PaperPortfolio& portfolio,
                                                          const PortfolioSnapshot& portfolioSummary,
                                                          PortfolioAction action,
                                                          bool entryReady,
                                                          std::size_t liveBarCount,
                                                          std::size_t entryLiveBars) {
    StrategyDashboardColumn column;
    column.name = "SMA 10/20";
    column.recommendation = snapshot.isReady ? SignalToString(snapshot.signal)
                                             : "WAITING";
    if (!entryReady) {
        column.actingSignal = "HOLD [warmup " + std::to_string(std::min(liveBarCount, entryLiveBars)) +
                              "/" + std::to_string(entryLiveBars) + "]";
    } else if (!snapshot.isReady) {
        column.actingSignal = "HOLD [need " + std::to_string(snapshot.longWindow) + " bars]";
    } else if (action == PortfolioAction::EnterLong) {
        column.actingSignal = "BUY";
    } else if (action == PortfolioAction::ExitSignal) {
        column.actingSignal = "SELL";
    } else if (snapshot.signal == SignalClass::Buy) {
        column.actingSignal = "HOLD [above " + std::to_string(snapshot.longWindow) + "MA]";
    } else if (snapshot.signal == SignalClass::Sell) {
        column.actingSignal = "HOLD [below " + std::to_string(snapshot.longWindow) + "MA]";
    } else {
        column.actingSignal = "HOLD [equal MAs]";
    }
    column.action = PortfolioActionLabel(action);
    column.detail = FormatMovingAverageDetails(snapshot);
    column.equity = FormatCurrency(portfolioSummary.equity);
    column.profitLoss = FormatCurrency(portfolioSummary.profitLoss, true) +
                        " (" + FormatPercent(portfolioSummary.percentChange, 2, true) + ")";
    column.position = PortfolioPosition(portfolio);
    column.shares = FormatFixed(portfolio.shares, 4);
    column.trades = std::to_string(portfolio.executedTrades);
    return column;
}

bool EnableVirtualTerminalOutput() {
#ifdef _WIN32
    static bool attempted = false;
    static bool enabled = false;
    if (attempted) {
        return enabled;
    }

    attempted = true;
    const HANDLE console = GetStdHandle(STD_OUTPUT_HANDLE);
    if (console == nullptr || console == INVALID_HANDLE_VALUE) {
        return false;
    }

    DWORD mode = 0;
    if (GetConsoleMode(console, &mode) == 0) {
        return false;
    }

    const DWORD desiredMode = mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING;
    enabled = (SetConsoleMode(console, desiredMode) != 0);
    return enabled;
#else
    return true;
#endif
}

void RenderInPlaceLines(const std::vector<std::string>& lines) {
    static const bool useInPlaceRendering = EnableVirtualTerminalOutput();
    static std::size_t previousLineCount = 0;

    if (!useInPlaceRendering) {
        std::cout << "\n";
        for (const auto& line : lines) {
            std::cout << line << "\n";
        }
        std::cout << std::flush;
        return;
    }

    if (previousLineCount > 0) {
        std::cout << "\x1b[" << previousLineCount << "A";
    }

    const std::size_t totalLines = std::max(previousLineCount, lines.size());
    for (std::size_t i = 0; i < totalLines; ++i) {
        std::cout << "\x1b[2K\r";
        if (i < lines.size()) {
            std::cout << lines[i];
        }
        std::cout << "\n";
    }
    std::cout << std::flush;
    previousLineCount = totalLines;
}

void RenderStrategyComparison(const std::string& status,
                              const LiveTradeState& trade,
                              const std::string& signalBar,
                              std::size_t requestLatencyMs,
                              std::chrono::milliseconds quietFor,
                              std::size_t liveBarCount,
                              std::size_t requiredLiveBars,
                              const StrategyDashboardColumn& modelColumn,
                              const StrategyDashboardColumn& movingAverageColumn,
                              const SignalSnapshot& modelSnapshot,
                              const MovingAverageSnapshot& movingAverageSnapshot) {
    const std::string comparison = CompareMethodSignals(modelSnapshot, movingAverageSnapshot);
    const std::string signalBarLabel = FormatCompactTimestamp(signalBar) +
                                       " [" + LiveContextLabel(liveBarCount, requiredLiveBars) + "]";
    std::vector<std::string> lines;
    lines.push_back("Live Strategy Comparison");
    lines.push_back("------------------------");
    lines.push_back("Status:   " + status);
    lines.push_back("Trade:    " + FormatTradeSummary(trade) + " @ " + FormatCompactTimestamp(trade.timestamp));
    lines.push_back("Signal:   " + signalBarLabel);
    lines.push_back("Summary:  " + comparison + " | poll " + std::to_string(requestLatencyMs) +
                    " ms | quiet " + FormatQuietDuration(quietFor));
    lines.push_back("");
    lines.push_back(BuildComparisonTableRow("Metric", modelColumn.name, movingAverageColumn.name));
    lines.push_back(BuildComparisonTableSeparator());
    lines.push_back(BuildComparisonTableRow("Recommendation", modelColumn.recommendation, movingAverageColumn.recommendation));
    lines.push_back(BuildComparisonTableRow("Acting", modelColumn.actingSignal, movingAverageColumn.actingSignal));
    lines.push_back(BuildComparisonTableRow("Action", modelColumn.action, movingAverageColumn.action));
    lines.push_back(BuildComparisonTableRow("Detail", modelColumn.detail, movingAverageColumn.detail));
    lines.push_back(BuildComparisonTableRow("Equity", modelColumn.equity, movingAverageColumn.equity));
    lines.push_back(BuildComparisonTableRow("PnL", modelColumn.profitLoss, movingAverageColumn.profitLoss));
    lines.push_back(BuildComparisonTableRow("Position", modelColumn.position, movingAverageColumn.position));
    lines.push_back(BuildComparisonTableRow("Shares", modelColumn.shares, movingAverageColumn.shares));
    lines.push_back(BuildComparisonTableRow("Trades", modelColumn.trades, movingAverageColumn.trades));
    RenderInPlaceLines(lines);
}

void PrintRecentSignals(const TrainedModel& model,
                        const std::vector<SignalObservation>& rows,
                        std::size_t recentCount) {
    const std::size_t start = (rows.size() > recentCount) ? (rows.size() - recentCount) : 0;
    PrintSection("Recent Signals");
    for (std::size_t i = start; i < rows.size(); ++i) {
        const auto normalized = model.scaler.Transform(rows[i].features);
        const auto probabilities = model.classifier.PredictProbabilities(normalized);
        const SignalClass rawSignal = model.classifier.Predict(normalized);
        const SignalClass signal = ApplyConfidenceThreshold(probabilities,
                                                            rawSignal,
                                                            model.metadata.minConfidence);
        const double confidence = SignalConfidence(probabilities);
        std::cout << "  " << rows[i].date
                  << " | close " << FormatCurrency(rows[i].currentClose)
                  << " | signal " << SignalToString(signal)
                  << " | conf " << FormatPercent(confidence * 100.0, 1);
        if (signal != rawSignal) {
            std::cout << " | raw " << SignalToString(rawSignal);
        }
        std::cout << "\n";
    }
}

void PrintSignalSnapshot(const RunOptions& options,
                         const TrainedModel& model,
                         const std::vector<PriceBar>& bars,
                         const SignalSnapshot& snapshot,
                         bool includeHistory) {
    const MovingAverageSnapshot movingAverageSnapshot = ScoreSimpleMovingAverageCrossover(bars);
    PrintTitle("Stock Signal Runner");

    PrintSection("Setup");
    PrintField("Model", options.modelPath);
    PrintField("Data", options.dataPath);
    PrintField("Bars Loaded", std::to_string(snapshot.barCount));
    PrintField("Model Horizon", std::to_string(model.metadata.horizon) + " bar(s)");
    PrintField("Threshold", FormatPercent(model.metadata.threshold * 100.0, 2));
    PrintField("Confidence Gate", FormatPercent(model.metadata.minConfidence * 100.0, 1));
    PrintField("Round-trip Cost", FormatPercent(model.metadata.roundTripCostFraction * 100.0, 3));

    PrintSection("Latest Signal");
    PrintField("Bar", snapshot.date);
    PrintField("Close", FormatCurrency(snapshot.close));
    PrintField("Recommendation", SignalToString(snapshot.signal));
    if (snapshot.signal != snapshot.rawSignal) {
        PrintField("Raw Signal", SignalToString(snapshot.rawSignal));
    }
    PrintField("Confidence", FormatPercent(snapshot.confidence * 100.0, 1));
    PrintField("Probabilities", FormatProbabilitySummary(snapshot.probabilities));

    PrintSection("Method Compare");
    PrintField("ML Model", SignalToString(snapshot.signal));
    PrintField("SMA 10/20", movingAverageSnapshot.isReady
                                ? SignalToString(movingAverageSnapshot.signal)
                                : "WAITING");
    PrintField("SMA Detail", FormatMovingAverageDetails(movingAverageSnapshot));
    PrintField("Comparison", CompareMethodSignals(snapshot, movingAverageSnapshot));

    if (includeHistory) {
        const auto historicalRows = BuildTrainingRows(bars, model.metadata.horizon, model.metadata.threshold);
        std::vector<std::vector<double>> historicalFeatures;
        historicalFeatures.reserve(historicalRows.size());
        for (const auto& row : historicalRows) {
            historicalFeatures.push_back(model.scaler.Transform(row.features));
        }
        const auto historicalFit = EvaluateModel(model.classifier, historicalFeatures, historicalRows, model.metadata);

        PrintSection("Historical Replay");
        PrintField("Agreement", FormatPercent(historicalFit.accuracy * 100.0, 1) +
                                " (" + std::to_string(historicalFit.correct) + "/" +
                                std::to_string(historicalFit.total) + ")");
        PrintField("Strategy Return", FormatPercent(historicalFit.strategyReturn * 100.0, 2));
        PrintField("Benchmark Return", FormatPercent(historicalFit.benchmarkReturn * 100.0, 2));
        PrintField("Max Drawdown", FormatPercent(historicalFit.maxDrawdown * 100.0, 2));
        PrintField("Trades Taken", std::to_string(historicalFit.trades));

        const auto inferenceRows = BuildInferenceRows(bars);
        PrintRecentSignals(model, inferenceRows, options.recentSignals);
        std::cout << "\nThis is an educational model, not financial advice.\n";
    }
}

void PrintLiveBrokerageSignal(const SignalSnapshot& modelSnapshot,
                              const PaperPortfolio& modelPortfolio,
                              const PortfolioSnapshot& modelPortfolioSummary,
                              PortfolioAction modelAction,
                              SignalClass confirmedSignal,
                              const SignalConfirmationState& confirmationState,
                              const MovingAverageSnapshot& movingAverageSnapshot,
                              const PaperPortfolio& movingAveragePortfolio,
                              const PortfolioSnapshot& movingAveragePortfolioSummary,
                              PortfolioAction movingAverageAction,
                              const LiveTradeState& trade,
                              std::size_t requestLatencyMs,
                              std::size_t liveBarCount,
                              std::size_t entryLiveBars,
                              std::size_t requiredLiveBars,
                              std::size_t requiredConfirmations,
                              bool entryReady) {
    const StrategyDashboardColumn modelColumn = BuildModelDashboardColumn(modelSnapshot,
                                                                          modelPortfolio,
                                                                          modelPortfolioSummary,
                                                                          modelAction,
                                                                          confirmedSignal,
                                                                          confirmationState,
                                                                          entryReady,
                                                                          liveBarCount,
                                                                          entryLiveBars,
                                                                          requiredConfirmations);
    const StrategyDashboardColumn movingAverageColumn = BuildMovingAverageDashboardColumn(movingAverageSnapshot,
                                                                                          movingAveragePortfolio,
                                                                                          movingAveragePortfolioSummary,
                                                                                          movingAverageAction,
                                                                                          entryReady,
                                                                                          liveBarCount,
                                                                                          entryLiveBars);
    RenderStrategyComparison("LIVE UPDATE",
                             trade,
                             modelSnapshot.date,
                             requestLatencyMs,
                             std::chrono::milliseconds(0),
                             liveBarCount,
                             requiredLiveBars,
                             modelColumn,
                             movingAverageColumn,
                             modelSnapshot,
                             movingAverageSnapshot);
}

void PrintLiveHeartbeat(const SignalSnapshot& modelSnapshot,
                        const PaperPortfolio& modelPortfolio,
                        const PortfolioSnapshot& modelPortfolioSummary,
                        PortfolioAction modelAction,
                        SignalClass confirmedSignal,
                        const SignalConfirmationState& confirmationState,
                        const MovingAverageSnapshot& movingAverageSnapshot,
                        const PaperPortfolio& movingAveragePortfolio,
                        const PortfolioSnapshot& movingAveragePortfolioSummary,
                        PortfolioAction movingAverageAction,
                        const LiveTradeState& trade,
                        std::size_t requestLatencyMs,
                        std::chrono::milliseconds quietFor,
                        bool waitingForFreshTrade,
                        std::size_t liveBarCount,
                        std::size_t entryLiveBars,
                        std::size_t requiredLiveBars,
                        std::size_t requiredConfirmations,
                        bool entryReady) {
    const StrategyDashboardColumn modelColumn = BuildModelDashboardColumn(modelSnapshot,
                                                                          modelPortfolio,
                                                                          modelPortfolioSummary,
                                                                          modelAction,
                                                                          confirmedSignal,
                                                                          confirmationState,
                                                                          entryReady,
                                                                          liveBarCount,
                                                                          entryLiveBars,
                                                                          requiredConfirmations);
    const StrategyDashboardColumn movingAverageColumn = BuildMovingAverageDashboardColumn(movingAverageSnapshot,
                                                                                          movingAveragePortfolio,
                                                                                          movingAveragePortfolioSummary,
                                                                                          movingAverageAction,
                                                                                          entryReady,
                                                                                          liveBarCount,
                                                                                          entryLiveBars);
    RenderStrategyComparison(waitingForFreshTrade
                                 ? "HEARTBEAT - waiting for first post-backfill trade"
                                 : "HEARTBEAT - waiting for new trade",
                             trade,
                             modelSnapshot.date,
                             requestLatencyMs,
                             quietFor,
                             liveBarCount,
                             requiredLiveBars,
                             modelColumn,
                             movingAverageColumn,
                             modelSnapshot,
                             movingAverageSnapshot);
}

void SleepForDuration(std::chrono::milliseconds delay) {
    if (delay.count() <= 0) {
        return;
    }
#ifdef _WIN32
    const auto clampedDelay = std::min<long long>(delay.count(),
                                                  static_cast<long long>(std::numeric_limits<DWORD>::max()));
    Sleep(static_cast<DWORD>(clampedDelay));
#else
    std::this_thread::sleep_for(delay);
#endif
}

void SleepUntil(std::chrono::steady_clock::time_point deadline) {
    const auto now = std::chrono::steady_clock::now();
    if (deadline > now) {
        SleepForDuration(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now));
    }
}

void SleepForPollInterval(std::size_t pollIntervalMs) {
    SleepForDuration(std::chrono::milliseconds(pollIntervalMs));
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const RunOptions options = ParseArguments(argc, argv);
        const TrainedModel model = LoadModel(options.modelPath);

        if (!options.alpacaSymbol.empty()) {
            std::vector<PriceBar> historicalBars = LoadPriceBars(options.dataPath);
            const std::string clientId = ReadRequiredEnvironmentVariable("ALPACA_CLIENT_ID");
            const std::string clientSecret = ReadRequiredEnvironmentVariable("ALPACA_CLIENT_SECRET");
            const AlpacaCredentials credentials{clientId, clientSecret};
            const std::size_t requiredLiveBars = RequiredLiveInferenceBars(model.metadata);
            const std::size_t entryLiveBars = ResolveEntryLiveBars(options, model.metadata);

            PrintTitle("Stock Signal Runner");
            PrintSection("Live Session");
            PrintField("Model", options.modelPath);
            PrintField("Seed Data", options.dataPath);
            PrintField("Live Source", "Alpaca latest trades for " + options.alpacaSymbol);
            PrintField("Feed", options.alpacaFeed);
            PrintField("Seed Bars", std::to_string(historicalBars.size()));
            PrintField("Lookback Bars", std::to_string(model.metadata.lookbackBars));
            PrintField("Live-only Window", std::to_string(requiredLiveBars) + " bars");
            PrintField("Confidence Gate", FormatPercent(model.metadata.minConfidence * 100.0, 1));
            PrintField("Confirmations", std::to_string(model.metadata.signalConfirmations));
            PrintField("Starting Capital", FormatCurrency(options.startingCapital));
            PrintField("Round-trip Cost", FormatPercent(model.metadata.roundTripCostFraction * 100.0, 3));
            PrintField("Entry Gate", std::to_string(entryLiveBars) + "/" + std::to_string(requiredLiveBars) + " live bars");
            PrintField("Stop-loss", FormatPercent(options.stopLossFraction * 100.0, 2));
            PrintField("Weak-buy Exit", FormatPercent(options.exitBuyProbability * 100.0, 1));
            PrintField("Comparison", "ML model vs SMA 10/20");
            PrintField("Idle Heartbeat", (options.statusIntervalMs == 0)
                                             ? std::string("disabled")
                                             : ("every " + std::to_string(options.statusIntervalMs) + " ms"));
            PrintField("Polling", "every " + std::to_string(options.pollIntervalMs) + " ms");
            std::cout << "\nPress Ctrl+C to stop.\n";

            std::deque<PriceBar> liveBars;
            LiveTradeState previousTrade;
            PaperPortfolio portfolio;
            portfolio.startingCapital = options.startingCapital;
            portfolio.cash = options.startingCapital;
            portfolio.peakEquity = options.startingCapital;
            PaperPortfolio movingAveragePortfolio;
            movingAveragePortfolio.startingCapital = options.startingCapital;
            movingAveragePortfolio.cash = options.startingCapital;
            movingAveragePortfolio.peakEquity = options.startingCapital;
            SignalConfirmationState confirmationState;
            std::string movingAverageLastEvaluatedBar;
            std::string startupBackfillCutoffBar;
            std::size_t consecutiveErrors = 0;
            const auto pollInterval = std::chrono::milliseconds(options.pollIntervalMs);
            const auto statusInterval = std::chrono::milliseconds(options.statusIntervalMs);
            auto nextPollStart = std::chrono::steady_clock::now();
            auto lastAcceptedTradeAt = nextPollStart;
            auto lastHeartbeatPrintAt = std::chrono::steady_clock::time_point{};
            SignalSnapshot latestModelSnapshot;
            MovingAverageSnapshot latestMovingAverageSnapshot;
            PortfolioSnapshot latestModelPortfolioSummary;
            PortfolioSnapshot latestMovingAveragePortfolioSummary;
            PortfolioAction latestModelAction = PortfolioAction::StayInCash;
            PortfolioAction latestMovingAverageAction = PortfolioAction::StayInCash;
            SignalClass latestConfirmedSignal = SignalClass::Hold;
            bool latestEntryReady = false;

            auto maybePrintHeartbeat = [&](const LiveTradeState& trade,
                                           std::size_t requestLatencyMs,
                                           bool waitingForFreshTrade,
                                           std::chrono::steady_clock::time_point observedAt) {
                if (options.statusIntervalMs == 0) {
                    return;
                }
                if (lastHeartbeatPrintAt != std::chrono::steady_clock::time_point{} &&
                    observedAt - lastHeartbeatPrintAt < statusInterval) {
                    return;
                }
                const auto quietFor = std::chrono::duration_cast<std::chrono::milliseconds>(observedAt - lastAcceptedTradeAt);
                latestModelPortfolioSummary = SummarizePortfolio(&portfolio, trade.price);
                latestMovingAveragePortfolioSummary = SummarizePortfolio(&movingAveragePortfolio, trade.price);
                PrintLiveHeartbeat(latestModelSnapshot,
                                   portfolio,
                                   latestModelPortfolioSummary,
                                   latestModelAction,
                                   latestConfirmedSignal,
                                   confirmationState,
                                   latestMovingAverageSnapshot,
                                   movingAveragePortfolio,
                                   latestMovingAveragePortfolioSummary,
                                   latestMovingAverageAction,
                                   trade,
                                   requestLatencyMs,
                                   quietFor,
                                   waitingForFreshTrade,
                                   liveBars.size(),
                                   entryLiveBars,
                                   requiredLiveBars,
                                   model.metadata.signalConfirmations,
                                   latestEntryReady);
                lastHeartbeatPrintAt = observedAt;
            };

            try {
                const std::size_t startupBackfillMinutes = StartupBackfillWindowMinutes(model.metadata);
                const auto currentMinuteStart = FloorUtcToMinute(std::chrono::system_clock::now());
                const auto lastCompletedMinuteStart = currentMinuteStart - std::chrono::minutes(1);
                const auto lastCompletedMinuteEnd = currentMinuteStart - std::chrono::seconds(1);
                const auto backfillStart = lastCompletedMinuteStart -
                    std::chrono::minutes(static_cast<long long>(startupBackfillMinutes - 1));

                AlpacaBarsRequest backfillRequest;
                backfillRequest.symbol = options.alpacaSymbol;
                backfillRequest.timeframe = "1Min";
                backfillRequest.startIso8601 = FormatUtcIso8601(backfillStart);
                backfillRequest.endIso8601 = FormatUtcIso8601(lastCompletedMinuteEnd);
                backfillRequest.feed = options.alpacaFeed;
                backfillRequest.pageLimit = std::min<std::size_t>(10000, startupBackfillMinutes);

                const auto startupBars = FetchAlpacaBars(backfillRequest, credentials);
                ReplaceLiveBarsWithRecentBars(&liveBars, startupBars);
                if (!liveBars.empty()) {
                    startupBackfillCutoffBar = liveBars.back().date;
                }

                PrintSection("Startup Backfill");
                PrintField("Loaded Bars", std::to_string(liveBars.size()));
                PrintField("Window", std::to_string(startupBackfillMinutes) + " minutes");
                PrintField("Status", (liveBars.size() >= requiredLiveBars)
                                         ? std::string("live-only scoring ready")
                                         : (std::to_string(liveBars.size()) + "/" +
                                            std::to_string(requiredLiveBars) +
                                            " bars ready for live-only scoring"));
            } catch (const std::exception& ex) {
                std::cerr << "Startup backfill unavailable: " << ex.what()
                          << " (falling back to live warmup)\n";
            }

            const auto initialBarsForScoring = BuildLiveInferenceBars(historicalBars,
                                                                      liveBars,
                                                                      requiredLiveBars);
            latestModelSnapshot = ScoreLatestSignal(model, initialBarsForScoring);
            latestMovingAverageSnapshot = ScoreSimpleMovingAverageCrossover(initialBarsForScoring);
            latestEntryReady = liveBars.size() >= entryLiveBars;
            latestModelPortfolioSummary = SummarizePortfolio(&portfolio, latestModelSnapshot.close);
            latestMovingAveragePortfolioSummary = SummarizePortfolio(&movingAveragePortfolio,
                                                                     latestMovingAverageSnapshot.close);

            for (;;) {
                try {
                    SleepUntil(nextPollStart);
                    const auto requestStartedAt = std::chrono::steady_clock::now();
                    nextPollStart = requestStartedAt + pollInterval;
                    const AlpacaTrade trade = FetchLatestAlpacaTrade(options.alpacaSymbol,
                                                                     credentials,
                                                                     options.alpacaFeed);
                    const auto requestFinishedAt = std::chrono::steady_clock::now();
                    const std::size_t requestLatencyMs = static_cast<std::size_t>(
                        std::chrono::duration_cast<std::chrono::milliseconds>(requestFinishedAt - requestStartedAt).count());
                    const LiveTradeState currentTrade{trade.timestamp, trade.price, trade.size};
                    if (!TradeChanged(previousTrade, currentTrade)) {
                        maybePrintHeartbeat(currentTrade,
                                            requestLatencyMs,
                                            !startupBackfillCutoffBar.empty(),
                                            requestFinishedAt);
                        consecutiveErrors = 0;
                        continue;
                    }

                    const std::string tradeBucket = MinuteBucketFromTimestamp(trade.timestamp);
                    if (!startupBackfillCutoffBar.empty() && tradeBucket <= startupBackfillCutoffBar) {
                        previousTrade = currentTrade;
                        maybePrintHeartbeat(currentTrade,
                                            requestLatencyMs,
                                            true,
                                            requestFinishedAt);
                        consecutiveErrors = 0;
                        continue;
                    }
                    startupBackfillCutoffBar.clear();

                    UpdateLiveBars(&liveBars, trade);
                    const auto barsForScoring = BuildLiveInferenceBars(historicalBars,
                                                                       liveBars,
                                                                       requiredLiveBars);
                    const SignalSnapshot snapshot = ScoreLatestSignal(model, barsForScoring);
                    const MovingAverageSnapshot movingAverageSnapshot = ScoreSimpleMovingAverageCrossover(barsForScoring);
                    const bool entryReady = liveBars.size() >= entryLiveBars;
                    SignalClass confirmedSignal = SignalClass::Hold;
                    SignalClass movingAverageActingSignal = SignalClass::Hold;
                    if (entryReady) {
                        confirmedSignal = UpdateConfirmedSignal(&confirmationState,
                                                                snapshot,
                                                                model.metadata.signalConfirmations);
                        if (movingAverageSnapshot.isReady) {
                            movingAverageActingSignal = UpdateSignalOnNewBar(&movingAverageLastEvaluatedBar,
                                                                             movingAverageSnapshot.date,
                                                                             movingAverageSnapshot.signal);
                        } else {
                            movingAverageLastEvaluatedBar.clear();
                        }
                    } else {
                        confirmationState = SignalConfirmationState{};
                        movingAverageLastEvaluatedBar.clear();
                    }
                    const PortfolioAction action = ApplySignalToPortfolio(&portfolio,
                                                                          confirmedSignal,
                                                                          snapshot,
                                                                          model.metadata.roundTripCostFraction,
                                                                          options.stopLossFraction,
                                                                          options.exitBuyProbability,
                                                                          entryReady);
                    const PortfolioAction movingAverageAction = ApplySimpleSignalToPortfolio(&movingAveragePortfolio,
                                                                                             movingAverageActingSignal,
                                                                                             trade.price,
                                                                                             model.metadata.roundTripCostFraction,
                                                                                             entryReady);
                    const PortfolioSnapshot portfolioSummary = SummarizePortfolio(&portfolio, trade.price);
                    const PortfolioSnapshot movingAveragePortfolioSummary = SummarizePortfolio(&movingAveragePortfolio,
                                                                                                trade.price);
                    latestModelSnapshot = snapshot;
                    latestMovingAverageSnapshot = movingAverageSnapshot;
                    latestModelPortfolioSummary = portfolioSummary;
                    latestMovingAveragePortfolioSummary = movingAveragePortfolioSummary;
                    latestModelAction = action;
                    latestMovingAverageAction = movingAverageAction;
                    latestConfirmedSignal = confirmedSignal;
                    latestEntryReady = entryReady;
                    PrintLiveBrokerageSignal(latestModelSnapshot,
                                             portfolio,
                                             latestModelPortfolioSummary,
                                             latestModelAction,
                                             latestConfirmedSignal,
                                             confirmationState,
                                             latestMovingAverageSnapshot,
                                             movingAveragePortfolio,
                                             latestMovingAveragePortfolioSummary,
                                             latestMovingAverageAction,
                                             currentTrade,
                                             requestLatencyMs,
                                             liveBars.size(),
                                             entryLiveBars,
                                             requiredLiveBars,
                                             model.metadata.signalConfirmations,
                                             latestEntryReady);

                    previousTrade = currentTrade;
                    lastAcceptedTradeAt = requestFinishedAt;
                    lastHeartbeatPrintAt = requestFinishedAt;
                    consecutiveErrors = 0;
                } catch (const std::exception& ex) {
                    ++consecutiveErrors;
                    const std::size_t backoffMs = ComputeBackoffMs(options.pollIntervalMs, consecutiveErrors);
                    std::cerr << "Live update error: " << ex.what()
                              << " (backoff " << backoffMs << " ms)\n";
                    nextPollStart = std::chrono::steady_clock::now() + std::chrono::milliseconds(backoffMs);
                }
            }
        }

        const auto bars = LoadPriceBars(options.dataPath);
        const auto initialSnapshot = ScoreLatestSignal(model, bars);

        if (!options.watch) {
            PrintSignalSnapshot(options, model, bars, initialSnapshot, true);
            return 0;
        }

        PrintSignalSnapshot(options, model, bars, initialSnapshot, false);
        std::cout << "\nWatching for updates every " << options.pollIntervalMs << " ms. Press Ctrl+C to stop.\n";

        SignalSnapshot previousSnapshot = initialSnapshot;
        MovingAverageSnapshot previousMovingAverageSnapshot = ScoreSimpleMovingAverageCrossover(bars);
        for (;;) {
            SleepForPollInterval(options.pollIntervalMs);
            try {
                const auto latestBars = LoadPriceBars(options.dataPath);
                const auto latestSnapshot = ScoreLatestSignal(model, latestBars);
                const auto latestMovingAverageSnapshot = ScoreSimpleMovingAverageCrossover(latestBars);
                if (!SnapshotChanged(previousSnapshot, latestSnapshot) &&
                    !MovingAverageSnapshotChanged(previousMovingAverageSnapshot, latestMovingAverageSnapshot)) {
                    continue;
                }

                PrintSection("Update Detected");
                PrintField("Bar", latestSnapshot.date);
                PrintField("Close", FormatCurrency(latestSnapshot.close));
                PrintField("Recommendation", SignalToString(latestSnapshot.signal));
                if (latestSnapshot.signal != latestSnapshot.rawSignal) {
                    PrintField("Raw Signal", SignalToString(latestSnapshot.rawSignal));
                }
                PrintField("Confidence", FormatPercent(latestSnapshot.confidence * 100.0, 1));
                PrintField("Probabilities", FormatProbabilitySummary(latestSnapshot.probabilities));
                PrintField("SMA 10/20", latestMovingAverageSnapshot.isReady
                                            ? SignalToString(latestMovingAverageSnapshot.signal)
                                            : "WAITING");
                PrintField("SMA Detail", FormatMovingAverageDetails(latestMovingAverageSnapshot));
                PrintField("Comparison", CompareMethodSignals(latestSnapshot, latestMovingAverageSnapshot));
                previousSnapshot = latestSnapshot;
                previousMovingAverageSnapshot = latestMovingAverageSnapshot;
            } catch (const std::exception& ex) {
                std::cerr << "Live update error: " << ex.what() << "\n";
            }
        }

        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
