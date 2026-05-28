#include "moving_average_strategy.hpp"

#include <cmath>
#include <stdexcept>

namespace buy_sell {
namespace {

double AverageClose(const std::vector<PriceBar>& bars, std::size_t window) {
    if (window == 0 || bars.size() < window) {
        throw std::runtime_error("Not enough bars to compute moving average.");
    }

    double total = 0.0;
    const std::size_t start = bars.size() - window;
    for (std::size_t i = start; i < bars.size(); ++i) {
        total += bars[i].close;
    }
    return total / static_cast<double>(window);
}

}  // namespace

MovingAverageSnapshot ScoreSimpleMovingAverageCrossover(const std::vector<PriceBar>& bars,
                                                       std::size_t shortWindow,
                                                       std::size_t longWindow) {
    if (shortWindow == 0 || longWindow == 0) {
        throw std::runtime_error("Moving-average windows must be greater than zero.");
    }
    if (shortWindow >= longWindow) {
        throw std::runtime_error("Short moving-average window must be smaller than the long window.");
    }
    if (bars.empty()) {
        throw std::runtime_error("At least one price bar is required.");
    }

    MovingAverageSnapshot snapshot;
    snapshot.date = bars.back().date;
    snapshot.close = bars.back().close;
    snapshot.shortWindow = shortWindow;
    snapshot.longWindow = longWindow;
    snapshot.barCount = bars.size();
    if (bars.size() < longWindow) {
        snapshot.signal = SignalClass::Hold;
        snapshot.isReady = false;
        return snapshot;
    }

    snapshot.shortAverage = AverageClose(bars, shortWindow);
    snapshot.longAverage = AverageClose(bars, longWindow);
    snapshot.isReady = std::isfinite(snapshot.shortAverage) && std::isfinite(snapshot.longAverage);
    if (!snapshot.isReady) {
        throw std::runtime_error("Moving-average calculation produced invalid values.");
    }

    if (snapshot.shortAverage > snapshot.longAverage) {
        snapshot.signal = SignalClass::Buy;
    } else if (snapshot.shortAverage < snapshot.longAverage) {
        snapshot.signal = SignalClass::Sell;
    } else {
        snapshot.signal = SignalClass::Hold;
    }
    return snapshot;
}

}  // namespace buy_sell
