#pragma once

#include "ml_core.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace buy_sell {

struct MovingAverageSnapshot {
    std::string date;
    double close = 0.0;
    double shortAverage = 0.0;
    double longAverage = 0.0;
    SignalClass signal = SignalClass::Hold;
    std::size_t shortWindow = 10;
    std::size_t longWindow = 20;
    std::size_t barCount = 0;
    bool isReady = false;
};

MovingAverageSnapshot ScoreSimpleMovingAverageCrossover(const std::vector<PriceBar>& bars,
                                                       std::size_t shortWindow = 10,
                                                       std::size_t longWindow = 20);

}  // namespace buy_sell
