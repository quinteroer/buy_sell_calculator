#pragma once

#include "ml_core.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace buy_sell {

struct AlpacaCredentials {
    std::string keyId;
    std::string secretKey;
};

struct AlpacaTrade {
    std::string timestamp;
    double price = 0.0;
    double size = 0.0;
};

struct AlpacaBarsRequest {
    std::string symbol;
    std::string timeframe = "1Min";
    std::string startIso8601;
    std::string endIso8601;
    std::string feed = "iex";
    std::size_t pageLimit = 10000;
    std::string downloadDirectory = "data/intraday";
};

std::string DownloadDailyHistoryCsvStooq(const std::string& symbol, const std::string& downloadDirectory);
AlpacaTrade FetchLatestAlpacaTrade(const std::string& symbol,
                                   const AlpacaCredentials& credentials,
                                   const std::string& feed);
std::vector<PriceBar> FetchAlpacaBars(const AlpacaBarsRequest& request,
                                      const AlpacaCredentials& credentials);
std::string DownloadAlpacaBarsCsv(const AlpacaBarsRequest& request,
                                  const AlpacaCredentials& credentials);

}  // namespace buy_sell
