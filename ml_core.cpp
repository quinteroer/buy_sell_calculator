#include "filesystem_compat.hpp"
#include "ml_core.hpp"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace buy_sell {
namespace {

constexpr double kEpsilon = 1e-12;
constexpr std::size_t kLookback = 20;
constexpr double kValidationFraction = 0.15;
constexpr std::size_t kMinimumValidationRows = 32;
constexpr double kImprovementTolerance = 1e-6;

std::string ToLower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

std::string Trim(const std::string& value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return "";
    }
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

std::vector<std::string> ParseCsvLine(const std::string& line) {
    std::vector<std::string> fields;
    std::string current;
    bool inQuotes = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const char ch = line[i];
        if (ch == '"') {
            if (inQuotes && i + 1 < line.size() && line[i + 1] == '"') {
                current.push_back('"');
                ++i;
            } else {
                inQuotes = !inQuotes;
            }
        } else if (ch == ',' && !inQuotes) {
            fields.push_back(Trim(current));
            current.clear();
        } else {
            current.push_back(ch);
        }
    }
    fields.push_back(Trim(current));
    return fields;
}

double ParsePositiveDouble(const std::string& value, const std::string& fieldName, const std::string& date) {
    try {
        std::size_t consumed = 0;
        const double parsed = std::stod(value, &consumed);
        if (consumed != value.size() || !std::isfinite(parsed)) {
            throw std::invalid_argument("not numeric");
        }
        if (parsed < 0.0) {
            throw std::invalid_argument("negative value");
        }
        return parsed;
    } catch (const std::exception&) {
        throw std::runtime_error("Invalid " + fieldName + " value on " + date + ".");
    }
}

std::size_t RequireHeader(const std::unordered_map<std::string, std::size_t>& headerMap, const std::string& key) {
    const auto it = headerMap.find(key);
    if (it == headerMap.end()) {
        throw std::runtime_error("CSV is missing required header: " + key);
    }
    return it->second;
}

std::size_t LabelIndex(SignalClass label) {
    return static_cast<std::size_t>(label);
}

SignalClass SignalFromIndex(std::size_t index) {
    return static_cast<SignalClass>(index);
}

double AverageClose(const std::vector<PriceBar>& bars, std::size_t start, std::size_t endExclusive) {
    double total = 0.0;
    for (std::size_t i = start; i < endExclusive; ++i) {
        total += bars[i].close;
    }
    return total / static_cast<double>(endExclusive - start);
}

double AverageVolume(const std::vector<PriceBar>& bars, std::size_t start, std::size_t endExclusive) {
    double total = 0.0;
    for (std::size_t i = start; i < endExclusive; ++i) {
        total += bars[i].volume;
    }
    return total / static_cast<double>(endExclusive - start);
}

double StandardDeviationOfReturns(const std::vector<PriceBar>& bars, std::size_t start, std::size_t endExclusive) {
    std::vector<double> returns;
    returns.reserve(endExclusive - start - 1);
    for (std::size_t i = start + 1; i < endExclusive; ++i) {
        returns.push_back((bars[i].close / bars[i - 1].close) - 1.0);
    }
    const double mean = std::accumulate(returns.begin(), returns.end(), 0.0) /
        static_cast<double>(returns.size());
    double variance = 0.0;
    for (double value : returns) {
        const double diff = value - mean;
        variance += diff * diff;
    }
    return std::sqrt(variance / static_cast<double>(returns.size()));
}

std::string SessionKey(const std::string& timestamp) {
    if (timestamp.size() >= 10 && timestamp[4] == '-' && timestamp[7] == '-') {
        return timestamp.substr(0, 10);
    }
    return timestamp;
}

std::size_t SessionStartIndex(const std::vector<PriceBar>& bars, std::size_t index) {
    const std::string session = SessionKey(bars[index].date);
    std::size_t start = index;
    while (start > 0 && SessionKey(bars[start - 1].date) == session) {
        --start;
    }
    return start;
}

double TypicalPrice(const PriceBar& bar) {
    return (bar.high + bar.low + bar.close) / 3.0;
}

double ComputeSessionVwap(const std::vector<PriceBar>& bars, std::size_t index) {
    const std::size_t start = SessionStartIndex(bars, index);
    double weightedValue = 0.0;
    double totalVolume = 0.0;
    for (std::size_t i = start; i <= index; ++i) {
        weightedValue += TypicalPrice(bars[i]) * bars[i].volume;
        totalVolume += bars[i].volume;
    }
    if (totalVolume < kEpsilon) {
        return bars[index].close;
    }
    return weightedValue / totalVolume;
}

double ComputeWilderRsi(const std::vector<PriceBar>& bars, std::size_t index, std::size_t period) {
    if (period == 0 || index <= period) {
        throw std::runtime_error("Not enough rows to compute RSI.");
    }

    double avgGain = 0.0;
    double avgLoss = 0.0;
    for (std::size_t i = 1; i <= period; ++i) {
        const double change = bars[i].close - bars[i - 1].close;
        if (change > 0.0) {
            avgGain += change;
        } else {
            avgLoss -= change;
        }
    }
    avgGain /= static_cast<double>(period);
    avgLoss /= static_cast<double>(period);

    for (std::size_t i = period + 1; i <= index; ++i) {
        const double change = bars[i].close - bars[i - 1].close;
        const double gain = (change > 0.0) ? change : 0.0;
        const double loss = (change < 0.0) ? -change : 0.0;
        avgGain = ((avgGain * static_cast<double>(period - 1)) + gain) / static_cast<double>(period);
        avgLoss = ((avgLoss * static_cast<double>(period - 1)) + loss) / static_cast<double>(period);
    }

    if (avgLoss < kEpsilon) {
        return 100.0;
    }
    const double rs = avgGain / avgLoss;
    return 100.0 - (100.0 / (1.0 + rs));
}

double ComputeVolumeWeightedMomentum(const std::vector<PriceBar>& bars, std::size_t index, std::size_t period) {
    double weightedReturn = 0.0;
    double totalVolume = 0.0;
    for (std::size_t i = index - period + 1; i <= index; ++i) {
        const double barReturn = (bars[i].close / bars[i - 1].close) - 1.0;
        weightedReturn += barReturn * bars[i].volume;
        totalVolume += bars[i].volume;
    }
    if (totalVolume < kEpsilon) {
        return 0.0;
    }
    return weightedReturn / totalVolume;
}

double ComputeAtr(const std::vector<PriceBar>& bars, std::size_t index, std::size_t period) {
    double totalTrueRange = 0.0;
    for (std::size_t i = index - period + 1; i <= index; ++i) {
        const double previousClose = bars[i - 1].close;
        const double trueRange = std::max({
            bars[i].high - bars[i].low,
            std::fabs(bars[i].high - previousClose),
            std::fabs(bars[i].low - previousClose)
        });
        totalTrueRange += trueRange;
    }
    return totalTrueRange / static_cast<double>(period);
}

double ComputeOvernightGap(const std::vector<PriceBar>& bars, std::size_t index) {
    const std::size_t sessionStart = SessionStartIndex(bars, index);
    if (sessionStart == 0) {
        return 0.0;
    }
    return (bars[sessionStart].open / bars[sessionStart - 1].close) - 1.0;
}

SignalClass LabelFromExcursions(double maxFavorableExcursion, double maxAdverseExcursion, double threshold) {
    if (maxFavorableExcursion >= threshold && maxFavorableExcursion > (maxAdverseExcursion * 1.5)) {
        return SignalClass::Buy;
    }
    if (maxAdverseExcursion >= threshold && maxAdverseExcursion > (maxFavorableExcursion * 1.5)) {
        return SignalClass::Sell;
    }
    return SignalClass::Hold;
}

SignalObservation BuildObservationAt(const std::vector<PriceBar>& bars, std::size_t index) {
    const double close = bars[index].close;
    const double sma5 = AverageClose(bars, index - 4, index + 1);
    const double sma10 = AverageClose(bars, index - 9, index + 1);
    const double avgVolume5 = AverageVolume(bars, index - 4, index + 1);
    const double avgVolume20 = AverageVolume(bars, index - 19, index + 1);
    const double momentum3 = (close / bars[index - 3].close) - 1.0;
    const double momentum10 = (close / bars[index - 10].close) - 1.0;
    const double barReturn = (close / bars[index - 1].close) - 1.0;
    const double volatility5 = StandardDeviationOfReturns(bars, index - 4, index + 1);
    const double rsi14 = ComputeWilderRsi(bars, index, 14);
    const double rsi3 = ComputeWilderRsi(bars, index, 3);
    const double rsiDivergence = (rsi3 - rsi14) / 100.0;
    const double atr14 = ComputeAtr(bars, index, 14);
    const double vwap = ComputeSessionVwap(bars, index);
    const double vwapDeviation = (close / std::max(vwap, kEpsilon)) - 1.0;
    const double rangeWidth = std::max(bars[index].high - bars[index].low, kEpsilon);
    const double rangeFraction = (bars[index].high - bars[index].low) / close;
    const double closeLocation = ((close - bars[index].low) / rangeWidth) - 0.5;
    const double efficiency = std::fabs(close - bars[index].open) / rangeWidth;
    const double volumeWeightedMomentum3 = ComputeVolumeWeightedMomentum(bars, index, 3);
    const double atrNormalizedRange = (bars[index].high - bars[index].low) / std::max(atr14, kEpsilon);
    const double overnightGap = ComputeOvernightGap(bars, index);
    const double bodyDirection = (close - bars[index].open) / rangeWidth;
    const double volumeSurge = (bars[index].volume / std::max(avgVolume20, kEpsilon)) - 1.0;
    const double volumeRatio5 = (bars[index].volume / std::max(avgVolume5, kEpsilon)) - 1.0;

    SignalObservation row;
    row.date = bars[index].date;
    row.currentClose = close;
    row.features = {
        (close / sma5) - 1.0,
        (close / sma10) - 1.0,
        momentum3,
        momentum10,
        barReturn,
        volatility5,
        (rsi14 - 50.0) / 50.0,
        vwapDeviation,
        efficiency,
        volumeWeightedMomentum3,
        atrNormalizedRange,
        overnightGap,
        bodyDirection,
        rsiDivergence,
        volumeSurge,
        closeLocation,
        rangeFraction,
        volumeRatio5
    };
    return row;
}

void EnsureSameSize(const std::vector<double>& left, const std::vector<double>& right, const std::string& label) {
    if (left.size() != right.size()) {
        throw std::runtime_error(label + " size mismatch.");
    }
}

void WriteVector(std::ostream& output, const std::string& label, const std::vector<double>& values) {
    output << label << ' ' << values.size();
    output << std::setprecision(17);
    for (double value : values) {
        output << ' ' << value;
    }
    output << '\n';
}

std::vector<double> ReadVector(std::istream& input, const std::string& expectedLabel) {
    std::string label;
    std::size_t count = 0;
    if (!(input >> label >> count) || label != expectedLabel) {
        throw std::runtime_error("Invalid model file while reading " + expectedLabel + ".");
    }
    std::vector<double> values(count, 0.0);
    for (std::size_t i = 0; i < count; ++i) {
        if (!(input >> values[i])) {
            throw std::runtime_error("Invalid model file while reading vector values.");
        }
    }
    return values;
}

void FillRandomWeights(std::vector<double>* weights, std::size_t fanIn, std::mt19937* rng) {
    if (weights == nullptr || rng == nullptr || fanIn == 0) {
        throw std::runtime_error("Weight initialization requires valid inputs.");
    }
    std::normal_distribution<double> distribution(0.0, std::sqrt(2.0 / static_cast<double>(fanIn)));
    for (double& value : *weights) {
        value = distribution(*rng);
    }
}

double ValidationLoss(const MlpClassifier& model,
                      const std::vector<std::vector<double>>& features,
                      const std::vector<SignalClass>& labels,
                      std::size_t startIndex) {
    if (startIndex >= features.size()) {
        return 0.0;
    }
    double totalLoss = 0.0;
    std::size_t count = 0;
    for (std::size_t i = startIndex; i < features.size(); ++i) {
        const auto probabilities = model.PredictProbabilities(features[i]);
        totalLoss -= std::log(std::max(probabilities[LabelIndex(labels[i])], kEpsilon));
        ++count;
    }
    return (count == 0) ? 0.0 : (totalLoss / static_cast<double>(count));
}

}  // namespace

std::vector<PriceBar> LoadPriceBars(const std::string& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Unable to open data file: " + path);
    }
    std::string line;
    if (!std::getline(input, line)) {
        throw std::runtime_error("CSV file is empty: " + path);
    }
    const auto headerFields = ParseCsvLine(line);
    std::unordered_map<std::string, std::size_t> headerMap;
    for (std::size_t i = 0; i < headerFields.size(); ++i) {
        headerMap[ToLower(headerFields[i])] = i;
    }

    const std::size_t dateIndex = RequireHeader(headerMap, "date");
    const std::size_t openIndex = RequireHeader(headerMap, "open");
    const std::size_t highIndex = RequireHeader(headerMap, "high");
    const std::size_t lowIndex = RequireHeader(headerMap, "low");
    const std::size_t closeIndex = RequireHeader(headerMap, "close");
    const std::size_t volumeIndex = RequireHeader(headerMap, "volume");

    std::vector<PriceBar> bars;
    while (std::getline(input, line)) {
        const auto trimmed = Trim(line);
        if (trimmed.empty()) {
            continue;
        }
        const auto fields = ParseCsvLine(trimmed);
        const std::size_t minColumns = std::max({dateIndex, openIndex, highIndex, lowIndex, closeIndex, volumeIndex}) + 1;
        if (fields.size() < minColumns) {
            throw std::runtime_error("Malformed CSV row with too few columns.");
        }

        PriceBar bar;
        bar.date = fields[dateIndex];
        if (bar.date.empty()) {
            throw std::runtime_error("Encountered a row with an empty date.");
        }
        bar.open = ParsePositiveDouble(fields[openIndex], "open", bar.date);
        bar.high = ParsePositiveDouble(fields[highIndex], "high", bar.date);
        bar.low = ParsePositiveDouble(fields[lowIndex], "low", bar.date);
        bar.close = ParsePositiveDouble(fields[closeIndex], "close", bar.date);
        bar.volume = ParsePositiveDouble(fields[volumeIndex], "volume", bar.date);
        if (bar.low > bar.high) {
            throw std::runtime_error("Low is greater than high on " + bar.date + ".");
        }
        if (bar.open < bar.low || bar.open > bar.high || bar.close < bar.low || bar.close > bar.high) {
            throw std::runtime_error("OHLC values fall outside the bar range on " + bar.date + ".");
        }
        bars.push_back(bar);
    }

    if (bars.size() < (kLookback + 5)) {
        throw std::runtime_error("Need at least " + std::to_string(kLookback + 5) +
                                 " rows of market data to build features.");
    }
    return bars;
}

std::vector<SignalObservation> BuildTrainingRows(const std::vector<PriceBar>& bars,
                                                 std::size_t horizon,
                                                 double threshold) {
    if (horizon == 0) {
        throw std::runtime_error("Prediction horizon must be at least 1.");
    }
    if (bars.size() <= kLookback + horizon) {
        throw std::runtime_error("Not enough rows to build training features.");
    }

    std::vector<SignalObservation> rows;
    for (std::size_t i = kLookback; i + horizon < bars.size(); ++i) {
        SignalObservation row = BuildObservationAt(bars, i);
        const double entryClose = bars[i].close;
        double maxHigh = entryClose;
        double minLow = entryClose;
        for (std::size_t h = 1; h <= horizon && i + h < bars.size(); ++h) {
            maxHigh = std::max(maxHigh, bars[i + h].high);
            minLow = std::min(minLow, bars[i + h].low);
        }

        row.exitClose = bars[i + horizon].close;
        row.oneBarReturn = (bars[i + 1].close / entryClose) - 1.0;
        row.holdingReturn = (row.exitClose / entryClose) - 1.0;
        row.maxFavorableExcursion = (maxHigh / entryClose) - 1.0;
        row.maxAdverseExcursion = (entryClose / std::max(minLow, kEpsilon)) - 1.0;
        row.label = LabelFromExcursions(row.maxFavorableExcursion, row.maxAdverseExcursion, threshold);
        rows.push_back(row);
    }
    return rows;
}

std::vector<SignalObservation> BuildInferenceRows(const std::vector<PriceBar>& bars) {
    if (bars.size() <= kLookback) {
        throw std::runtime_error("Not enough rows to build inference features.");
    }

    std::vector<SignalObservation> rows;
    for (std::size_t i = kLookback; i < bars.size(); ++i) {
        rows.push_back(BuildObservationAt(bars, i));
    }
    return rows;
}

std::size_t RequiredLookbackBars() {
    return kLookback;
}

void StandardScaler::Fit(const std::vector<std::vector<double>>& features) {
    if (features.empty()) {
        throw std::runtime_error("Cannot fit scaler on empty features.");
    }
    means_.assign(features.front().size(), 0.0);
    scales_.assign(features.front().size(), 0.0);
    for (const auto& row : features) {
        if (row.size() != means_.size()) {
            throw std::runtime_error("Feature vector length mismatch while fitting scaler.");
        }
        for (std::size_t i = 0; i < row.size(); ++i) {
            means_[i] += row[i];
        }
    }
    for (double& mean : means_) {
        mean /= static_cast<double>(features.size());
    }
    for (const auto& row : features) {
        for (std::size_t i = 0; i < row.size(); ++i) {
            const double diff = row[i] - means_[i];
            scales_[i] += diff * diff;
        }
    }
    for (double& scale : scales_) {
        scale = std::sqrt(scale / static_cast<double>(features.size()));
        if (scale < 1e-6) {
            scale = 1.0;
        }
    }
}

std::vector<double> StandardScaler::Transform(const std::vector<double>& row) const {
    if (row.size() != means_.size()) {
        throw std::runtime_error("Feature vector length mismatch while transforming.");
    }
    std::vector<double> normalized(row.size(), 0.0);
    for (std::size_t i = 0; i < row.size(); ++i) {
        normalized[i] = (row[i] - means_[i]) / scales_[i];
    }
    return normalized;
}

std::vector<std::vector<double>> StandardScaler::Transform(const std::vector<std::vector<double>>& rows) const {
    std::vector<std::vector<double>> normalized;
    normalized.reserve(rows.size());
    for (const auto& row : rows) {
        normalized.push_back(Transform(row));
    }
    return normalized;
}

void StandardScaler::Load(std::vector<double> means, std::vector<double> scales) {
    EnsureSameSize(means, scales, "Scaler");
    means_ = std::move(means);
    scales_ = std::move(scales);
}

const std::vector<double>& StandardScaler::means() const { return means_; }
const std::vector<double>& StandardScaler::scales() const { return scales_; }

MlpClassifier::MlpClassifier(std::size_t featureCount,
                             std::size_t hidden1Size,
                             std::size_t hidden2Size)
    : featureCount_(0),
      hidden1Size_(hidden1Size),
      hidden2Size_(hidden2Size),
      seed_(42) {
    if (featureCount > 0) {
        Initialize(featureCount, hidden1Size, hidden2Size, seed_);
    }
}

void MlpClassifier::Initialize(std::size_t featureCount,
                               std::size_t hidden1Size,
                               std::size_t hidden2Size,
                               std::uint32_t seed) {
    if (featureCount == 0 || hidden1Size == 0 || hidden2Size == 0) {
        throw std::runtime_error("MLP dimensions must all be greater than zero.");
    }

    featureCount_ = featureCount;
    hidden1Size_ = hidden1Size;
    hidden2Size_ = hidden2Size;
    seed_ = seed;
    weights1_.assign(hidden1Size_ * featureCount_, 0.0);
    biases1_.assign(hidden1Size_, 0.0);
    weights2_.assign(hidden2Size_ * hidden1Size_, 0.0);
    biases2_.assign(hidden2Size_, 0.0);
    weights3_.assign(kClassCount * hidden2Size_, 0.0);
    biases3_ = {};

    std::mt19937 rng(seed_);
    FillRandomWeights(&weights1_, featureCount_, &rng);
    FillRandomWeights(&weights2_, hidden1Size_, &rng);
    FillRandomWeights(&weights3_, hidden2Size_, &rng);
}

void MlpClassifier::Forward(const std::vector<double>& features,
                            std::vector<double>* z1,
                            std::vector<double>* a1,
                            std::vector<double>* z2,
                            std::vector<double>* a2,
                            std::array<double, kClassCount>* probabilities) const {
    if (features.size() != featureCount_) {
        throw std::runtime_error("Feature vector length mismatch while predicting.");
    }

    z1->assign(hidden1Size_, 0.0);
    a1->assign(hidden1Size_, 0.0);
    for (std::size_t hiddenIndex = 0; hiddenIndex < hidden1Size_; ++hiddenIndex) {
        double value = biases1_[hiddenIndex];
        for (std::size_t featureIndex = 0; featureIndex < featureCount_; ++featureIndex) {
            value += weights1_[(hiddenIndex * featureCount_) + featureIndex] * features[featureIndex];
        }
        (*z1)[hiddenIndex] = value;
        (*a1)[hiddenIndex] = std::max(0.0, value);
    }

    z2->assign(hidden2Size_, 0.0);
    a2->assign(hidden2Size_, 0.0);
    for (std::size_t hiddenIndex = 0; hiddenIndex < hidden2Size_; ++hiddenIndex) {
        double value = biases2_[hiddenIndex];
        for (std::size_t inputIndex = 0; inputIndex < hidden1Size_; ++inputIndex) {
            value += weights2_[(hiddenIndex * hidden1Size_) + inputIndex] * (*a1)[inputIndex];
        }
        (*z2)[hiddenIndex] = value;
        (*a2)[hiddenIndex] = std::max(0.0, value);
    }

    std::array<double, kClassCount> logits{};
    for (std::size_t classIndex = 0; classIndex < kClassCount; ++classIndex) {
        double score = biases3_[classIndex];
        for (std::size_t hiddenIndex = 0; hiddenIndex < hidden2Size_; ++hiddenIndex) {
            score += weights3_[(classIndex * hidden2Size_) + hiddenIndex] * (*a2)[hiddenIndex];
        }
        logits[classIndex] = score;
    }

    const double maxLogit = *std::max_element(logits.begin(), logits.end());
    double denominator = 0.0;
    for (double& value : logits) {
        value = std::exp(value - maxLogit);
        denominator += value;
    }
    for (std::size_t i = 0; i < kClassCount; ++i) {
        (*probabilities)[i] = logits[i] / std::max(denominator, kEpsilon);
    }
}

TrainingReport MlpClassifier::Train(const std::vector<std::vector<double>>& features,
                                    const std::vector<SignalClass>& labels,
                                    std::size_t epochs,
                                    double learningRate,
                                    double l2,
                                    std::size_t batchSize,
                                    std::size_t patience) {
    if (features.empty() || labels.empty() || features.size() != labels.size()) {
        throw std::runtime_error("Training data is empty or mismatched.");
    }
    if (featureCount_ == 0) {
        Initialize(features.front().size(), hidden1Size_, hidden2Size_, seed_);
    }
    if (batchSize == 0) {
        throw std::runtime_error("batchSize must be at least 1.");
    }
    for (const auto& row : features) {
        if (row.size() != featureCount_) {
            throw std::runtime_error("Feature vector length mismatch while training.");
        }
    }

    std::size_t validationCount = 0;
    if (features.size() >= (kMinimumValidationRows * 2)) {
        validationCount = std::max<std::size_t>(
            static_cast<std::size_t>(features.size() * kValidationFraction),
            kMinimumValidationRows);
        validationCount = std::min(validationCount, features.size() / 4);
    }
    std::size_t trainCount = features.size() - validationCount;
    if (trainCount == 0) {
        throw std::runtime_error("Not enough rows to build a training split.");
    }

    std::vector<std::size_t> indices(trainCount, 0);
    std::iota(indices.begin(), indices.end(), 0);
    std::mt19937 rng(seed_);

    std::array<double, kClassCount> classCounts{};
    for (std::size_t i = 0; i < trainCount; ++i) {
        classCounts[LabelIndex(labels[i])] += 1.0;
    }

    std::vector<double> bestWeights1 = weights1_;
    std::vector<double> bestBiases1 = biases1_;
    std::vector<double> bestWeights2 = weights2_;
    std::vector<double> bestBiases2 = biases2_;
    std::vector<double> bestWeights3 = weights3_;
    std::array<double, kClassCount> bestBiases3 = biases3_;

    double bestValidationLoss = std::numeric_limits<double>::infinity();
    std::size_t epochsWithoutImprovement = 0;
    TrainingReport report;

    for (std::size_t epoch = 0; epoch < epochs; ++epoch) {
        std::shuffle(indices.begin(), indices.end(), rng);
        const double epochLearningRate = learningRate / (1.0 + (0.01 * static_cast<double>(epoch)));

        for (std::size_t batchStart = 0; batchStart < trainCount; batchStart += batchSize) {
            const std::size_t batchEnd = std::min(batchStart + batchSize, trainCount);
            const std::size_t batchLength = batchEnd - batchStart;

            std::vector<double> gradient1(weights1_.size(), 0.0);
            std::vector<double> gradientBias1(biases1_.size(), 0.0);
            std::vector<double> gradient2(weights2_.size(), 0.0);
            std::vector<double> gradientBias2(biases2_.size(), 0.0);
            std::vector<double> gradient3(weights3_.size(), 0.0);
            std::array<double, kClassCount> gradientBias3{};

            std::vector<double> z1;
            std::vector<double> a1;
            std::vector<double> z2;
            std::vector<double> a2;
            std::array<double, kClassCount> probabilities{};

            for (std::size_t batchIndex = batchStart; batchIndex < batchEnd; ++batchIndex) {
                const std::size_t rowIndex = indices[batchIndex];
                Forward(features[rowIndex], &z1, &a1, &z2, &a2, &probabilities);

                const std::size_t labelIndex = LabelIndex(labels[rowIndex]);
                const double classWeight = static_cast<double>(trainCount) /
                    (kClassCount * std::max(classCounts[labelIndex], 1.0));

                std::array<double, kClassCount> outputDelta{};
                for (std::size_t classIndex = 0; classIndex < kClassCount; ++classIndex) {
                    const double expected = (classIndex == labelIndex) ? 1.0 : 0.0;
                    outputDelta[classIndex] = (probabilities[classIndex] - expected) * classWeight;
                    gradientBias3[classIndex] += outputDelta[classIndex];
                    for (std::size_t hiddenIndex = 0; hiddenIndex < hidden2Size_; ++hiddenIndex) {
                        gradient3[(classIndex * hidden2Size_) + hiddenIndex] += outputDelta[classIndex] * a2[hiddenIndex];
                    }
                }

                std::vector<double> hiddenDelta2(hidden2Size_, 0.0);
                for (std::size_t hiddenIndex = 0; hiddenIndex < hidden2Size_; ++hiddenIndex) {
                    double delta = 0.0;
                    for (std::size_t classIndex = 0; classIndex < kClassCount; ++classIndex) {
                        delta += outputDelta[classIndex] * weights3_[(classIndex * hidden2Size_) + hiddenIndex];
                    }
                    if (z2[hiddenIndex] <= 0.0) {
                        delta = 0.0;
                    }
                    hiddenDelta2[hiddenIndex] = delta;
                    gradientBias2[hiddenIndex] += delta;
                    for (std::size_t inputIndex = 0; inputIndex < hidden1Size_; ++inputIndex) {
                        gradient2[(hiddenIndex * hidden1Size_) + inputIndex] += delta * a1[inputIndex];
                    }
                }

                std::vector<double> hiddenDelta1(hidden1Size_, 0.0);
                for (std::size_t hiddenIndex = 0; hiddenIndex < hidden1Size_; ++hiddenIndex) {
                    double delta = 0.0;
                    for (std::size_t nextIndex = 0; nextIndex < hidden2Size_; ++nextIndex) {
                        delta += hiddenDelta2[nextIndex] * weights2_[(nextIndex * hidden1Size_) + hiddenIndex];
                    }
                    if (z1[hiddenIndex] <= 0.0) {
                        delta = 0.0;
                    }
                    hiddenDelta1[hiddenIndex] = delta;
                    gradientBias1[hiddenIndex] += delta;
                    for (std::size_t featureIndex = 0; featureIndex < featureCount_; ++featureIndex) {
                        gradient1[(hiddenIndex * featureCount_) + featureIndex] += delta * features[rowIndex][featureIndex];
                    }
                }
            }

            const double batchScale = 1.0 / static_cast<double>(batchLength);
            for (std::size_t i = 0; i < weights1_.size(); ++i) {
                weights1_[i] -= epochLearningRate * ((gradient1[i] * batchScale) + (l2 * weights1_[i]));
            }
            for (std::size_t i = 0; i < biases1_.size(); ++i) {
                biases1_[i] -= epochLearningRate * gradientBias1[i] * batchScale;
            }
            for (std::size_t i = 0; i < weights2_.size(); ++i) {
                weights2_[i] -= epochLearningRate * ((gradient2[i] * batchScale) + (l2 * weights2_[i]));
            }
            for (std::size_t i = 0; i < biases2_.size(); ++i) {
                biases2_[i] -= epochLearningRate * gradientBias2[i] * batchScale;
            }
            for (std::size_t i = 0; i < weights3_.size(); ++i) {
                weights3_[i] -= epochLearningRate * ((gradient3[i] * batchScale) + (l2 * weights3_[i]));
            }
            for (std::size_t i = 0; i < kClassCount; ++i) {
                biases3_[i] -= epochLearningRate * gradientBias3[i] * batchScale;
            }
        }

        const double validationLoss = ValidationLoss(*this, features, labels, trainCount);
        report.epochsRun = epoch + 1;
        if (validationCount == 0 || (validationLoss + kImprovementTolerance) < bestValidationLoss) {
            bestValidationLoss = validationLoss;
            bestWeights1 = weights1_;
            bestBiases1 = biases1_;
            bestWeights2 = weights2_;
            bestBiases2 = biases2_;
            bestWeights3 = weights3_;
            bestBiases3 = biases3_;
            epochsWithoutImprovement = 0;
        } else {
            ++epochsWithoutImprovement;
            if (epochsWithoutImprovement >= patience) {
                break;
            }
        }
    }

    weights1_ = std::move(bestWeights1);
    biases1_ = std::move(bestBiases1);
    weights2_ = std::move(bestWeights2);
    biases2_ = std::move(bestBiases2);
    weights3_ = std::move(bestWeights3);
    biases3_ = bestBiases3;
    report.bestValidationLoss = std::isfinite(bestValidationLoss) ? bestValidationLoss : 0.0;
    return report;
}

std::array<double, kClassCount> MlpClassifier::PredictProbabilities(const std::vector<double>& features) const {
    std::vector<double> z1;
    std::vector<double> a1;
    std::vector<double> z2;
    std::vector<double> a2;
    std::array<double, kClassCount> probabilities{};
    Forward(features, &z1, &a1, &z2, &a2, &probabilities);
    return probabilities;
}

SignalClass MlpClassifier::Predict(const std::vector<double>& features) const {
    const auto probabilities = PredictProbabilities(features);
    const auto best = std::max_element(probabilities.begin(), probabilities.end());
    return SignalFromIndex(static_cast<std::size_t>(std::distance(probabilities.begin(), best)));
}

void MlpClassifier::Load(std::size_t featureCount,
                         std::size_t hidden1Size,
                         std::size_t hidden2Size,
                         std::vector<double> weights1,
                         std::vector<double> biases1,
                         std::vector<double> weights2,
                         std::vector<double> biases2,
                         std::vector<double> weights3,
                         std::array<double, kClassCount> biases3) {
    if (featureCount == 0 || hidden1Size == 0 || hidden2Size == 0) {
        throw std::runtime_error("Loaded model dimensions must be greater than zero.");
    }
    if (weights1.size() != featureCount * hidden1Size ||
        biases1.size() != hidden1Size ||
        weights2.size() != hidden1Size * hidden2Size ||
        biases2.size() != hidden2Size ||
        weights3.size() != hidden2Size * kClassCount) {
        throw std::runtime_error("Model weight sizes do not match the saved architecture.");
    }

    featureCount_ = featureCount;
    hidden1Size_ = hidden1Size;
    hidden2Size_ = hidden2Size;
    weights1_ = std::move(weights1);
    biases1_ = std::move(biases1);
    weights2_ = std::move(weights2);
    biases2_ = std::move(biases2);
    weights3_ = std::move(weights3);
    biases3_ = biases3;
}

std::size_t MlpClassifier::featureCount() const { return featureCount_; }
std::size_t MlpClassifier::hidden1Size() const { return hidden1Size_; }
std::size_t MlpClassifier::hidden2Size() const { return hidden2Size_; }
const std::vector<double>& MlpClassifier::weights1() const { return weights1_; }
const std::vector<double>& MlpClassifier::biases1() const { return biases1_; }
const std::vector<double>& MlpClassifier::weights2() const { return weights2_; }
const std::vector<double>& MlpClassifier::biases2() const { return biases2_; }
const std::vector<double>& MlpClassifier::weights3() const { return weights3_; }
const std::array<double, kClassCount>& MlpClassifier::biases3() const { return biases3_; }

double SignalConfidence(const std::array<double, kClassCount>& probabilities) {
    return *std::max_element(probabilities.begin(), probabilities.end());
}

SignalClass ApplyConfidenceThreshold(const std::array<double, kClassCount>& probabilities,
                                     SignalClass predicted,
                                     double minConfidence) {
    if (predicted == SignalClass::Hold) {
        return SignalClass::Hold;
    }
    if (SignalConfidence(probabilities) < minConfidence) {
        return SignalClass::Hold;
    }
    return predicted;
}

EvaluationResult EvaluateModel(const MlpClassifier& model,
                               const std::vector<std::vector<double>>& features,
                               const std::vector<SignalObservation>& rows,
                               const ModelMetadata& metadata) {
    if (features.size() != rows.size()) {
        throw std::runtime_error("Feature and row counts do not match during evaluation.");
    }

    EvaluationResult result;
    const std::size_t step = std::max<std::size_t>(1, metadata.horizon);
    const double sideCostFraction = metadata.roundTripCostFraction * 0.5;
    double equity = 1.0;
    double benchmarkEquity = 1.0;
    double peakEquity = 1.0;

    for (std::size_t i = 0; i < features.size(); i += step) {
        const auto probabilities = model.PredictProbabilities(features[i]);
        const auto best = std::max_element(probabilities.begin(), probabilities.end());
        const SignalClass rawSignal = SignalFromIndex(static_cast<std::size_t>(std::distance(probabilities.begin(), best)));
        const SignalClass predicted = ApplyConfidenceThreshold(probabilities, rawSignal, metadata.minConfidence);

        ++result.total;
        if (predicted == rows[i].label) {
            ++result.correct;
        }

        benchmarkEquity *= (1.0 + rows[i].holdingReturn);
        if (predicted == SignalClass::Buy) {
            equity *= (1.0 - sideCostFraction);
            equity *= (1.0 + rows[i].holdingReturn);
            equity *= (1.0 - sideCostFraction);
            ++result.trades;
        }

        peakEquity = std::max(peakEquity, equity);
        result.maxDrawdown = std::max(result.maxDrawdown, 1.0 - (equity / std::max(peakEquity, kEpsilon)));
    }

    if (result.total > 0) {
        result.accuracy = static_cast<double>(result.correct) / static_cast<double>(result.total);
    }
    result.strategyReturn = equity - 1.0;
    result.benchmarkReturn = benchmarkEquity - 1.0;
    return result;
}

std::string SignalToString(SignalClass signal) {
    switch (signal) {
        case SignalClass::Sell: return "SELL";
        case SignalClass::Hold: return "HOLD";
        case SignalClass::Buy: return "BUY";
    }
    return "HOLD";
}

void SaveModel(const std::string& path, const TrainedModel& model) {
    const buy_sell_fs::path target(path);
    if (target.has_parent_path()) {
        buy_sell_fs::create_directories(target.parent_path());
    }
    std::ofstream output(path, std::ios::trunc);
    if (!output) {
        throw std::runtime_error("Unable to write model file: " + path);
    }

    output << "BUYSELL_MODEL_V2\n";
    output << std::setprecision(17);
    output << "horizon " << model.metadata.horizon << '\n';
    output << "threshold " << model.metadata.threshold << '\n';
    output << "min_confidence " << model.metadata.minConfidence << '\n';
    output << "round_trip_cost " << model.metadata.roundTripCostFraction << '\n';
    output << "lookback_bars " << model.metadata.lookbackBars << '\n';
    output << "signal_confirmations " << model.metadata.signalConfirmations << '\n';
    output << "feature_count " << model.classifier.featureCount() << '\n';
    output << "hidden1_size " << model.classifier.hidden1Size() << '\n';
    output << "hidden2_size " << model.classifier.hidden2Size() << '\n';
    WriteVector(output, "means", model.scaler.means());
    WriteVector(output, "scales", model.scaler.scales());
    WriteVector(output, "weights1", model.classifier.weights1());
    WriteVector(output, "biases1", model.classifier.biases1());
    WriteVector(output, "weights2", model.classifier.weights2());
    WriteVector(output, "biases2", model.classifier.biases2());
    WriteVector(output, "weights3", model.classifier.weights3());
    output << "biases3 " << kClassCount;
    for (double value : model.classifier.biases3()) {
        output << ' ' << value;
    }
    output << '\n';
}

TrainedModel LoadModel(const std::string& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Unable to open model file: " + path);
    }

    std::string magic;
    if (!(input >> magic)) {
        throw std::runtime_error("Model file is empty.");
    }
    if (magic == "BUYSELL_MODEL_V1") {
        throw std::runtime_error("Model format is outdated. Retrain with the current trainer.");
    }
    if (magic != "BUYSELL_MODEL_V2") {
        throw std::runtime_error("Unrecognized model format.");
    }

    TrainedModel model;
    std::string label;
    std::size_t featureCount = 0;
    std::size_t hidden1Size = 0;
    std::size_t hidden2Size = 0;

    if (!(input >> label >> model.metadata.horizon) || label != "horizon") {
        throw std::runtime_error("Invalid model metadata: horizon.");
    }
    if (!(input >> label >> model.metadata.threshold) || label != "threshold") {
        throw std::runtime_error("Invalid model metadata: threshold.");
    }
    if (!(input >> label >> model.metadata.minConfidence) || label != "min_confidence") {
        throw std::runtime_error("Invalid model metadata: min_confidence.");
    }
    if (!(input >> label >> model.metadata.roundTripCostFraction) || label != "round_trip_cost") {
        throw std::runtime_error("Invalid model metadata: round_trip_cost.");
    }
    if (!(input >> label >> model.metadata.lookbackBars) || label != "lookback_bars") {
        throw std::runtime_error("Invalid model metadata: lookback_bars.");
    }
    if (!(input >> label >> model.metadata.signalConfirmations) || label != "signal_confirmations") {
        throw std::runtime_error("Invalid model metadata: signal_confirmations.");
    }
    if (!(input >> label >> featureCount) || label != "feature_count") {
        throw std::runtime_error("Invalid model metadata: feature_count.");
    }
    if (!(input >> label >> hidden1Size) || label != "hidden1_size") {
        throw std::runtime_error("Invalid model metadata: hidden1_size.");
    }
    if (!(input >> label >> hidden2Size) || label != "hidden2_size") {
        throw std::runtime_error("Invalid model metadata: hidden2_size.");
    }

    auto means = ReadVector(input, "means");
    auto scales = ReadVector(input, "scales");
    auto weights1 = ReadVector(input, "weights1");
    auto biases1 = ReadVector(input, "biases1");
    auto weights2 = ReadVector(input, "weights2");
    auto biases2 = ReadVector(input, "biases2");
    auto weights3 = ReadVector(input, "weights3");

    std::string biasLabel;
    std::size_t biasCount = 0;
    if (!(input >> biasLabel >> biasCount) || biasLabel != "biases3" || biasCount != kClassCount) {
        throw std::runtime_error("Invalid model metadata: biases3.");
    }
    std::array<double, kClassCount> biases3{};
    for (std::size_t i = 0; i < kClassCount; ++i) {
        if (!(input >> biases3[i])) {
            throw std::runtime_error("Invalid model file while reading output biases.");
        }
    }

    if (means.size() != featureCount || scales.size() != featureCount) {
        throw std::runtime_error("Model scaler size does not match feature count.");
    }

    model.scaler.Load(std::move(means), std::move(scales));
    model.classifier.Load(featureCount,
                          hidden1Size,
                          hidden2Size,
                          std::move(weights1),
                          std::move(biases1),
                          std::move(weights2),
                          std::move(biases2),
                          std::move(weights3),
                          biases3);
    return model;
}

}  // namespace buy_sell
