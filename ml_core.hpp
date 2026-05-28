#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace buy_sell {

constexpr std::size_t kClassCount = 3;

enum class SignalClass : std::size_t {
    Sell = 0,
    Hold = 1,
    Buy = 2,
};

struct PriceBar {
    std::string date;
    double open = 0.0;
    double high = 0.0;
    double low = 0.0;
    double close = 0.0;
    double volume = 0.0;
};

struct SignalObservation {
    std::string date;
    std::vector<double> features;
    SignalClass label = SignalClass::Hold;
    double currentClose = 0.0;
    double exitClose = 0.0;
    double oneBarReturn = 0.0;
    double holdingReturn = 0.0;
    double maxFavorableExcursion = 0.0;
    double maxAdverseExcursion = 0.0;
};

struct ModelMetadata {
    std::size_t horizon = 3;
    double threshold = 0.015;
    double minConfidence = 0.60;
    double roundTripCostFraction = 0.0002;
    std::size_t lookbackBars = 20;
    std::size_t signalConfirmations = 3;
};

struct EvaluationResult {
    double accuracy = 0.0;
    double strategyReturn = 0.0;
    double benchmarkReturn = 0.0;
    double maxDrawdown = 0.0;
    std::size_t correct = 0;
    std::size_t total = 0;
    std::size_t trades = 0;
};

struct TrainingReport {
    std::size_t epochsRun = 0;
    double bestValidationLoss = 0.0;
};

class StandardScaler {
public:
    void Fit(const std::vector<std::vector<double>>& features);
    std::vector<double> Transform(const std::vector<double>& row) const;
    std::vector<std::vector<double>> Transform(const std::vector<std::vector<double>>& rows) const;
    void Load(std::vector<double> means, std::vector<double> scales);
    const std::vector<double>& means() const;
    const std::vector<double>& scales() const;

private:
    std::vector<double> means_;
    std::vector<double> scales_;
};

class MlpClassifier {
public:
    explicit MlpClassifier(std::size_t featureCount = 0,
                           std::size_t hidden1Size = 32,
                           std::size_t hidden2Size = 16);
    void Initialize(std::size_t featureCount,
                    std::size_t hidden1Size = 32,
                    std::size_t hidden2Size = 16,
                    std::uint32_t seed = 42);
    TrainingReport Train(const std::vector<std::vector<double>>& features,
                         const std::vector<SignalClass>& labels,
                         std::size_t epochs,
                         double learningRate,
                         double l2,
                         std::size_t batchSize,
                         std::size_t patience);
    std::array<double, kClassCount> PredictProbabilities(const std::vector<double>& features) const;
    SignalClass Predict(const std::vector<double>& features) const;
    void Load(std::size_t featureCount,
              std::size_t hidden1Size,
              std::size_t hidden2Size,
              std::vector<double> weights1,
              std::vector<double> biases1,
              std::vector<double> weights2,
              std::vector<double> biases2,
              std::vector<double> weights3,
              std::array<double, kClassCount> biases3);
    std::size_t featureCount() const;
    std::size_t hidden1Size() const;
    std::size_t hidden2Size() const;
    const std::vector<double>& weights1() const;
    const std::vector<double>& biases1() const;
    const std::vector<double>& weights2() const;
    const std::vector<double>& biases2() const;
    const std::vector<double>& weights3() const;
    const std::array<double, kClassCount>& biases3() const;

private:
    void Forward(const std::vector<double>& features,
                 std::vector<double>* z1,
                 std::vector<double>* a1,
                 std::vector<double>* z2,
                 std::vector<double>* a2,
                 std::array<double, kClassCount>* probabilities) const;
    std::size_t featureCount_ = 0;
    std::size_t hidden1Size_ = 32;
    std::size_t hidden2Size_ = 16;
    std::vector<double> weights1_;
    std::vector<double> biases1_;
    std::vector<double> weights2_;
    std::vector<double> biases2_;
    std::vector<double> weights3_;
    std::array<double, kClassCount> biases3_{};
    std::uint32_t seed_ = 42;
};

struct TrainedModel {
    ModelMetadata metadata;
    StandardScaler scaler;
    MlpClassifier classifier;
};

std::vector<PriceBar> LoadPriceBars(const std::string& path);
std::vector<SignalObservation> BuildTrainingRows(const std::vector<PriceBar>& bars,
                                                std::size_t horizon,
                                                double threshold);
std::vector<SignalObservation> BuildInferenceRows(const std::vector<PriceBar>& bars);
std::size_t RequiredLookbackBars();
EvaluationResult EvaluateModel(const MlpClassifier& model,
                               const std::vector<std::vector<double>>& features,
                               const std::vector<SignalObservation>& rows,
                               const ModelMetadata& metadata);
double SignalConfidence(const std::array<double, kClassCount>& probabilities);
SignalClass ApplyConfidenceThreshold(const std::array<double, kClassCount>& probabilities,
                                     SignalClass predicted,
                                     double minConfidence);
std::string SignalToString(SignalClass signal);
void SaveModel(const std::string& path, const TrainedModel& model);
TrainedModel LoadModel(const std::string& path);

}  // namespace buy_sell
