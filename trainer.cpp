#include "filesystem_compat.hpp"
#include "market_data.hpp"
#include "ml_core.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace buy_sell;

namespace {

struct TrainingOptions {
    std::vector<std::string> symbols;
    std::vector<std::string> alpacaBarsSymbols;
    std::string symbolsFile;
    std::vector<std::string> csvPaths;
    std::string dataDirectory;
    std::string downloadDirectory = "data/downloads";
    std::string alpacaTimeframe = "1Min";
    std::string alpacaStart;
    std::string alpacaEnd;
    std::string alpacaFeed = "iex";
    std::size_t alpacaLimit = 10000;
    std::string modelOut = "models/model.txt";
    double trainRatio = 0.75;
    std::size_t horizon = 3;
    double threshold = 0.015;
    double minConfidence = 0.60;
    double roundTripCostFraction = 0.0002;
    std::size_t epochs = 2500;
    double learningRate = 0.05;
    double l2 = 0.001;
    std::size_t batchSize = 32;
    std::size_t patience = 20;
    std::size_t hidden1Size = 32;
    std::size_t hidden2Size = 16;
    std::size_t signalConfirmations = 3;
};

std::string Trim(const std::string& value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return "";
    }
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

void PrintUsage(const char* executable) {
    std::cout << "Usage: " << executable << " [options]\n"
              << "  --symbol <ticker>       Download daily history for one symbol and include it\n"
              << "  --alpaca-bars-symbol <ticker>  Download Alpaca historical bars for one symbol\n"
              << "  --symbols-file <path>   Text file with one ticker per line\n"
              << "  --data <path>           Existing CSV to include in training\n"
              << "  --data-dir <path>       Directory of CSV files to include in training\n"
              << "  --download-dir <path>   Where downloaded CSV files are stored\n"
              << "  --alpaca-timeframe <tf> Alpaca timeframe such as 1Min or 5Min\n"
              << "  --alpaca-start <utc>    Alpaca start time in ISO-8601 UTC format\n"
              << "  --alpaca-end <utc>      Alpaca end time in ISO-8601 UTC format\n"
              << "  --alpaca-feed <feed>    Alpaca feed: iex, sip, or otc\n"
              << "  --alpaca-limit <count>  Max bars per Alpaca page (default 10000)\n"
              << "  --model-out <path>      Output model file (default models/model.txt)\n"
              << "  --train-ratio <0-1>     Chronological train split per dataset\n"
              << "  --horizon <bars>        Forward labeling horizon in bars\n"
              << "  --threshold <decimal>   Return threshold for buy/sell labels\n"
              << "  --min-confidence <0-1>  Confidence gate for live and backtest actions\n"
              << "  --round-trip-cost <x>   Total round-trip trading cost fraction\n"
              << "  --epochs <count>        Gradient descent steps\n"
              << "  --learning-rate <rate>  Training learning rate\n"
              << "  --l2 <value>            L2 regularization strength\n"
              << "  --batch-size <count>    Mini-batch size for SGD\n"
              << "  --patience <count>      Early stopping patience in epochs\n"
              << "  --hidden1 <count>       Width of the first hidden layer\n"
              << "  --hidden2 <count>       Width of the second hidden layer\n"
              << "  --signal-confirmations <count>  Live bar confirmations before acting\n"
              << "  --help                  Show this message\n";
}

TrainingOptions ParseArguments(int argc, char** argv) {
    TrainingOptions options;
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
        } else if (argument == "--symbol") {
            options.symbols.push_back(requireValue(argument));
        } else if (argument == "--alpaca-bars-symbol") {
            options.alpacaBarsSymbols.push_back(requireValue(argument));
        } else if (argument == "--symbols-file") {
            options.symbolsFile = requireValue(argument);
        } else if (argument == "--data") {
            options.csvPaths.push_back(requireValue(argument));
        } else if (argument == "--data-dir") {
            options.dataDirectory = requireValue(argument);
        } else if (argument == "--download-dir") {
            options.downloadDirectory = requireValue(argument);
        } else if (argument == "--alpaca-timeframe") {
            options.alpacaTimeframe = requireValue(argument);
        } else if (argument == "--alpaca-start") {
            options.alpacaStart = requireValue(argument);
        } else if (argument == "--alpaca-end") {
            options.alpacaEnd = requireValue(argument);
        } else if (argument == "--alpaca-feed") {
            options.alpacaFeed = requireValue(argument);
        } else if (argument == "--alpaca-limit") {
            options.alpacaLimit = static_cast<std::size_t>(std::stoul(requireValue(argument)));
        } else if (argument == "--model-out") {
            options.modelOut = requireValue(argument);
        } else if (argument == "--train-ratio") {
            options.trainRatio = std::stod(requireValue(argument));
        } else if (argument == "--horizon") {
            options.horizon = static_cast<std::size_t>(std::stoul(requireValue(argument)));
        } else if (argument == "--threshold") {
            options.threshold = std::stod(requireValue(argument));
        } else if (argument == "--min-confidence") {
            options.minConfidence = std::stod(requireValue(argument));
        } else if (argument == "--round-trip-cost") {
            options.roundTripCostFraction = std::stod(requireValue(argument));
        } else if (argument == "--epochs") {
            options.epochs = static_cast<std::size_t>(std::stoul(requireValue(argument)));
        } else if (argument == "--learning-rate") {
            options.learningRate = std::stod(requireValue(argument));
        } else if (argument == "--l2") {
            options.l2 = std::stod(requireValue(argument));
        } else if (argument == "--batch-size") {
            options.batchSize = static_cast<std::size_t>(std::stoul(requireValue(argument)));
        } else if (argument == "--patience") {
            options.patience = static_cast<std::size_t>(std::stoul(requireValue(argument)));
        } else if (argument == "--hidden1") {
            options.hidden1Size = static_cast<std::size_t>(std::stoul(requireValue(argument)));
        } else if (argument == "--hidden2") {
            options.hidden2Size = static_cast<std::size_t>(std::stoul(requireValue(argument)));
        } else if (argument == "--signal-confirmations") {
            options.signalConfirmations = static_cast<std::size_t>(std::stoul(requireValue(argument)));
        } else {
            throw std::runtime_error("Unknown argument: " + argument);
        }
    }

    if (options.trainRatio <= 0.5 || options.trainRatio >= 0.95) {
        throw std::runtime_error("train-ratio must be between 0.5 and 0.95.");
    }
    if (options.horizon == 0) {
        throw std::runtime_error("horizon must be at least 1.");
    }
    if (options.threshold <= 0.0 || options.threshold >= 0.25) {
        throw std::runtime_error("threshold must be between 0 and 0.25.");
    }
    if (options.minConfidence <= 0.0 || options.minConfidence >= 1.0) {
        throw std::runtime_error("min-confidence must be between 0 and 1.");
    }
    if (options.roundTripCostFraction < 0.0 || options.roundTripCostFraction >= 0.05) {
        throw std::runtime_error("round-trip-cost must be between 0 and 0.05.");
    }
    if (options.learningRate <= 0.0 || options.learningRate > 1.0) {
        throw std::runtime_error("learning-rate must be between 0 and 1.");
    }
    if (options.epochs < 100) {
        throw std::runtime_error("epochs must be at least 100.");
    }
    if (options.batchSize == 0) {
        throw std::runtime_error("batch-size must be at least 1.");
    }
    if (options.patience == 0) {
        throw std::runtime_error("patience must be at least 1.");
    }
    if (options.hidden1Size == 0 || options.hidden2Size == 0) {
        throw std::runtime_error("hidden layer sizes must be at least 1.");
    }
    if (options.signalConfirmations == 0) {
        throw std::runtime_error("signal-confirmations must be at least 1.");
    }
    if (!options.alpacaBarsSymbols.empty() && (options.alpacaStart.empty() || options.alpacaEnd.empty())) {
        throw std::runtime_error("alpaca-start and alpaca-end are required when using alpaca-bars-symbol.");
    }
    if (options.alpacaLimit == 0 || options.alpacaLimit > 10000) {
        throw std::runtime_error("alpaca-limit must be between 1 and 10000.");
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

void LoadSymbolsFromFile(const std::string& path, std::vector<std::string>* symbols) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Unable to open symbols file: " + path);
    }
    std::string line;
    while (std::getline(input, line)) {
        const std::string trimmed = Trim(line);
        if (!trimmed.empty()) {
            symbols->push_back(trimmed);
        }
    }
}

std::vector<std::string> GatherCsvPaths(const TrainingOptions& options) {
    std::vector<std::string> csvPaths = options.csvPaths;
    std::vector<std::string> symbols = options.symbols;
    if (!options.symbolsFile.empty()) {
        LoadSymbolsFromFile(options.symbolsFile, &symbols);
    }
    for (const auto& symbol : symbols) {
        const std::string downloaded = DownloadDailyHistoryCsvStooq(symbol, options.downloadDirectory);
        csvPaths.push_back(downloaded);
        std::cout << "Downloaded " << symbol << " to " << downloaded << "\n";
    }
    if (!options.alpacaBarsSymbols.empty()) {
        const std::string clientId = ReadRequiredEnvironmentVariable("ALPACA_CLIENT_ID");
        const std::string clientSecret = ReadRequiredEnvironmentVariable("ALPACA_CLIENT_SECRET");
        const AlpacaCredentials credentials{clientId, clientSecret};
        for (const auto& symbol : options.alpacaBarsSymbols) {
            AlpacaBarsRequest request;
            request.symbol = symbol;
            request.timeframe = options.alpacaTimeframe;
            request.startIso8601 = options.alpacaStart;
            request.endIso8601 = options.alpacaEnd;
            request.feed = options.alpacaFeed;
            request.pageLimit = options.alpacaLimit;
            request.downloadDirectory = options.downloadDirectory;
            const std::string downloaded = DownloadAlpacaBarsCsv(request, credentials);
            csvPaths.push_back(downloaded);
            std::cout << "Downloaded Alpaca bars for " << symbol << " to " << downloaded << "\n";
        }
    }
    if (!options.dataDirectory.empty()) {
        const buy_sell_fs::path root(options.dataDirectory);
        if (!buy_sell_fs::exists(root)) {
            throw std::runtime_error("Training data directory does not exist: " + options.dataDirectory);
        }
        for (const auto& entry : buy_sell_fs::directory_iterator(root)) {
            if (entry.is_regular_file() && entry.path().extension() == ".csv") {
                csvPaths.push_back(entry.path().string());
            }
        }
    }
    if (csvPaths.empty()) {
        csvPaths.push_back("data/sample_prices.csv");
    }
    std::sort(csvPaths.begin(), csvPaths.end());
    csvPaths.erase(std::unique(csvPaths.begin(), csvPaths.end()), csvPaths.end());
    return csvPaths;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const TrainingOptions options = ParseArguments(argc, argv);
        const auto csvPaths = GatherCsvPaths(options);

        std::vector<std::vector<double>> trainFeaturesRaw;
        std::vector<SignalClass> trainLabels;
        std::vector<SignalObservation> testRows;
        std::size_t loadedFiles = 0;
        std::size_t loadedBars = 0;

        for (const auto& path : csvPaths) {
            const auto bars = LoadPriceBars(path);
            const auto rows = BuildTrainingRows(bars, options.horizon, options.threshold);
            const std::size_t split = static_cast<std::size_t>(std::floor(rows.size() * options.trainRatio));
            if (split < 10 || split >= rows.size()) {
                throw std::runtime_error("Dataset is too small after the train/test split: " + path);
            }
            for (std::size_t i = 0; i < split; ++i) {
                trainFeaturesRaw.push_back(rows[i].features);
                trainLabels.push_back(rows[i].label);
            }
            for (std::size_t i = split; i < rows.size(); ++i) {
                testRows.push_back(rows[i]);
            }
            ++loadedFiles;
            loadedBars += bars.size();
        }

        if (trainFeaturesRaw.empty() || testRows.empty()) {
            throw std::runtime_error("Training did not produce enough rows.");
        }

        StandardScaler scaler;
        scaler.Fit(trainFeaturesRaw);
        const auto trainFeatures = scaler.Transform(trainFeaturesRaw);

        std::vector<std::vector<double>> testFeatures;
        testFeatures.reserve(testRows.size());
        for (const auto& row : testRows) {
            testFeatures.push_back(scaler.Transform(row.features));
        }

        MlpClassifier classifier(trainFeatures.front().size(), options.hidden1Size, options.hidden2Size);
        const TrainingReport trainingReport = classifier.Train(trainFeatures,
                                                               trainLabels,
                                                               options.epochs,
                                                               options.learningRate,
                                                               options.l2,
                                                               options.batchSize,
                                                               options.patience);

        TrainedModel model;
        model.metadata.horizon = options.horizon;
        model.metadata.threshold = options.threshold;
        model.metadata.minConfidence = options.minConfidence;
        model.metadata.roundTripCostFraction = options.roundTripCostFraction;
        model.metadata.lookbackBars = RequiredLookbackBars();
        model.metadata.signalConfirmations = options.signalConfirmations;
        model.scaler = scaler;
        model.classifier = classifier;
        const auto evaluation = EvaluateModel(model.classifier, testFeatures, testRows, model.metadata);
        SaveModel(options.modelOut, model);

        std::cout << "Trainer\n";
        std::cout << "=======\n";
        std::cout << "Datasets: " << loadedFiles << "\n";
        std::cout << "Bars loaded: " << loadedBars << "\n";
        std::cout << "Train rows: " << trainFeatures.size() << ", test rows: " << testRows.size() << "\n";
        std::cout << "Horizon: " << options.horizon << " bar(s), threshold: "
                  << std::fixed << std::setprecision(2) << (options.threshold * 100.0) << "%\n";
        std::cout << "Model: 2-layer MLP (" << options.hidden1Size << " -> " << options.hidden2Size << ")\n";
        std::cout << "Mini-batch SGD: batch=" << options.batchSize
                  << ", epochs run=" << trainingReport.epochsRun
                  << ", best validation loss=" << std::setprecision(6) << trainingReport.bestValidationLoss << "\n";
        std::cout << "Confidence gate: " << std::setprecision(1) << (options.minConfidence * 100.0)
                  << "%, round-trip cost: " << std::setprecision(3) << (options.roundTripCostFraction * 100.0) << "%\n";
        std::cout << "Accuracy on held-out rows: " << std::setprecision(1) << (evaluation.accuracy * 100.0)
                  << "% (" << evaluation.correct << "/" << evaluation.total << ")\n";
        std::cout << "Strategy return on held-out rows: " << std::setprecision(2)
                  << (evaluation.strategyReturn * 100.0) << "%\n";
        std::cout << "Benchmark return on held-out rows: " << std::setprecision(2)
                  << (evaluation.benchmarkReturn * 100.0) << "%\n";
        std::cout << "Max drawdown on held-out rows: " << std::setprecision(2)
                  << (evaluation.maxDrawdown * 100.0) << "%\n";
        std::cout << "Trades taken on held-out rows: " << evaluation.trades << "\n";
        std::cout << "Saved model: " << options.modelOut << "\n";
        std::cout << "\nThis is an educational model, not financial advice.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}


