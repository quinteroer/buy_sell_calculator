#include "filesystem_compat.hpp"
#include "market_data.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winhttp.h>
#endif

namespace buy_sell {
namespace {

std::string Trim(const std::string& value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return "";
    }
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

std::string ToUpper(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::toupper(c));
    });
    return value;
}

std::string ToLower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

std::string NormalizeSymbol(std::string symbol) {
    symbol = ToUpper(Trim(symbol));
    if (symbol.empty()) {
        throw std::runtime_error("Ticker symbol cannot be empty.");
    }
    for (char ch : symbol) {
        const bool allowed = std::isalnum(static_cast<unsigned char>(ch)) || ch == '.' || ch == '-';
        if (!allowed) {
            throw std::runtime_error("Ticker symbol contains unsupported characters: " + symbol);
        }
    }
    return symbol;
}

#ifdef _WIN32
std::wstring Utf8ToWide(const std::string& value) {
    if (value.empty()) {
        return L"";
    }
    const int size = MultiByteToWideChar(CP_UTF8, 0, value.c_str(), -1, nullptr, 0);
    if (size <= 0) {
        throw std::runtime_error("Unable to convert text to UTF-16.");
    }
    std::wstring wide(static_cast<std::size_t>(size), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, value.c_str(), -1, wide.data(), size);
    wide.resize(static_cast<std::size_t>(size - 1));
    return wide;
}

class WinHttpHandle {
public:
    explicit WinHttpHandle(HINTERNET handle = nullptr) : handle_(handle) {}
    ~WinHttpHandle() {
        if (handle_ != nullptr) {
            WinHttpCloseHandle(handle_);
        }
    }

    WinHttpHandle(const WinHttpHandle&) = delete;
    WinHttpHandle& operator=(const WinHttpHandle&) = delete;
    HINTERNET get() const { return handle_; }

private:
    HINTERNET handle_;
};

struct HttpResponse {
    DWORD statusCode = 0;
    std::string body;
};

class PersistentHttpsConnection {
public:
    explicit PersistentHttpsConnection(std::wstring host)
        : host_(std::move(host)),
          session_(WinHttpOpen(L"buy-sell-calculator/1.0",
                               WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
                               WINHTTP_NO_PROXY_NAME,
                               WINHTTP_NO_PROXY_BYPASS,
                               0)),
          connection_(session_.get() != nullptr
                          ? WinHttpConnect(session_.get(), host_.c_str(), INTERNET_DEFAULT_HTTPS_PORT, 0)
                          : nullptr) {
        if (!session_.get()) {
            throw std::runtime_error("Unable to initialize HTTP session.");
        }
        if (!connection_.get()) {
            throw std::runtime_error("Unable to connect to remote host.");
        }
    }

    const std::wstring& host() const { return host_; }
    HINTERNET connection() const { return connection_.get(); }

private:
    std::wstring host_;
    WinHttpHandle session_;
    WinHttpHandle connection_;
};

PersistentHttpsConnection& GetPersistentHttpsConnection(const std::wstring& host) {
    static std::vector<std::unique_ptr<PersistentHttpsConnection>> connections;
    const auto existing = std::find_if(connections.begin(), connections.end(),
                                       [&](const std::unique_ptr<PersistentHttpsConnection>& candidate) {
                                           return candidate->host() == host;
                                       });
    if (existing != connections.end()) {
        return *existing->get();
    }

    connections.push_back(std::unique_ptr<PersistentHttpsConnection>(new PersistentHttpsConnection(host)));
    return *connections.back();
}

std::wstring JoinHeadersWide(const std::vector<std::string>& headers) {
    if (headers.empty()) {
        return L"";
    }
    std::wstring joined;
    for (const auto& header : headers) {
        if (!joined.empty()) {
            joined += L"\r\n";
        }
        joined += Utf8ToWide(header);
    }
    return joined;
}

HttpResponse SendHttpsRequest(const std::wstring& host,
                              const std::wstring& path,
                              const std::wstring& method,
                              const std::vector<std::string>& headers,
                              const std::string& body) {
    PersistentHttpsConnection& connection = GetPersistentHttpsConnection(host);
    WinHttpHandle request(WinHttpOpenRequest(connection.connection(),
                                             method.c_str(),
                                             path.c_str(),
                                             nullptr,
                                             WINHTTP_NO_REFERER,
                                             WINHTTP_DEFAULT_ACCEPT_TYPES,
                                             WINHTTP_FLAG_SECURE));
    if (!request.get()) {
        throw std::runtime_error("Unable to create HTTP request.");
    }

    const std::wstring headerBlock = JoinHeadersWide(headers);
    LPCWSTR headerText = headerBlock.empty() ? WINHTTP_NO_ADDITIONAL_HEADERS : headerBlock.c_str();
    const DWORD headerLength = headerBlock.empty() ? 0 : static_cast<DWORD>(headerBlock.size());
    LPVOID requestBody = body.empty() ? WINHTTP_NO_REQUEST_DATA : const_cast<char*>(body.data());
    const DWORD bodyLength = static_cast<DWORD>(body.size());

    if (!WinHttpSendRequest(request.get(),
                            headerText,
                            headerLength,
                            requestBody,
                            bodyLength,
                            bodyLength,
                            0)) {
        throw std::runtime_error("Unable to send HTTP request.");
    }
    if (!WinHttpReceiveResponse(request.get(), nullptr)) {
        throw std::runtime_error("Unable to receive HTTP response.");
    }

    HttpResponse response;
    DWORD statusCodeSize = sizeof(response.statusCode);
    if (!WinHttpQueryHeaders(request.get(),
                             WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                             WINHTTP_HEADER_NAME_BY_INDEX,
                             &response.statusCode,
                             &statusCodeSize,
                             WINHTTP_NO_HEADER_INDEX)) {
        throw std::runtime_error("Unable to read HTTP status code.");
    }

    for (;;) {
        DWORD bytesAvailable = 0;
        if (!WinHttpQueryDataAvailable(request.get(), &bytesAvailable)) {
            throw std::runtime_error("Unable to query HTTP body size.");
        }
        if (bytesAvailable == 0) {
            break;
        }

        std::vector<char> buffer(bytesAvailable);
        DWORD bytesRead = 0;
        if (!WinHttpReadData(request.get(), buffer.data(), bytesAvailable, &bytesRead)) {
            throw std::runtime_error("Unable to read HTTP body.");
        }
        response.body.append(buffer.data(), buffer.data() + bytesRead);
    }

    return response;
}

std::size_t FindJsonValueStart(const std::string& json, const std::string& key) {
    const std::string needle = "\"" + key + "\"";
    const auto keyPos = json.find(needle);
    if (keyPos == std::string::npos) {
        throw std::runtime_error("Expected JSON field is missing: " + key);
    }
    const auto colonPos = json.find(':', keyPos + needle.size());
    if (colonPos == std::string::npos) {
        throw std::runtime_error("Malformed JSON field: " + key);
    }
    auto valuePos = colonPos + 1;
    while (valuePos < json.size() && std::isspace(static_cast<unsigned char>(json[valuePos]))) {
        ++valuePos;
    }
    if (valuePos >= json.size()) {
        throw std::runtime_error("JSON value is missing: " + key);
    }
    return valuePos;
}

std::string ExtractJsonString(const std::string& json, const std::string& key) {
    std::size_t position = FindJsonValueStart(json, key);
    if (json[position] != '"') {
        throw std::runtime_error("JSON field is not a string: " + key);
    }
    ++position;
    std::string value;
    while (position < json.size()) {
        const char ch = json[position++];
        if (ch == '\\') {
            if (position >= json.size()) {
                throw std::runtime_error("Malformed JSON escape sequence.");
            }
            value.push_back(json[position++]);
            continue;
        }
        if (ch == '"') {
            return value;
        }
        value.push_back(ch);
    }
    throw std::runtime_error("Unterminated JSON string value.");
}

double ExtractJsonNumber(const std::string& json, const std::string& key) {
    const std::size_t position = FindJsonValueStart(json, key);
    std::size_t end = position;
    while (end < json.size()) {
        const char ch = json[end];
        const bool numeric = std::isdigit(static_cast<unsigned char>(ch)) ||
                             ch == '.' || ch == '-' || ch == '+' || ch == 'e' || ch == 'E';
        if (!numeric) {
            break;
        }
        ++end;
    }
    if (end == position) {
        throw std::runtime_error("JSON field is not numeric: " + key);
    }
    return std::stod(json.substr(position, end - position));
}

std::string ExtractJsonObject(const std::string& json, const std::string& key) {
    std::size_t position = FindJsonValueStart(json, key);
    if (json[position] != '{') {
        throw std::runtime_error("JSON field is not an object: " + key);
    }

    std::size_t depth = 0;
    bool inString = false;
    for (std::size_t i = position; i < json.size(); ++i) {
        const char ch = json[i];
        if (ch == '"' && (i == position || json[i - 1] != '\\')) {
            inString = !inString;
        }
        if (inString) {
            continue;
        }
        if (ch == '{') {
            ++depth;
        } else if (ch == '}') {
            --depth;
            if (depth == 0) {
                return json.substr(position, i - position + 1);
            }
        }
    }
    throw std::runtime_error("Unterminated JSON object value.");
}

std::string ExtractJsonArray(const std::string& json, const std::string& key) {
    std::size_t position = FindJsonValueStart(json, key);
    if (json[position] != '[') {
        throw std::runtime_error("JSON field is not an array: " + key);
    }

    std::size_t depth = 0;
    bool inString = false;
    for (std::size_t i = position; i < json.size(); ++i) {
        const char ch = json[i];
        if (ch == '"' && (i == position || json[i - 1] != '\\')) {
            inString = !inString;
        }
        if (inString) {
            continue;
        }
        if (ch == '[') {
            ++depth;
        } else if (ch == ']') {
            --depth;
            if (depth == 0) {
                return json.substr(position, i - position + 1);
            }
        }
    }
    throw std::runtime_error("Unterminated JSON array value.");
}

bool TryExtractJsonString(const std::string& json, const std::string& key, std::string* value) {
    if (value == nullptr) {
        throw std::runtime_error("Output string pointer cannot be null.");
    }

    const std::string needle = "\"" + key + "\"";
    const auto keyPos = json.find(needle);
    if (keyPos == std::string::npos) {
        return false;
    }
    const auto colonPos = json.find(':', keyPos + needle.size());
    if (colonPos == std::string::npos) {
        throw std::runtime_error("Malformed JSON field: " + key);
    }
    auto valuePos = colonPos + 1;
    while (valuePos < json.size() && std::isspace(static_cast<unsigned char>(json[valuePos]))) {
        ++valuePos;
    }
    if (valuePos >= json.size()) {
        throw std::runtime_error("JSON value is missing: " + key);
    }
    if (json.compare(valuePos, 4, "null") == 0) {
        value->clear();
        return true;
    }
    *value = ExtractJsonString(json, key);
    return true;
}

std::vector<std::string> SplitTopLevelJsonObjects(const std::string& jsonArray) {
    if (jsonArray.size() < 2 || jsonArray.front() != '[' || jsonArray.back() != ']') {
        throw std::runtime_error("Expected a JSON array.");
    }

    std::vector<std::string> objects;
    bool inString = false;
    std::size_t depth = 0;
    std::size_t objectStart = std::string::npos;
    for (std::size_t i = 1; i + 1 < jsonArray.size(); ++i) {
        const char ch = jsonArray[i];
        if (ch == '"' && jsonArray[i - 1] != '\\') {
            inString = !inString;
        }
        if (inString) {
            continue;
        }
        if (ch == '{') {
            if (depth == 0) {
                objectStart = i;
            }
            ++depth;
        } else if (ch == '}') {
            if (depth == 0) {
                throw std::runtime_error("Malformed JSON array object.");
            }
            --depth;
            if (depth == 0 && objectStart != std::string::npos) {
                objects.push_back(jsonArray.substr(objectStart, i - objectStart + 1));
                objectStart = std::string::npos;
            }
        }
    }
    return objects;
}

std::string UrlEncode(const std::string& value) {
    static const char kHex[] = "0123456789ABCDEF";
    std::string encoded;
    encoded.reserve(value.size() * 3);
    for (unsigned char ch : value) {
        const bool unreserved = std::isalnum(ch) || ch == '-' || ch == '_' || ch == '.' || ch == '~';
        if (unreserved) {
            encoded.push_back(static_cast<char>(ch));
            continue;
        }
        encoded.push_back('%');
        encoded.push_back(kHex[(ch >> 4) & 0x0F]);
        encoded.push_back(kHex[ch & 0x0F]);
    }
    return encoded;
}

std::string MakeSafeFilenameComponent(std::string value) {
    for (char& ch : value) {
        const bool allowed = std::isalnum(static_cast<unsigned char>(ch)) || ch == '-' || ch == '_';
        if (!allowed) {
            ch = '_';
        }
    }
    return value;
}

std::string RequireIso8601Utc(const std::string& value, const std::string& fieldName) {
    const std::string trimmed = Trim(value);
    if (trimmed.empty()) {
        throw std::runtime_error(fieldName + " is required.");
    }
    const bool hasZulu = !trimmed.empty() && trimmed.back() == 'Z';
    const bool hasSeparator = trimmed.find('T') != std::string::npos;
    if (!hasZulu || !hasSeparator) {
        throw std::runtime_error(fieldName + " must be an ISO-8601 UTC timestamp like 2024-05-01T13:30:00Z.");
    }
    return trimmed;
}

std::string NormalizeAlpacaTimeframe(const std::string& timeframe) {
    const std::string trimmed = Trim(timeframe);
    if (trimmed.empty()) {
        throw std::runtime_error("Alpaca timeframe cannot be empty.");
    }
    for (char ch : trimmed) {
        if (!std::isalnum(static_cast<unsigned char>(ch))) {
            throw std::runtime_error("Alpaca timeframe contains unsupported characters.");
        }
    }
    return trimmed;
}

std::string NormalizeAlpacaFeed(const std::string& feed) {
    const std::string normalized = ToLower(Trim(feed));
    if (normalized != "iex" && normalized != "sip" && normalized != "otc") {
        throw std::runtime_error("Alpaca feed must be one of: iex, sip, otc.");
    }
    return normalized;
}

AlpacaBarsRequest NormalizeAlpacaBarsRequest(const AlpacaBarsRequest& request) {
    AlpacaBarsRequest normalizedRequest = request;
    normalizedRequest.symbol = NormalizeSymbol(request.symbol);
    normalizedRequest.timeframe = NormalizeAlpacaTimeframe(request.timeframe);
    normalizedRequest.startIso8601 = RequireIso8601Utc(request.startIso8601, "Alpaca start time");
    normalizedRequest.endIso8601 = RequireIso8601Utc(request.endIso8601, "Alpaca end time");
    normalizedRequest.feed = NormalizeAlpacaFeed(request.feed);
    if (normalizedRequest.pageLimit == 0 || normalizedRequest.pageLimit > 10000) {
        throw std::runtime_error("Alpaca page limit must be between 1 and 10000.");
    }
    if (Trim(normalizedRequest.downloadDirectory).empty()) {
        throw std::runtime_error("Alpaca download directory cannot be empty.");
    }
    return normalizedRequest;
}

std::string BuildAlpacaBarsPath(const AlpacaBarsRequest& request,
                                const std::string& normalizedSymbol,
                                const std::string& pageToken) {
    std::ostringstream path;
    path << "/v2/stocks/bars?symbols=" << UrlEncode(normalizedSymbol)
         << "&timeframe=" << UrlEncode(request.timeframe)
         << "&start=" << UrlEncode(request.startIso8601)
         << "&end=" << UrlEncode(request.endIso8601)
         << "&limit=" << request.pageLimit
         << "&adjustment=raw"
         << "&feed=" << UrlEncode(request.feed)
         << "&sort=asc";
    if (!pageToken.empty()) {
        path << "&page_token=" << UrlEncode(pageToken);
    }
    return path.str();
}

std::vector<std::string> BuildAlpacaAuthHeaders(const AlpacaCredentials& credentials) {
    if (Trim(credentials.keyId).empty() || Trim(credentials.secretKey).empty()) {
        throw std::runtime_error("Alpaca key ID and secret key are required.");
    }
    return {
        "accept: application/json",
        "APCA-API-KEY-ID: " + credentials.keyId,
        "APCA-API-SECRET-KEY: " + credentials.secretKey
    };
}

PriceBar ParseAlpacaBarObject(const std::string& barObject) {
    PriceBar bar;
    bar.date = ExtractJsonString(barObject, "t");
    bar.open = ExtractJsonNumber(barObject, "o");
    bar.high = ExtractJsonNumber(barObject, "h");
    bar.low = ExtractJsonNumber(barObject, "l");
    bar.close = ExtractJsonNumber(barObject, "c");
    bar.volume = ExtractJsonNumber(barObject, "v");
    if (!std::isfinite(bar.open) || !std::isfinite(bar.high) || !std::isfinite(bar.low) ||
        !std::isfinite(bar.close) || !std::isfinite(bar.volume)) {
        throw std::runtime_error("Alpaca bars response contained invalid numeric values.");
    }
    if (bar.low > bar.high || bar.open < bar.low || bar.open > bar.high ||
        bar.close < bar.low || bar.close > bar.high || bar.volume < 0.0) {
        throw std::runtime_error("Alpaca bars response contained invalid OHLCV values.");
    }
    return bar;
}

std::vector<PriceBar> FetchAlpacaBarsInternal(const AlpacaBarsRequest& normalizedRequest,
                                              const AlpacaCredentials& credentials) {
    std::vector<PriceBar> bars;
    std::string pageToken;
    for (;;) {
        const std::string path = BuildAlpacaBarsPath(normalizedRequest, normalizedRequest.symbol, pageToken);
        const std::vector<std::string> headers = BuildAlpacaAuthHeaders(credentials);
        const HttpResponse response = SendHttpsRequest(L"data.alpaca.markets",
                                                       Utf8ToWide(path),
                                                       L"GET",
                                                       headers,
                                                       "");
        if (response.statusCode != 200) {
            throw std::runtime_error("Alpaca bars request failed with HTTP status " + std::to_string(response.statusCode) + ".");
        }

        const std::string barsObject = ExtractJsonObject(response.body, "bars");
        const std::string symbolArray = ExtractJsonArray(barsObject, normalizedRequest.symbol);
        const auto barObjects = SplitTopLevelJsonObjects(symbolArray);
        for (const auto& barObject : barObjects) {
            bars.push_back(ParseAlpacaBarObject(barObject));
        }

        std::string nextPageToken;
        const bool hasNextPage = TryExtractJsonString(response.body, "next_page_token", &nextPageToken);
        if (!hasNextPage || nextPageToken.empty()) {
            break;
        }
        pageToken = nextPageToken;
    }

    if (bars.empty()) {
        throw std::runtime_error("Alpaca returned no historical bars for the requested range.");
    }
    return bars;
}
#endif

}  // namespace

std::string DownloadDailyHistoryCsvStooq(const std::string& symbol, const std::string& downloadDirectory) {
#ifndef _WIN32
    (void)symbol;
    (void)downloadDirectory;
    throw std::runtime_error("Downloading is only implemented for Windows builds in this project.");
#else
    const std::string normalized = NormalizeSymbol(symbol);
    std::string querySymbol = ToLower(normalized);
    if (querySymbol.find('.') == std::string::npos) {
        querySymbol += ".us";
    }

    const std::wstring path = Utf8ToWide("/q/d/l/?s=" + querySymbol + "&i=d");
    const HttpResponse response = SendHttpsRequest(L"stooq.com", path, L"GET", {}, "");
    if (response.statusCode != 200) {
        throw std::runtime_error("Data provider returned HTTP status " + std::to_string(response.statusCode) + ".");
    }

    const std::string trimmed = Trim(response.body);
    if (trimmed.rfind("Date,Open,High,Low,Close,Volume", 0) != 0) {
        throw std::runtime_error("Downloaded data is not in the expected CSV format. The symbol may be unavailable.");
    }

    const buy_sell_fs::path outputDir(downloadDirectory);
    buy_sell_fs::create_directories(outputDir);
    const buy_sell_fs::path outputPath = outputDir / (normalized + ".csv");

    std::ofstream output(outputPath, std::ios::trunc | std::ios::binary);
    if (!output) {
        throw std::runtime_error("Unable to write downloaded CSV file.");
    }
    output.write(trimmed.data(), static_cast<std::streamsize>(trimmed.size()));
    output << '\n';
    return outputPath.string();
#endif
}

AlpacaTrade FetchLatestAlpacaTrade(const std::string& symbol,
                                   const AlpacaCredentials& credentials,
                                   const std::string& feed) {
#ifndef _WIN32
    (void)symbol;
    (void)credentials;
    (void)feed;
    throw std::runtime_error("Alpaca integration is only implemented for Windows builds in this project.");
#else
    const std::string normalized = NormalizeSymbol(symbol);
    const std::string selectedFeed = ToLower(Trim(feed));
    if (selectedFeed.empty()) {
        throw std::runtime_error("Alpaca feed cannot be empty.");
    }

    const std::wstring path = Utf8ToWide("/v2/stocks/" + normalized + "/trades/latest?feed=" + selectedFeed);
    const std::vector<std::string> headers = BuildAlpacaAuthHeaders(credentials);
    const HttpResponse response = SendHttpsRequest(L"data.alpaca.markets", path, L"GET", headers, "");
    if (response.statusCode != 200) {
        throw std::runtime_error("Alpaca trade request failed with HTTP status " + std::to_string(response.statusCode) + ".");
    }

    const std::string tradeObject = ExtractJsonObject(response.body, "trade");
    AlpacaTrade trade;
    trade.timestamp = ExtractJsonString(tradeObject, "t");
    trade.price = ExtractJsonNumber(tradeObject, "p");
    trade.size = ExtractJsonNumber(tradeObject, "s");
    if (!std::isfinite(trade.price) || !std::isfinite(trade.size) || !(trade.price > 0.0) || !(trade.size >= 0.0)) {
        throw std::runtime_error("Alpaca trade response contained invalid numeric values.");
    }
    return trade;
#endif
}

std::vector<PriceBar> FetchAlpacaBars(const AlpacaBarsRequest& request,
                                      const AlpacaCredentials& credentials) {
#ifndef _WIN32
    (void)request;
    (void)credentials;
    throw std::runtime_error("Alpaca integration is only implemented for Windows builds in this project.");
#else
    const AlpacaBarsRequest normalizedRequest = NormalizeAlpacaBarsRequest(request);
    return FetchAlpacaBarsInternal(normalizedRequest, credentials);
#endif
}

std::string DownloadAlpacaBarsCsv(const AlpacaBarsRequest& request,
                                  const AlpacaCredentials& credentials) {
#ifndef _WIN32
    (void)request;
    (void)credentials;
    throw std::runtime_error("Alpaca integration is only implemented for Windows builds in this project.");
#else
    const AlpacaBarsRequest normalizedRequest = NormalizeAlpacaBarsRequest(request);
    const auto bars = FetchAlpacaBarsInternal(normalizedRequest, credentials);
    std::vector<std::string> csvLines;
    csvLines.push_back("Date,Open,High,Low,Close,Volume");
    for (const auto& bar : bars) {
        std::ostringstream line;
        line << bar.date << ','
             << bar.open << ','
             << bar.high << ','
             << bar.low << ','
             << bar.close << ','
             << bar.volume;
        csvLines.push_back(line.str());
    }

    const buy_sell_fs::path outputDir(normalizedRequest.downloadDirectory);
    buy_sell_fs::create_directories(outputDir);
    const std::string filename = normalizedRequest.symbol + "_" +
                                 MakeSafeFilenameComponent(normalizedRequest.timeframe) + "_" +
                                 MakeSafeFilenameComponent(normalizedRequest.startIso8601) + "_" +
                                 MakeSafeFilenameComponent(normalizedRequest.endIso8601) + ".csv";
    const buy_sell_fs::path outputPath = outputDir / filename;

    std::ofstream output(outputPath, std::ios::trunc | std::ios::binary);
    if (!output) {
        throw std::runtime_error("Unable to write Alpaca bars CSV file.");
    }
    for (const auto& line : csvLines) {
        output << line << '\n';
    }
    return outputPath.string();
#endif
}

}  // namespace buy_sell


