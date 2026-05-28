#pragma once

#if defined(__has_include)
#if __has_include(<filesystem>)
#include <filesystem>
namespace buy_sell_fs = std::filesystem;
#elif __has_include(<experimental/filesystem>)
#include <experimental/filesystem>
namespace buy_sell_fs = std::experimental::filesystem;
#else
#error "A filesystem implementation is required."
#endif
#else
#include <filesystem>
namespace buy_sell_fs = std::filesystem;
#endif
