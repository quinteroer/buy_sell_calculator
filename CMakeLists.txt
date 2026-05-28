cmake_minimum_required(VERSION 3.16)
project(buy_sell_calculator LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(ml_core ml_core.cpp)
target_include_directories(ml_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(buy_sell_calculator main.cpp market_data.cpp moving_average_strategy.cpp)
target_link_libraries(buy_sell_calculator PRIVATE ml_core)

add_executable(trainer trainer.cpp market_data.cpp)
target_link_libraries(trainer PRIVATE ml_core)

if(WIN32)
    target_link_libraries(buy_sell_calculator PRIVATE winhttp)
    target_link_libraries(trainer PRIVATE winhttp)
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9)
    target_link_libraries(ml_core PUBLIC stdc++fs)
endif()

if(MSVC)
    target_compile_options(ml_core PRIVATE /W4 /permissive-)
    target_compile_options(buy_sell_calculator PRIVATE /W4 /permissive-)
    target_compile_options(trainer PRIVATE /W4 /permissive-)
else()
    target_compile_options(ml_core PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(buy_sell_calculator PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(trainer PRIVATE -Wall -Wextra -Wpedantic)
endif()
