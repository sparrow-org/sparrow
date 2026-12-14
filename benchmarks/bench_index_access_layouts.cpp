// Copyright 2024 Man Group Operations Limited
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Coverage benchmark: one operator[] sweep per layout. Separate from
// bench_index_access.cpp so that translation unit stays small enough for GCC
// to inline the arrow_proxy accessors.

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <benchmark/benchmark.h>

#include "sparrow/array.hpp"
#include "sparrow/decimal_array.hpp"
#include "sparrow/dictionary_encoded_array.hpp"
#include "sparrow/fixed_width_binary_array.hpp"
#include "sparrow/list_array.hpp"
#include "sparrow/map_array.hpp"
#include "sparrow/primitive_array.hpp"
#include "sparrow/struct_array.hpp"
#include "sparrow/timestamp_array.hpp"
#include "sparrow/u8_buffer.hpp"
#include "sparrow/utils/nullable.hpp"
#include "sparrow/variable_size_binary_array.hpp"
#include "sparrow/variable_size_binary_view_array.hpp"

namespace sparrow::benchmark
{
    // Generic operator[] sweep over any layout
    template <class A, class Consume>
    static void bm_index_sweep(::benchmark::State& state, A make_array, Consume consume)
    {
        const auto n = static_cast<std::size_t>(state.range(0));
        auto array = make_array(n);

        for (auto _ : state)
        {
            std::size_t sum = 0;
            for (std::size_t i = 0; i < array.size(); ++i)
            {
                const auto element = array[i];
                if (element.has_value())
                {
                    sum += consume(element);
                }
            }
            ::benchmark::DoNotOptimize(sum);
        }

        state.SetItemsProcessed(static_cast<int64_t>(state.iterations() * n));
    }

    static void BM_IndexAccess_String(::benchmark::State& state)
    {
        bm_index_sweep(
            state,
            [](std::size_t n)
            {
                return string_array(std::vector<std::string>(n, "hi"), std::vector<bool>(n, true));
            },
            [](const auto& x) { return x.get().size(); }
        );
    }

    static void BM_IndexAccess_StringView(::benchmark::State& state)
    {
        bm_index_sweep(
            state,
            [](std::size_t n)
            {
                return string_view_array(std::vector<std::string>(n, "hi"), std::vector<bool>(n, true));
            },
            [](const auto& x) { return x.get().size(); }
        );
    }

    static void BM_IndexAccess_Bool(::benchmark::State& state)
    {
        bm_index_sweep(
            state,
            [](std::size_t n) { return primitive_array<bool>(std::vector<bool>(n, true)); },
            [](const auto&) { return std::size_t{0}; }
        );
    }

    static void BM_IndexAccess_FixedWidthBinary(::benchmark::State& state)
    {
        bm_index_sweep(
            state,
            [](std::size_t n)
            {
                return fixed_width_binary_array(
                    std::vector<std::array<std::byte, 8>>(n, std::array<std::byte, 8>{})
                );
            },
            [](const auto& x) { return x.get().size(); }
        );
    }

    static void BM_IndexAccess_List(::benchmark::State& state)
    {
        bm_index_sweep(
            state,
            [](std::size_t n)
            {
                std::vector<nullable<std::int16_t>> flat(3 * n, std::int16_t(1));
                std::vector<std::size_t> sizes(n, 3);
                return list_array(
                    array{primitive_array<std::int16_t>(flat)},
                    list_array::offset_from_sizes(sizes),
                    true
                );
            },
            [](const auto& x) { return x.get().size(); }
        );
    }

    static void BM_IndexAccess_Struct(::benchmark::State& state)
    {
        bm_index_sweep(
            state,
            [](std::size_t n)
            {
                std::vector<array> children;
                children.push_back(array(primitive_array<std::int32_t>(std::vector<std::int32_t>(n, 1))));
                children.push_back(array(primitive_array<float>(std::vector<float>(n, 2.f))));
                return struct_array(children, false);
            },
            [](const auto& x) { return x.get().size(); }
        );
    }

    static void BM_IndexAccess_Map(::benchmark::State& state)
    {
        bm_index_sweep(
            state,
            [](std::size_t n)
            {
                // Two entries per map: the offsets imply n * 2 flat keys/items.
                std::vector<std::string> keys_data;
                keys_data.reserve(2 * n);
                for (std::size_t i = 0; i < n; ++i)
                {
                    keys_data.emplace_back("a");
                    keys_data.emplace_back("b");
                }
                array keys{string_array(std::move(keys_data))};
                array items{primitive_array<std::int32_t>(std::vector<std::int32_t>(2 * n, 1))};
                auto offsets = map_array::offset_from_sizes(std::vector<std::size_t>(n, 2));
                return map_array(std::move(keys), std::move(items), std::move(offsets), true);
            },
            [](const auto& x) { return x.get().size(); }
        );
    }

    static void BM_IndexAccess_Decimal(::benchmark::State& state)
    {
        bm_index_sweep(
            state,
            [](std::size_t n)
            {
                return decimal_array<decimal<std::int64_t>>(std::vector<std::int64_t>(n, 1), 10, 2);
            },
            [](const auto&) { return std::size_t{0}; }
        );
    }

    static void BM_IndexAccess_Timestamp(::benchmark::State& state)
    {
        bm_index_sweep(
            state,
            [](std::size_t n)
            {
                const date::time_zone* tz = date::locate_zone("UTC");
                std::vector<nullable<timestamp_millisecond>> tv;
                tv.reserve(n);
                for (std::size_t i = 0; i < n; ++i)
                {
                    tv.emplace_back(
                        timestamp_millisecond(
                            tz,
                            date::sys_time<std::chrono::milliseconds>{
                                std::chrono::milliseconds{static_cast<std::int64_t>(i)}
                            }
                        ),
                        true
                    );
                }
                return timestamp_milliseconds_array(tz, tv);
            },
            [](const auto&) { return std::size_t{0}; }
        );
    }

    static void BM_IndexAccess_Dictionary(::benchmark::State& state)
    {
        bm_index_sweep(
            state,
            [](std::size_t n)
            {
                return dictionary_encoded_array<std::int32_t>(
                    u8_buffer<std::int32_t>(n, 0),
                    array(primitive_array<std::int32_t>(std::vector<std::int32_t>(n, 7))),
                    true
                );
            },
            [](const auto&) { return std::size_t{0}; }
        );
    }

#define REGISTER_LAYOUT_SWEEP(FUNC) \
    BENCHMARK(FUNC)->RangeMultiplier(10)->Range(1000, 1000000)->Unit(::benchmark::kNanosecond);

    REGISTER_LAYOUT_SWEEP(BM_IndexAccess_String)
    REGISTER_LAYOUT_SWEEP(BM_IndexAccess_StringView)
    REGISTER_LAYOUT_SWEEP(BM_IndexAccess_Bool)
    REGISTER_LAYOUT_SWEEP(BM_IndexAccess_FixedWidthBinary)
    REGISTER_LAYOUT_SWEEP(BM_IndexAccess_List)
    REGISTER_LAYOUT_SWEEP(BM_IndexAccess_Struct)
    REGISTER_LAYOUT_SWEEP(BM_IndexAccess_Map)
    REGISTER_LAYOUT_SWEEP(BM_IndexAccess_Decimal)
    REGISTER_LAYOUT_SWEEP(BM_IndexAccess_Timestamp)
    REGISTER_LAYOUT_SWEEP(BM_IndexAccess_Dictionary)
}
