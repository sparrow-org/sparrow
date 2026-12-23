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

#pragma once

// Sweeps shared by bench_index_access*.cpp. Each translation unit registers at
// most a couple of element types on purpose: GCC decides whether to inline the
// accessor chain reached from operator[] per translation unit, and a unit that
// instantiates too many sweeps stops inlining them, which would make these
// benchmarks measure a configuration no caller has.

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

#include <benchmark/benchmark.h>

#include "sparrow/primitive_array.hpp"

namespace sparrow::benchmark
{
    // Per-element sweep through operator[]
    template <typename T>
    static void BM_IndexAccess_Primitive(::benchmark::State& state)
    {
        const auto n = static_cast<std::size_t>(state.range(0));
        const std::vector<T> data(n, T{});
        primitive_array<T> array(data);
        const std::size_t length = n;

        for (auto _ : state)
        {
            T sum{};
            for (std::size_t i = 0; i < length; ++i)
            {
                const auto element = array[i];
                if (element.has_value())
                {
                    if constexpr (!std::is_same_v<T, bool>)
                    {
                        sum += element.get();
                    }
                }
            }
            ::benchmark::DoNotOptimize(sum);
        }

        state.SetItemsProcessed(static_cast<int64_t>(state.iterations() * n));
    }

    // Same accumulation through the iterator path
    template <typename T>
    static void BM_IteratorAccess_Primitive(::benchmark::State& state)
    {
        const auto n = static_cast<std::size_t>(state.range(0));
        const std::vector<T> data(n, T{});
        primitive_array<T> array(data);

        for (auto _ : state)
        {
            T sum{};
            for (auto v : array)
            {
                if (v.has_value())
                {
                    if constexpr (!std::is_same_v<T, bool>)
                    {
                        sum += v.get();
                    }
                }
            }
            ::benchmark::DoNotOptimize(sum);
        }

        state.SetItemsProcessed(static_cast<int64_t>(state.iterations() * n));
    }

    // Bitmap path only, no value extraction
    template <typename T>
    static void BM_HasValueOnly_Primitive(::benchmark::State& state)
    {
        const auto n = static_cast<std::size_t>(state.range(0));
        const std::vector<T> data(n, T{});
        primitive_array<T> array(data);
        const std::size_t length = n;

        for (auto _ : state)
        {
            std::size_t sum = 0;
            for (std::size_t i = 0; i < length; ++i)
            {
                const auto element = array[i];
                sum += element.has_value() ? 1 : 0;
            }
            ::benchmark::DoNotOptimize(sum);
        }

        state.SetItemsProcessed(static_cast<int64_t>(state.iterations() * n));
    }

    // Value path only, no validity check
    template <typename T>
    static void BM_GetOnly_Primitive(::benchmark::State& state)
    {
        const auto n = static_cast<std::size_t>(state.range(0));
        const std::vector<T> data(n, T{});
        primitive_array<T> array(data);
        const std::size_t length = n;

        for (auto _ : state)
        {
            T sum{};
            for (std::size_t i = 0; i < length; ++i)
            {
                const auto element = array[i];
                sum += element.get();
            }
            ::benchmark::DoNotOptimize(sum);
        }

        state.SetItemsProcessed(static_cast<int64_t>(state.iterations() * n));
    }

    // Direct value/has_value accessors: no nullable proxy is built per element.
    template <typename T>
    static void BM_ValueAccessor_Primitive(::benchmark::State& state)
    {
        const auto n = static_cast<std::size_t>(state.range(0));
        const std::vector<T> data(n, T{});
        primitive_array<T> array(data);
        const std::size_t length = n;

        for (auto _ : state)
        {
            T sum{};
            for (std::size_t i = 0; i < length; ++i)
            {
                if constexpr (std::is_same_v<T, bool>)
                {
                    sum += array.has_value(i) ? array.value(i) : false;
                }
                else
                {
                    sum += array.has_value(i) ? array.value(i) : T{};
                }
            }
            ::benchmark::DoNotOptimize(sum);
        }

        state.SetItemsProcessed(static_cast<int64_t>(state.iterations() * n));
    }
}

#define REGISTER_INDEX_ACCESS(TYPE)                       \
    BENCHMARK_TEMPLATE(BM_IndexAccess_Primitive, TYPE)    \
        ->RangeMultiplier(10)                             \
        ->Range(1000, 1000000)                            \
        ->Unit(::benchmark::kNanosecond);                 \
    BENCHMARK_TEMPLATE(BM_IteratorAccess_Primitive, TYPE) \
        ->RangeMultiplier(10)                             \
        ->Range(1000, 1000000)                            \
        ->Unit(::benchmark::kNanosecond);                 \
    BENCHMARK_TEMPLATE(BM_HasValueOnly_Primitive, TYPE)   \
        ->RangeMultiplier(10)                             \
        ->Range(1000, 1000000)                            \
        ->Unit(::benchmark::kNanosecond);                 \
    BENCHMARK_TEMPLATE(BM_GetOnly_Primitive, TYPE)        \
        ->RangeMultiplier(10)                             \
        ->Range(1000, 1000000)                            \
        ->Unit(::benchmark::kNanosecond);                 \
    BENCHMARK_TEMPLATE(BM_ValueAccessor_Primitive, TYPE)  \
        ->RangeMultiplier(10)                             \
        ->Range(1000, 1000000)                            \
        ->Unit(::benchmark::kNanosecond);
