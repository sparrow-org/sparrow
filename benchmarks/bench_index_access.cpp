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

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <benchmark/benchmark.h>

#include "sparrow/array.hpp"
#include "sparrow/primitive_array.hpp"

#include "bench_index_access_primitive.hpp"

namespace sparrow::benchmark
{
    // Type-erased sweep, exposes the std::visit dispatch cost
    static void BM_IndexAccess_TypeErased(::benchmark::State& state)
    {
        const auto n = static_cast<std::size_t>(state.range(0));
        sparrow::array array(primitive_array<std::int32_t>(std::vector<std::int32_t>(n, 1)));
        const std::size_t length = n;

        for (auto _ : state)
        {
            std::size_t sum = 0;
            for (std::size_t i = 0; i < length; ++i)
            {
                const auto element = std::as_const(array)[i];
                sum += element.has_value() ? 1 : 0;
            }
            ::benchmark::DoNotOptimize(sum);
        }

        state.SetItemsProcessed(static_cast<int64_t>(state.iterations() * n));
    }

    static primitive_array<std::int32_t> make_checked_array(std::size_t n, std::uint32_t null_percent)
    {
        std::vector<std::int32_t> values(n);
        std::vector<bool> valid(n);
        std::uint32_t random = 42;
        for (std::size_t i = 0; i < n; ++i)
        {
            random = random * 1664525U + 1013904223U;
            values[i] = static_cast<std::int32_t>((random >> 16) % 2049U) - 1024;
            valid[i] = random % 100U >= null_percent;
        }
        return primitive_array<std::int32_t>(values, valid);
    }

    // Times sum_of(array) over a pseudo-random int32 array; range(1) is the null percentage.
    template <class Array = primitive_array<std::int32_t>, class SumOf>
    static void run_checked(::benchmark::State& state, SumOf sum_of)
    {
        const auto n = static_cast<std::size_t>(state.range(0));
        const Array array(make_checked_array(n, static_cast<std::uint32_t>(state.range(1))));
        for (auto _ : state)
        {
            ::benchmark::DoNotOptimize(sum_of(array));
        }
        state.SetItemsProcessed(static_cast<int64_t>(state.iterations() * n));
    }

    static void BM_CheckedAccess_Primitive(::benchmark::State& state)
    {
        run_checked(
            state,
            [](const auto& array)
            {
                std::int64_t sum = 0;
                for (std::size_t i = 0; i < array.size(); ++i)
                {
                    sum += array.has_value(i) ? array.value(i) : 0;
                }
                return sum;
            }
        );
    }

    static void BM_CheckedAccess_ValueView(::benchmark::State& state)
    {
        run_checked(
            state,
            [](const auto& array)
            {
                const auto values = array.values().begin();
                std::int64_t sum = 0;
                for (std::size_t i = 0; i < array.size(); ++i)
                {
                    sum += array.has_value(i) ? values[static_cast<std::ptrdiff_t>(i)] : 0;
                }
                return sum;
            }
        );
    }

    static void checked_args(::benchmark::Benchmark* b)
    {
        for (const std::int64_t nulls : {0, 10, 50, 100})
        {
            b->Args({32768, nulls});
        }
        b->Unit(::benchmark::kNanosecond);
    }

    BENCHMARK(BM_CheckedAccess_Primitive)->Apply(checked_args);
    BENCHMARK(BM_CheckedAccess_ValueView)->Apply(checked_args);

    REGISTER_INDEX_ACCESS(std::int32_t)

    BENCHMARK(BM_IndexAccess_TypeErased)
        ->RangeMultiplier(10)
        ->Range(1000, 1000000)
        ->Unit(::benchmark::kNanosecond);
}
