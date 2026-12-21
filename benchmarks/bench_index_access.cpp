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

    REGISTER_INDEX_ACCESS(std::int32_t)

    BENCHMARK(BM_IndexAccess_TypeErased)
        ->RangeMultiplier(10)
        ->Range(1000, 1000000)
        ->Unit(::benchmark::kNanosecond);
}
