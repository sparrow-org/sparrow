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

// Benchmarks for the variable-size, nested and type-erased layouts, and for
// the exchange of arrays through the Arrow C data interface.

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <benchmark/benchmark.h>

#include "sparrow/array.hpp"
#include "sparrow/list_array.hpp"
#include "sparrow/primitive_array.hpp"
#include "sparrow/record_batch.hpp"
#include "sparrow/struct_array.hpp"
#include "sparrow/variable_size_binary_array.hpp"

namespace sparrow::benchmark
{
    namespace
    {
        // Strings of 0 to 15 characters, so that both short and long values
        // are stored in the data buffer.
        std::vector<std::string> generate_strings(std::size_t size)
        {
            std::vector<std::string> data;
            data.reserve(size);
            for (std::size_t i = 0; i < size; ++i)
            {
                data.emplace_back(i % 16, static_cast<char>('a' + (i % 26)));
            }
            return data;
        }

        std::vector<std::int32_t> generate_ints(std::size_t size)
        {
            std::vector<std::int32_t> data(size);
            for (std::size_t i = 0; i < size; ++i)
            {
                data[i] = static_cast<std::int32_t>(i);
            }
            return data;
        }

        // A list array of `size` lists of 0 to 7 int32 elements.
        list_array make_list_array(std::size_t size)
        {
            std::vector<std::size_t> sizes(size);
            std::size_t flat_size = 0;
            for (std::size_t i = 0; i < size; ++i)
            {
                sizes[i] = i % 8;
                flat_size += sizes[i];
            }
            primitive_array<std::int32_t> flat(generate_ints(flat_size));
            return list_array(array(std::move(flat)), list_array::offset_from_sizes(sizes), true);
        }

        // A table with an int32, a double and a string column.
        record_batch make_record_batch(std::size_t size)
        {
            std::vector<double> doubles(size);
            for (std::size_t i = 0; i < size; ++i)
            {
                doubles[i] = static_cast<double>(i) * 0.5;
            }
            std::vector<array> columns;
            columns.emplace_back(primitive_array<std::int32_t>(generate_ints(size)));
            columns.emplace_back(primitive_array<double>(doubles));
            columns.emplace_back(string_array(generate_strings(size)));
            return record_batch(std::vector<std::string>{"id", "value", "label"}, std::move(columns));
        }
    }

    // string_array

    static void BM_StringArray_Construct(::benchmark::State& state)
    {
        const auto size = static_cast<std::size_t>(state.range(0));
        const auto data = generate_strings(size);

        for (auto _ : state)
        {
            string_array arr(data);
            ::benchmark::DoNotOptimize(arr);
            ::benchmark::ClobberMemory();
        }

        state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) * state.range(0));
    }

    static void BM_StringArray_Iterate(::benchmark::State& state)
    {
        const auto size = static_cast<std::size_t>(state.range(0));
        const string_array arr(generate_strings(size));

        for (auto _ : state)
        {
            std::size_t total = 0;
            for (const auto& value : arr)
            {
                if (value.has_value())
                {
                    total += value.value().size();
                }
            }
            ::benchmark::DoNotOptimize(total);
        }

        state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) * state.range(0));
    }

    static void BM_StringArray_RandomAccess(::benchmark::State& state)
    {
        const auto size = static_cast<std::size_t>(state.range(0));
        const string_array arr(generate_strings(size));

        for (auto _ : state)
        {
            std::size_t total = 0;
            // 7919 is prime, so the stride visits every element in a
            // non-sequential order.
            for (std::size_t i = 0, idx = 0; i < size; ++i, idx = (idx + 7919) % size)
            {
                total += arr[idx].get().size();
            }
            ::benchmark::DoNotOptimize(total);
        }

        state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) * state.range(0));
    }

    // list_array

    static void BM_ListArray_Construct(::benchmark::State& state)
    {
        const auto size = static_cast<std::size_t>(state.range(0));

        for (auto _ : state)
        {
            auto arr = make_list_array(size);
            ::benchmark::DoNotOptimize(arr);
            ::benchmark::ClobberMemory();
        }

        state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) * state.range(0));
    }

    static void BM_ListArray_Iterate(::benchmark::State& state)
    {
        const auto size = static_cast<std::size_t>(state.range(0));
        const auto arr = make_list_array(size);

        for (auto _ : state)
        {
            std::size_t total = 0;
            for (const auto& value : arr)
            {
                if (value.has_value())
                {
                    total += value.value().size();
                }
            }
            ::benchmark::DoNotOptimize(total);
        }

        state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) * state.range(0));
    }

    // Type-erased array

    static void BM_Array_FromPrimitiveArray(::benchmark::State& state)
    {
        const auto size = static_cast<std::size_t>(state.range(0));
        const auto data = generate_ints(size);

        for (auto _ : state)
        {
            array arr{primitive_array<std::int32_t>(data)};
            ::benchmark::DoNotOptimize(arr);
            ::benchmark::ClobberMemory();
        }

        state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) * state.range(0));
    }

    static void BM_Array_ElementAccess(::benchmark::State& state)
    {
        const auto size = static_cast<std::size_t>(state.range(0));
        const array arr{primitive_array<std::int32_t>(generate_ints(size))};

        for (auto _ : state)
        {
            std::int64_t total = 0;
            for (std::size_t i = 0; i < size; ++i)
            {
                std::visit(
                    [&total](const auto& value)
                    {
                        using value_type = std::decay_t<decltype(value)>;
                        if constexpr (std::is_same_v<value_type, nullable<const std::int32_t&>>)
                        {
                            if (value.has_value())
                            {
                                total += value.value();
                            }
                        }
                    },
                    arr[i]
                );
            }
            ::benchmark::DoNotOptimize(total);
        }

        state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) * state.range(0));
    }

    static void BM_Array_VisitAndIterate(::benchmark::State& state)
    {
        const auto size = static_cast<std::size_t>(state.range(0));
        const array arr{primitive_array<std::int32_t>(generate_ints(size))};

        for (auto _ : state)
        {
            std::int64_t total = arr.visit(
                [](const auto& typed) -> std::int64_t
                {
                    using typed_type = std::decay_t<decltype(typed)>;
                    std::int64_t sum = 0;
                    if constexpr (std::is_same_v<typed_type, primitive_array<std::int32_t>>)
                    {
                        for (const auto& value : typed)
                        {
                            if (value.has_value())
                            {
                                sum += value.value();
                            }
                        }
                    }
                    return sum;
                }
            );
            ::benchmark::DoNotOptimize(total);
        }

        state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) * state.range(0));
    }

    // Arrow C data interface

    static void BM_CInterface_ExportImportPrimitive(::benchmark::State& state)
    {
        const auto size = static_cast<std::size_t>(state.range(0));
        const auto data = generate_ints(size);

        for (auto _ : state)
        {
            state.PauseTiming();
            array source{primitive_array<std::int32_t>(data)};
            state.ResumeTiming();

            auto [c_array, c_schema] = extract_arrow_structures(std::move(source));
            array imported(std::move(c_array), std::move(c_schema));
            ::benchmark::DoNotOptimize(imported);
            ::benchmark::ClobberMemory();

            state.PauseTiming();
            imported = array();
            state.ResumeTiming();
        }

        state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) * state.range(0));
    }

    static void BM_CInterface_ImportViewAndRead(::benchmark::State& state)
    {
        const auto size = static_cast<std::size_t>(state.range(0));
        string_array source(generate_strings(size));
        auto [c_array, c_schema] = get_arrow_structures(source);

        for (auto _ : state)
        {
            // Non-owning import, as done by a consumer of an external
            // producer's ArrowArray and ArrowSchema.
            const array view(c_array, c_schema);
            std::size_t total = view.visit(
                [](const auto& typed) -> std::size_t
                {
                    using typed_type = std::decay_t<decltype(typed)>;
                    std::size_t sum = 0;
                    if constexpr (std::is_same_v<typed_type, string_array>)
                    {
                        for (const auto& value : typed)
                        {
                            sum += value.get().size();
                        }
                    }
                    return sum;
                }
            );
            ::benchmark::DoNotOptimize(total);
        }

        state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) * state.range(0));
    }

    // record_batch

    static void BM_RecordBatch_Construct(::benchmark::State& state)
    {
        const auto size = static_cast<std::size_t>(state.range(0));

        for (auto _ : state)
        {
            auto batch = make_record_batch(size);
            ::benchmark::DoNotOptimize(batch);
            ::benchmark::ClobberMemory();
        }

        state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) * state.range(0));
    }

    static void BM_RecordBatch_ExportImport(::benchmark::State& state)
    {
        const auto size = static_cast<std::size_t>(state.range(0));

        for (auto _ : state)
        {
            state.PauseTiming();
            auto batch = make_record_batch(size);
            state.ResumeTiming();

            auto [c_array, c_schema] = extract_arrow_structures(std::move(batch));
            record_batch imported(std::move(c_array), std::move(c_schema));
            ::benchmark::DoNotOptimize(imported);
            ::benchmark::ClobberMemory();

            state.PauseTiming();
            imported = record_batch();
            state.ResumeTiming();
        }

        state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) * state.range(0));
    }

    BENCHMARK(BM_StringArray_Construct)->RangeMultiplier(10)->Range(1000, 100000);
    BENCHMARK(BM_StringArray_Iterate)->RangeMultiplier(10)->Range(1000, 100000);
    BENCHMARK(BM_StringArray_RandomAccess)->RangeMultiplier(10)->Range(1000, 100000);
    BENCHMARK(BM_ListArray_Construct)->RangeMultiplier(10)->Range(1000, 100000);
    BENCHMARK(BM_ListArray_Iterate)->RangeMultiplier(10)->Range(1000, 100000);
    BENCHMARK(BM_Array_FromPrimitiveArray)->RangeMultiplier(10)->Range(1000, 100000);
    BENCHMARK(BM_Array_ElementAccess)->RangeMultiplier(10)->Range(1000, 100000);
    BENCHMARK(BM_Array_VisitAndIterate)->RangeMultiplier(10)->Range(1000, 100000);
    BENCHMARK(BM_CInterface_ExportImportPrimitive)->RangeMultiplier(10)->Range(1000, 100000);
    BENCHMARK(BM_CInterface_ImportViewAndRead)->RangeMultiplier(10)->Range(1000, 100000);
    BENCHMARK(BM_RecordBatch_Construct)->Arg(1000)->Arg(100000);
    BENCHMARK(BM_RecordBatch_ExportImport)->Arg(1000)->Arg(100000);
}
