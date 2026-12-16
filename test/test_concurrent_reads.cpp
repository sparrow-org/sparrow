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

// Concurrent const reads must not race. These tests only detect races when built with
// -fsanitize=thread; without it they check that concurrent reads return the expected values.

#include <array>
#include <atomic>
#include <cstdint>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "sparrow/array.hpp"
#include "sparrow/decimal_array.hpp"
#include "sparrow/dictionary_encoded_array.hpp"
#include "sparrow/fixed_width_binary_array.hpp"
#include "sparrow/list_array.hpp"
#include "sparrow/map_array.hpp"
#include "sparrow/null_array.hpp"
#include "sparrow/primitive_array.hpp"
#include "sparrow/record_batch.hpp"
#include "sparrow/run_end_encoded_array.hpp"
#include "sparrow/struct_array.hpp"
#include "sparrow/union_array.hpp"
#include "sparrow/variable_size_binary_array.hpp"
#include "sparrow/variable_size_binary_view_array.hpp"

#include "doctest/doctest.h"

namespace sparrow
{
    namespace
    {
        template <class F>
        std::size_t count_concurrent_failures(F read_once)
        {
            std::atomic<std::size_t> failures{0};
            {
                std::vector<std::thread> readers;
                for (int t = 0; t < 4; ++t)
                {
                    readers.emplace_back(
                        [&]
                        {
                            for (int i = 0; i < 200; ++i)
                            {
                                if (!read_once())
                                {
                                    ++failures;
                                }
                            }
                        }
                    );
                }
                for (auto& reader : readers)
                {
                    reader.join();
                }
            }
            return failures.load();
        }

        // Reads the whole array through const access, by index and by iteration.
        template <class A>
        void check_concurrent_const_reads(const A& arr)
        {
            REQUIRE_GT(arr.size(), 0);
            const std::vector<typename A::const_reference> expected(arr.begin(), arr.end());
            const auto failures = count_concurrent_failures(
                [&]
                {
                    bool ok = true;
                    for (std::size_t i = 0; i < arr.size(); ++i)
                    {
                        ok = ok && arr[i] == expected[i];
                    }
                    std::size_t i = 0;
                    for (const auto& value : arr)
                    {
                        ok = ok && value == expected[i++];
                    }
                    return ok && i == expected.size();
                }
            );
            CHECK_EQ(failures, 0);
        }

        // Reads one mutable element proxy, shared by all threads, through its const API.
        template <class A>
        void check_concurrent_reference_reads(A& arr, std::size_t index)
        {
            const typename A::const_reference expected = std::as_const(arr)[index];
            const auto shared = arr[index];
            const auto failures = count_concurrent_failures(
                [&]
                {
                    if constexpr (requires { shared.get(); })
                    {
                        return shared.has_value() == expected.has_value()
                               && (!expected.has_value() || shared.get() == expected.get());
                    }
                    else
                    {
                        return static_cast<typename A::const_reference>(shared) == expected;
                    }
                }
            );
            CHECK_EQ(failures, 0);
        }

        template <class A>
        void check_concurrent_reads(A arr, std::size_t index)
        {
            SUBCASE("const array")
            {
                check_concurrent_const_reads(arr);
            }
            SUBCASE("type-erased array")
            {
                const array erased{A(arr)};
                const auto failures = count_concurrent_failures(
                    [&]
                    {
                        // view() builds a proxy over the shared Arrow structures: it must not write them.
                        const array view = erased.view();
                        bool ok = erased.size() == arr.size() && view.size() == arr.size();
                        for (std::size_t i = 0; i < erased.size(); ++i)
                        {
                            ok = ok && erased[i].has_value() == std::as_const(arr)[i].has_value()
                                 && view[i].has_value() == erased[i].has_value();
                        }
                        return ok;
                    }
                );
                CHECK_EQ(failures, 0);
            }
            if constexpr (
                requires { arr[std::size_t{}].get() == std::as_const(arr)[std::size_t{}].get(); }
                || requires {
                       static_cast<typename A::const_reference>(arr[std::size_t{}])
                           == std::as_const(arr)[std::size_t{}];
                   }
            )
            {
                SUBCASE("shared mutable reference")
                {
                    check_concurrent_reference_reads(arr, index);
                }
            }
        }

        primitive_array<std::int32_t> make_int32_array()
        {
            return primitive_array<std::int32_t>(
                std::vector<nullable<std::int32_t>>{{1}, {2, false}, {3}, {4}, {5, false}}
            );
        }

        string_array make_string_array()
        {
            return string_array(std::vector<std::string>{"a", "bb", "ccc", "dddd"}, std::vector<std::size_t>{1});
        }
    }

    TEST_SUITE("concurrent_reads")
    {
        TEST_CASE("record_batch concurrent first lookups after appending columns")
        {
            array borrowed(make_int32_array());
            record_batch batch;
            batch.add_column("owned", array(make_int32_array()));
            REQUIRE(batch.contains_column("owned"));
            batch.add_column_reference("borrowed", borrowed);
            batch.add_column("last", array(make_int32_array()));

            const auto& shared = batch;
            const auto failures = count_concurrent_failures(
                [&]
                {
                    return shared.contains_column("last") && !shared.contains_column("missing")
                           && &shared.get_column("owned") == &shared.get_column(0)
                           && &shared.get_column("borrowed") == &borrowed
                           && &shared.get_column("last") == &shared.get_column(2);
                }
            );
            CHECK_EQ(failures, 0);
        }

        TEST_CASE("primitive_array<int32_t>")
        {
            check_concurrent_reads(make_int32_array(), 0);
        }

        TEST_CASE("primitive_array<bool>")
        {
            check_concurrent_reads(
                primitive_array<bool>(std::vector<nullable<bool>>{{true}, {false, false}, {false}, {true}}),
                0
            );
        }

        TEST_CASE("string_array")
        {
            check_concurrent_reads(make_string_array(), 0);
        }

        TEST_CASE("string_view_array")
        {
            check_concurrent_reads(
                string_view_array(
                    std::vector<std::string>{"short", "a string longer than twelve bytes", "x"},
                    std::vector<std::size_t>{2}
                ),
                1
            );
        }

        TEST_CASE("fixed_width_binary_array")
        {
            check_concurrent_reads(
                fixed_width_binary_array(
                    std::vector<std::array<byte_t, 2>>{
                        {byte_t{1}, byte_t{2}},
                        {byte_t{3}, byte_t{4}},
                        {byte_t{5}, byte_t{6}}
                    },
                    std::vector<std::size_t>{1}
                ),
                0
            );
        }

        TEST_CASE("decimal_array")
        {
            check_concurrent_reads(
                decimal_array<decimal<std::int32_t>>(
                    std::vector<std::int32_t>{10, 20, 33, 111},
                    std::vector<bool>{true, true, false, true},
                    std::size_t{2},
                    4
                ),
                0
            );
        }

        TEST_CASE("null_array")
        {
            check_concurrent_reads(null_array(4), 0);
        }

        TEST_CASE("list_array")
        {
            check_concurrent_reads(
                list_array(
                    array(make_int32_array()),
                    list_array::offset_from_sizes(std::vector<std::size_t>{2, 0, 3}),
                    std::vector<std::size_t>{1}
                ),
                0
            );
        }

        TEST_CASE("list_view_array")
        {
            check_concurrent_reads(
                list_view_array(
                    array(make_int32_array()),
                    list_view_array::offset_buffer_type{std::vector<std::int32_t>{0, 2, 1}},
                    list_view_array::size_buffer_type{std::vector<std::int32_t>{2, 1, 3}},
                    std::vector<std::size_t>{1}
                ),
                0
            );
        }

        TEST_CASE("fixed_sized_list_array")
        {
            check_concurrent_reads(
                fixed_sized_list_array(std::uint64_t{1}, array(make_int32_array()), std::vector<std::size_t>{1}),
                0
            );
        }

        TEST_CASE("struct_array")
        {
            check_concurrent_reads(
                struct_array(
                    std::vector<array>{array(make_int32_array().slice(0, 4)), array(make_string_array())},
                    std::vector<bool>{true, false, true, true},
                    "name"
                ),
                0
            );
        }

        TEST_CASE("map_array")
        {
            check_concurrent_reads(
                map_array(
                    array(string_array(std::vector<std::string>{"a", "b", "a", "c"})),
                    array(make_int32_array().slice(0, 4)),
                    map_array::offset_from_sizes(std::vector<std::size_t>{2, 0, 2}),
                    std::vector<std::size_t>{1}
                ),
                0
            );
        }

        TEST_CASE("dictionary_encoded_array")
        {
            check_concurrent_reads(
                dictionary_encoded_array<std::uint32_t>(
                    dictionary_encoded_array<std::uint32_t>::keys_buffer_type{0, 1, 2, 1, 0},
                    array(make_string_array().slice(0, 3)),
                    std::vector<std::size_t>{3}
                ),
                0
            );
        }

        TEST_CASE("run_end_encoded_array")
        {
            check_concurrent_reads(
                run_end_encoded_array(
                    array(primitive_array<std::int32_t>(std::vector<std::int32_t>{2, 3, 6})),
                    array(make_int32_array().slice(0, 3))
                ),
                0
            );
        }

        TEST_CASE("sparse_union_array")
        {
            check_concurrent_reads(
                sparse_union_array(
                    std::vector<array>{
                        array(make_int32_array().slice(0, 3)),
                        array(make_string_array().slice(0, 3))
                    },
                    sparse_union_array::type_id_buffer_type{std::vector<std::uint8_t>{0, 1, 1}}
                ),
                0
            );
        }

        TEST_CASE("dense_union_array")
        {
            check_concurrent_reads(
                dense_union_array(
                    std::vector<array>{array(make_int32_array()), array(make_string_array())},
                    dense_union_array::type_id_buffer_type{std::vector<std::uint8_t>{0, 1, 1}},
                    dense_union_array::offset_buffer_type{std::vector<std::uint32_t>{0, 0, 2}}
                ),
                0
            );
        }
    }
}
