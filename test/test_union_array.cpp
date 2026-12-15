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

#include <numeric>
#include <optional>

#include "sparrow/array.hpp"
#include "sparrow/decimal_array.hpp"
#include "sparrow/layout/array_registry.hpp"
#include "sparrow/list_array.hpp"
#include "sparrow/primitive_array.hpp"
#include "sparrow/timestamp_array.hpp"
#include "sparrow/struct_array.hpp"
#include "sparrow/union_array.hpp"
#include "sparrow/utils/nullable.hpp"
#include "sparrow/variable_size_binary_array.hpp"

#include "../test/external_array_data_creation.hpp"
#include "doctest/doctest.h"
#include "test_utils.hpp"

namespace sparrow
{

    namespace test
    {
        arrow_proxy
        make_sparse_union_proxy(const std::string& format_string, std::size_t n, bool altered = false)
        {
            std::vector<ArrowArray> children_arrays(2);
            std::vector<ArrowSchema> children_schemas(2);

            test::fill_schema_and_array<float32_t>(children_schemas[0], children_arrays[0], n, 0 /*offset*/, {});
            children_schemas[0].name = "item 0";

            test::fill_schema_and_array<std::uint16_t>(children_schemas[1], children_arrays[1], n, 0 /*offset*/, {});
            children_schemas[1].name = "item 1";

            ArrowArray arr{};
            ArrowSchema schema{};

            std::vector<std::uint8_t> type_ids =
                {std::uint8_t(3), std::uint8_t(4), std::uint8_t(3), std::uint8_t(4)};
            if (altered)
            {
                type_ids[0] = std::uint8_t(4);
            }

            test::fill_schema_and_array_for_sparse_union(
                schema,
                arr,
                std::move(children_schemas),
                std::move(children_arrays),
                type_ids,
                format_string
            );

            return arrow_proxy(std::move(arr), std::move(schema));
        }

        arrow_proxy
        make_dense_union_proxy(const std::string& format_string, std::size_t n_c, bool altered = false)
        {
            std::vector<ArrowArray> children_arrays(2);
            std::vector<ArrowSchema> children_schemas(2);

            test::fill_schema_and_array<float32_t>(children_schemas[0], children_arrays[0], n_c, 0 /*offset*/, {});
            children_schemas[0].name = "item 0";

            test::fill_schema_and_array<std::uint16_t>(
                children_schemas[1],
                children_arrays[1],
                n_c,
                0 /*offset*/,
                {}
            );
            children_schemas[1].name = "item 1";

            ArrowArray arr{};
            ArrowSchema schema{};

            std::vector<std::uint8_t> type_ids =
                {std::uint8_t(3), std::uint8_t(4), std::uint8_t(3), std::uint8_t(4)};
            if (altered)
            {
                type_ids[0] = std::uint8_t(4);
            }
            std::vector<std::int32_t> offsets = {0, 0, 1, 1};

            test::fill_schema_and_array_for_dense_union(
                schema,
                arr,
                std::move(children_schemas),
                std::move(children_arrays),
                type_ids,
                offsets,
                format_string
            );

            return arrow_proxy(std::move(arr), std::move(schema));
        }
    }

    TEST_SUITE("sparse_union")
    {
        static_assert(is_sparse_union_array_v<sparse_union_array>);
        static_assert(!is_dense_union_array_v<sparse_union_array>);

        TEST_CASE("constructor")
        {
            // the child arrays
            primitive_array<std::int16_t> arr1({{std::int16_t(2), std::int16_t(5), std::size_t(9)}});
            primitive_array<std::int32_t> arr2(
                std::vector<std::int32_t>{std::int32_t(3), std::int32_t(4), std::size_t(5)},
                std::vector<std::size_t>{1}  // INDEX 1 IS MISSING
            );

            // detyped arrays
            std::vector<array> children = {array(std::move(arr1)), array(std::move(arr2))};


            SUBCASE("with mapping")
            {
                // type ids
                sparse_union_array::type_id_buffer_type type_ids{
                    {std::uint8_t(2), std::uint8_t(3), std::uint8_t(3)}
                };

                // mapping
                std::vector<std::size_t> type_mapping{2, 3};

                // the array
                sparse_union_array arr(
                    std::move(children),
                    std::move(type_ids),
                    std::make_optional(std::move(type_mapping))
                );

                // check the size
                REQUIRE_EQ(arr.size(), 3);

                // check elements have values
                CHECK(arr[0].has_value());
                CHECK(!arr[1].has_value());
                CHECK(arr[2].has_value());

                CHECK_NULLABLE_VARIANT_EQ(arr[0], std::int16_t(2));
                CHECK_NULLABLE_VARIANT_EQ(arr[2], std::int32_t(5));
            }
            SUBCASE("without mapping")
            {
                // type ids
                sparse_union_array::type_id_buffer_type type_ids{
                    {std::uint8_t(0), std::uint8_t(1), std::uint8_t(1)}
                };

                // the array
                sparse_union_array arr(std::move(children), std::move(type_ids));

                // check the size
                REQUIRE_EQ(arr.size(), 3);

                // check elements have values
                CHECK(arr[0].has_value());
                CHECK(!arr[1].has_value());
                CHECK(arr[2].has_value());

                CHECK_NULLABLE_VARIANT_EQ(arr[0], std::int16_t(2));
                CHECK_NULLABLE_VARIANT_EQ(arr[2], std::int32_t(5));
            }
        }

        TEST_CASE("basics")
        {
            const std::string format_string = "+us:3,4";
            const std::size_t n = 4;


            auto proxy = test::make_sparse_union_proxy(format_string, n);
            sparse_union_array uarr(std::move(proxy));

            REQUIRE(uarr.size() == n);

            SUBCASE("copy")
            {
#ifdef SPARROW_TRACK_COPIES
                copy_tracker::reset(copy_tracker::key<sparse_union_array>());
#endif
                sparse_union_array uarr2(uarr);
                CHECK_EQ(uarr2, uarr);
#ifdef SPARROW_TRACK_COPIES
                CHECK_EQ(copy_tracker::count(copy_tracker::key<sparse_union_array>()), 1);
#endif

                sparse_union_array uarr3(test::make_sparse_union_proxy(format_string, n, true));
                CHECK_NE(uarr3, uarr);
                uarr3 = uarr;
                CHECK_EQ(uarr3, uarr);
            }

            SUBCASE("move")
            {
                sparse_union_array uarr2(uarr);
                sparse_union_array uarr3(std::move(uarr2));
                CHECK_EQ(uarr3, uarr);

                sparse_union_array uarr4(test::make_sparse_union_proxy(format_string, n, true));
                CHECK_NE(uarr4, uarr);
                uarr4 = std::move(uarr3);
                CHECK_EQ(uarr4, uarr);
            }

            SUBCASE("operator[]")
            {
                for (std::size_t i = 0; i < n; ++i)
                {
                    const auto& val = uarr[i];
                    REQUIRE(val.has_value());
                }

                // 0
                std::visit(
                    [](auto&& arg)
                    {
                        using inner_type = std::decay_t<typename std::decay_t<decltype(arg)>::value_type>;
                        if constexpr (std::is_same_v<inner_type, float32_t>)
                        {
                            REQUIRE_EQ(0.0f, arg.value());
                        }
                        else
                        {
                            CHECK(false);
                        }
                    },

                    static_cast<array_traits::const_reference::base_type>(
                        static_cast<array_traits::const_reference>(uarr[0])
                    )
                );

                // 1
                std::visit(
                    [](auto&& arg)
                    {
                        using inner_type = std::decay_t<typename std::decay_t<decltype(arg)>::value_type>;
                        if constexpr (std::is_same_v<inner_type, std::uint16_t>)
                        {
                            REQUIRE_EQ(1, arg.value());
                        }
                        else
                        {
                            CHECK(false);
                        }
                    },
                    static_cast<array_traits::const_reference::base_type>(
                        static_cast<array_traits::const_reference>(uarr[1])
                    )
                );

                // 2
                std::visit(
                    [](auto&& arg)
                    {
                        using inner_type = std::decay_t<typename std::decay_t<decltype(arg)>::value_type>;
                        if constexpr (std::is_same_v<inner_type, float32_t>)
                        {
                            REQUIRE_EQ(2.0f, arg.value());
                        }
                        else
                        {
                            CHECK(false);
                        }
                    },
                    static_cast<array_traits::const_reference::base_type>(
                        static_cast<array_traits::const_reference>(uarr[2])
                    )
                );

                // 3
                std::visit(
                    [](auto&& arg)
                    {
                        using inner_type = std::decay_t<typename std::decay_t<decltype(arg)>::value_type>;
                        if constexpr (std::is_same_v<inner_type, std::uint16_t>)
                        {
                            REQUIRE_EQ(3, arg.value());
                        }
                        else
                        {
                            CHECK(false);
                        }
                    },
                    static_cast<array_traits::const_reference::base_type>(
                        static_cast<array_traits::const_reference>(uarr[3])
                    )
                );
            }
        }

        TEST_CASE("mutation")
        {
            auto proxy = test::make_sparse_union_proxy("+us:3,4", 4);
            sparse_union_array uarr(std::move(proxy));

            uarr.insert(
                uarr.cbegin() + 1,
                array_traits::value_type{make_nullable(std::int32_t(42))}
            );

            REQUIRE_EQ(uarr.size(), 5);
            CHECK_NULLABLE_VARIANT_EQ(uarr[1], std::int32_t(42));
            CHECK_EQ(detail::array_access::get_arrow_proxy(uarr).children().size(), 3);
            CHECK_EQ(detail::array_access::get_arrow_proxy(uarr).format(), "+us:3,4,0");
            for (const auto& child : detail::array_access::get_arrow_proxy(uarr).children())
            {
                CHECK_EQ(child.length(), 5);
            }

            uarr.erase(uarr.cbegin() + 1);
            CHECK_EQ(uarr.size(), 4);
            CHECK_NULLABLE_VARIANT_EQ(uarr[1], std::uint16_t(1));

            std::vector<array_traits::value_type> inserted{
                make_nullable(std::int32_t(7)),
                make_nullable(std::int32_t(8))
            };
            uarr.insert(uarr.cend(), inserted.cbegin(), inserted.cend());
            CHECK_EQ(uarr.size(), 6);
            CHECK_NULLABLE_VARIANT_EQ(uarr[4], std::int32_t(7));
            CHECK_NULLABLE_VARIANT_EQ(uarr[5], std::int32_t(8));

            uarr.resize(8, array_traits::value_type{make_nullable(std::int32_t(9))});
            CHECK_EQ(uarr.size(), 8);
            CHECK_NULLABLE_VARIANT_EQ(uarr[6], std::int32_t(9));
            CHECK_NULLABLE_VARIANT_EQ(uarr[7], std::int32_t(9));
            uarr.resize(4);
            CHECK_EQ(uarr.size(), 4);

            uarr.resize(5);
            CHECK_EQ(uarr.size(), 5);
            CHECK(!uarr[4].has_value());
            CHECK_EQ(detail::array_access::get_arrow_proxy(uarr).children().size(), 4);
            CHECK_EQ(detail::array_access::get_arrow_proxy(uarr).format(), "+us:3,4,0,1");
            for (const auto& child : detail::array_access::get_arrow_proxy(uarr).children())
            {
                CHECK_EQ(child.length(), 5);
            }

            SUBCASE("in-place element assignment")
            {
                sparse_union_array assigned(test::make_sparse_union_proxy("+us:3,4", 4));

                // Assign a value of an alternative already stored in the union.
                assigned[0] = make_nullable(float32_t(9.0f));
                CHECK(assigned[0].has_value());
                CHECK_NULLABLE_VARIANT_EQ(assigned[0], float32_t(9.0f));

                // Assign a value referenced from the same array.
                assigned[0] = assigned[2];
                CHECK_NULLABLE_VARIANT_EQ(assigned[0], float32_t(2.0f));

                // Assign an owned value of a new alternative: a child is created.
                assigned[1] = array_traits::value_type{make_nullable(std::int32_t(7))};
                CHECK_NULLABLE_VARIANT_EQ(assigned[1], std::int32_t(7));
                CHECK_EQ(detail::array_access::get_arrow_proxy(assigned).children().size(), 3);
                CHECK_EQ(assigned.size(), 4);

                // Assign a nullable value of an existing alternative.
                assigned[3] = make_nullable(std::uint16_t(8));
                CHECK_NULLABLE_VARIANT_EQ(assigned[3], std::uint16_t(8));

                // Assign a null value.
                assigned[2] = make_nullable(std::int32_t(0), false);
                CHECK_FALSE(assigned[2].has_value());
            }
        }

        TEST_CASE("mutation edge cases")
        {
            SUBCASE("zero-count and empty-range insertion are no-ops")
            {
                sparse_union_array uarr(test::make_sparse_union_proxy("+us:3,4", 4));
                std::vector<array_traits::value_type> empty_values;

                uarr.insert(uarr.cbegin() + 1, uarr[0], 0);
                uarr.insert(uarr.cbegin() + 1, empty_values.cbegin(), empty_values.cend());

                CHECK_EQ(uarr.size(), 4);
                CHECK_EQ(detail::array_access::get_arrow_proxy(uarr).format(), "+us:3,4");
            }

            SUBCASE("rejects mutations of sliced arrays")
            {
                sparse_union_array source(test::make_sparse_union_proxy("+us:3,4", 4));
                sparse_union_array sliced(detail::array_access::get_arrow_proxy(source).slice(1, 3));
                CHECK_THROWS_AS(
                    sliced.set_value(0, array_traits::value_type{make_nullable(float32_t(1.0f))}),
                    std::logic_error
                );
                CHECK_THROWS_AS(sliced[0] = source[0], std::logic_error);
            }

            SUBCASE("caches repeated new alternatives")
            {
                sparse_union_array uarr(test::make_sparse_union_proxy("+us:3,4", 4));
                std::vector<array_traits::value_type> values{
                    make_nullable(std::int32_t(7)),
                    make_nullable(std::int32_t(8))
                };

                uarr.insert(uarr.cend(), values.cbegin(), values.cend());

                CHECK_EQ(detail::array_access::get_arrow_proxy(uarr).format(), "+us:3,4,0");
                CHECK_EQ(detail::array_access::get_arrow_proxy(uarr).children().size(), 3);
                CHECK_EQ(detail::array_access::get_arrow_proxy(uarr).children()[2].length(), 6);
                CHECK_NULLABLE_VARIANT_EQ(uarr[4], std::int32_t(7));
                CHECK_NULLABLE_VARIANT_EQ(uarr[5], std::int32_t(8));
            }

            SUBCASE("matches an existing child type")
            {
                sparse_union_array uarr(test::make_sparse_union_proxy("+us:3,4", 4));

                uarr.insert(uarr.cend(), array_traits::value_type{make_nullable(float32_t(9.0f))});

                CHECK_EQ(detail::array_access::get_arrow_proxy(uarr).format(), "+us:3,4");
                CHECK_EQ(detail::array_access::get_arrow_proxy(uarr).children().size(), 2);
                CHECK_NULLABLE_VARIANT_EQ(uarr.back(), float32_t(9.0f));
            }

            SUBCASE("supports borrowed values and self-insertion")
            {
                sparse_union_array uarr(test::make_sparse_union_proxy("+us:3,4", 4));
                uarr.insert(uarr.cend(), uarr[0]);

                array dynamic(std::move(uarr));
                dynamic.insert(dynamic.cbegin() + 1, dynamic.cbegin(), dynamic.cbegin() + 1);

                CHECK_EQ(dynamic.size(), 6);
                CHECK_NULLABLE_VARIANT_EQ(dynamic[1], float32_t(0.0f));
            }

            SUBCASE("repeated self-insertion does not read the replaced children")
            {
                // The elements of a union array are array_traits::const_reference, so a snapshot
                // of them aliases the children that the first insertion rebuilds.
                constexpr std::size_t n = 1u << 18;
                std::vector<std::int64_t> values(n);
                std::iota(values.begin(), values.end(), std::int64_t(0));
                std::vector<array> children{array(primitive_array<std::int64_t>(std::move(values)))};
                sparse_union_array::type_id_buffer_type type_ids(std::vector<std::uint8_t>(n, 0));

                array dynamic(sparse_union_array(std::move(children), std::move(type_ids)));
                dynamic.insert(dynamic.cbegin(), dynamic.cbegin(), dynamic.cbegin() + 1, 2);

                CHECK_EQ(dynamic.size(), n + 2);
                CHECK_NULLABLE_VARIANT_EQ(dynamic[0], std::int64_t(0));
                CHECK_NULLABLE_VARIANT_EQ(dynamic[1], std::int64_t(0));
                CHECK_NULLABLE_VARIANT_EQ(dynamic[2], std::int64_t(0));
                CHECK_NULLABLE_VARIANT_EQ(dynamic[3], std::int64_t(1));
                CHECK_NULLABLE_VARIANT_EQ(dynamic.back(), std::int64_t(n - 1));
            }

            SUBCASE("fills nulls from empty existing children")
            {
                std::vector<array> children{
                    array(primitive_array<std::int32_t>{std::vector<std::int32_t>{}}),
                    array(string_array{std::vector<std::string>{}})
                };
                sparse_union_array uarr(
                    std::move(children),
                    sparse_union_array::type_id_buffer_type{std::vector<std::uint8_t>{}}
                );

                uarr.insert(uarr.cend(), array_traits::value_type{make_nullable(float32_t(1.0f))});

                CHECK_EQ(uarr.size(), 1);
                CHECK_EQ(detail::array_access::get_arrow_proxy(uarr).format(), "+us:0,1,2");
                CHECK_NULLABLE_VARIANT_EQ(uarr[0], float32_t(1.0f));
            }

            SUBCASE("rebuilds a bitmap-less nested union child")
            {
                auto nested = dense_union_array(
                    std::vector<array>{
                        array(primitive_array<std::int32_t>{std::vector<std::int32_t>{10}}),
                        array(string_array{std::vector<std::string>{"inner"}})
                    },
                    dense_union_array::type_id_buffer_type{std::vector<std::uint8_t>{0, 1}},
                    dense_union_array::offset_buffer_type{std::vector<std::uint32_t>{0, 0}}
                );
                sparse_union_array uarr(
                    std::vector<array>{
                        array(std::move(nested)),
                        array(primitive_array<std::int32_t>{std::vector<std::int32_t>{1, 2}})
                    },
                    sparse_union_array::type_id_buffer_type{std::vector<std::uint8_t>{0, 1}}
                );

                uarr.erase(uarr.cbegin());

                const auto& proxy = detail::array_access::get_arrow_proxy(uarr);
                REQUIRE_EQ(uarr.size(), 1);
                CHECK_NULLABLE_VARIANT_EQ(uarr[0], std::int32_t(2));
                CHECK_EQ(proxy.children()[0].length(), 1);
                CHECK_EQ(proxy.children()[0].format(), "+ud:0,1");
            }
        }

        TEST_CASE("rebuilds nested and noncanonical children")
        {
            auto list_child = list_array(
                array(primitive_array<std::int16_t>{std::vector<std::int16_t>{1, 2, 3}}),
                std::vector<std::int32_t>{0, 1, 3},
                true
            );
            auto large_string_child = big_string_array(std::vector<std::string>{"alpha", "beta"}, true);

            sparse_union_array uarr(
                std::vector<array>{array(std::move(list_child)), array(std::move(large_string_child))},
                sparse_union_array::type_id_buffer_type{std::vector<std::uint8_t>{0, 1}}
            );

            uarr.erase(uarr.cbegin());

            const auto& proxy = detail::array_access::get_arrow_proxy(uarr);
            CHECK_EQ(proxy.children()[0].format(), "+l");
            CHECK_EQ(proxy.children()[1].format(), "U");
            CHECK_EQ(proxy.children()[0].length(), 1);
            CHECK_EQ(proxy.children()[1].length(), 1);
            CHECK(uarr[0].has_value());
            array large_string_result{proxy.children()[1].view()};
            CHECK_NULLABLE_VARIANT_EQ(large_string_result[0], std::string_view("beta"));
        }

#if defined(__cpp_lib_format)
        TEST_CASE("formatting")
        {
            const std::string format_string = "+us:3,4";
            const std::size_t n = 4;

            auto proxy = test::make_sparse_union_proxy(format_string, n);
            sparse_union_array uarr(std::move(proxy));

            const std::string formatted = std::format("{}", uarr);
            constexpr std::string_view expected = "SparseUnion [name=test | size=4] <0, 1, 2, 3>";
            CHECK_EQ(formatted, expected);
        }
#endif
    }

    TEST_SUITE("dense_union")
    {
        static_assert(is_dense_union_array_v<dense_union_array>);
        static_assert(!is_sparse_union_array_v<dense_union_array>);
        TEST_CASE("constructor")
        {
            // the child arrays
            primitive_array<std::int16_t> arr1({{std::int16_t(0), std::int16_t(1)}});
            primitive_array<std::int32_t> arr2(
                std::vector<std::int32_t>{std::int32_t(2), std::int32_t(3)},
                std::vector<std::size_t>{1}  // INDEX 1 IS MISSING
            );

            // detyped arrays
            std::vector<array> children = {array(std::move(arr1)), array(std::move(arr2))};

            // offsets
            dense_union_array::offset_buffer_type offsets{
                {std::size_t(1), std::size_t(1), std::size_t(0), std::size_t(0)}
            };

            SUBCASE("without mapping")
            {
                // type ids
                dense_union_array::type_id_buffer_type type_ids{
                    {std::uint8_t(0), std::uint8_t(1), std::uint8_t(0), std::uint8_t(1)}
                };

                // the array
                dense_union_array arr(std::move(children), std::move(type_ids), std::move(offsets));

                // check the size
                REQUIRE_EQ(arr.size(), 4);

                // check elements have values
                CHECK(arr[0].has_value());
                CHECK(!arr[1].has_value());
                CHECK(arr[2].has_value());
                CHECK(arr[3].has_value());

                CHECK_NULLABLE_VARIANT_EQ(arr[0], std::int16_t(1));
                CHECK_NULLABLE_VARIANT_EQ(arr[2], std::int16_t(0));
                CHECK_NULLABLE_VARIANT_EQ(arr[3], std::int32_t(2));
            }
            SUBCASE("with mapping")
            {
                std::vector<std::size_t> child_index_to_type_id{1, 0};
                // type ids
                dense_union_array::type_id_buffer_type type_ids{
                    {std::uint8_t(1), std::uint8_t(0), std::uint8_t(1), std::uint8_t(0)}
                };

                // the array
                dense_union_array arr(
                    std::move(children),
                    std::move(type_ids),
                    std::move(offsets),
                    std::make_optional(std::move(child_index_to_type_id))
                );

                // check the size
                REQUIRE_EQ(arr.size(), 4);

                // check elements have values
                CHECK(arr[0].has_value());
                CHECK(!arr[1].has_value());
                CHECK(arr[2].has_value());
                CHECK(arr[3].has_value());

                CHECK_NULLABLE_VARIANT_EQ(arr[0], std::int16_t(1));
                CHECK_NULLABLE_VARIANT_EQ(arr[2], std::int16_t(0));
                CHECK_NULLABLE_VARIANT_EQ(arr[3], std::int32_t(2));
            }
        }
        TEST_CASE("basics")
        {
            const std::string format_string = "+ud:3,4";
            const std::size_t n_c = 2;
            const std::size_t n = 4;

            auto proxy = test::make_dense_union_proxy(format_string, n_c);
            dense_union_array uarr(std::move(proxy));

            REQUIRE(uarr.size() == n);

            SUBCASE("copy")
            {
#ifdef SPARROW_TRACK_COPIES
                copy_tracker::reset(copy_tracker::key<dense_union_array>());
#endif
                dense_union_array uarr2(uarr);
                CHECK_EQ(uarr2, uarr);
#ifdef SPARROW_TRACK_COPIES
                CHECK_EQ(copy_tracker::count(copy_tracker::key<dense_union_array>()), 1);
#endif

                dense_union_array uarr3(test::make_dense_union_proxy(format_string, n_c, true));
                CHECK_NE(uarr3, uarr);
                uarr3 = uarr;
                CHECK_EQ(uarr3, uarr);
            }

            SUBCASE("move")
            {
                dense_union_array uarr2(uarr);
                dense_union_array uarr3(std::move(uarr2));
                CHECK_EQ(uarr3, uarr);

                dense_union_array uarr4(test::make_dense_union_proxy(format_string, n_c, true));
                CHECK_NE(uarr4, uarr);
                uarr4 = std::move(uarr3);
                CHECK_EQ(uarr4, uarr);
            }

            SUBCASE("operator[]")
            {
                for (std::size_t i = 0; i < n; ++i)
                {
                    const auto& val = uarr[i];
                    REQUIRE(val.has_value());
                }
            }

            // 0
            std::visit(
                [](auto&& arg)
                {
                    using inner_type = std::decay_t<typename std::decay_t<decltype(arg)>::value_type>;
                    if constexpr (std::is_same_v<inner_type, float32_t>)
                    {
                        REQUIRE_EQ(0.0f, arg.value());
                    }
                    else
                    {
                        CHECK(false);
                    }
                },
                static_cast<array_traits::const_reference::base_type>(
                    static_cast<array_traits::const_reference>(uarr[0])
                )
            );

            // 1
            std::visit(
                [](auto&& arg)
                {
                    using inner_type = std::decay_t<typename std::decay_t<decltype(arg)>::value_type>;
                    if constexpr (std::is_same_v<inner_type, std::uint16_t>)
                    {
                        REQUIRE_EQ(0, arg.value());
                    }
                    else
                    {
                        CHECK(false);
                    }
                },
                static_cast<array_traits::const_reference::base_type>(
                    static_cast<array_traits::const_reference>(uarr[1])
                )
            );

            // 2
            std::visit(
                [](auto&& arg)
                {
                    using inner_type = std::decay_t<typename std::decay_t<decltype(arg)>::value_type>;
                    if constexpr (std::is_same_v<inner_type, float32_t>)
                    {
                        REQUIRE_EQ(1.0f, arg.value());
                    }
                    else
                    {
                        CHECK(false);
                    }
                },
                static_cast<array_traits::const_reference::base_type>(
                    static_cast<array_traits::const_reference>(uarr[2])
                )
            );

            // 3
            std::visit(
                [](auto&& arg)
                {
                    using inner_type = std::decay_t<typename std::decay_t<decltype(arg)>::value_type>;
                    if constexpr (std::is_same_v<inner_type, std::uint16_t>)
                    {
                        REQUIRE_EQ(1, arg.value());
                    }
                    else
                    {
                        CHECK(false);
                    }
                },
                static_cast<array_traits::const_reference::base_type>(
                    static_cast<array_traits::const_reference>(uarr[3])
                )
            );
        }

        TEST_CASE("mutation")
        {
            auto proxy = test::make_dense_union_proxy("+ud:3,4", 2);
            dense_union_array uarr(std::move(proxy));

            uarr.insert(
                uarr.cbegin() + 1,
                array_traits::value_type{make_nullable(float32_t(9.0f))}
            );

            REQUIRE_EQ(uarr.size(), 5);
            CHECK_NULLABLE_VARIANT_EQ(uarr[1], float32_t(9.0f));
            const auto& proxy_after_insert = detail::array_access::get_arrow_proxy(uarr);
            REQUIRE_EQ(proxy_after_insert.children().size(), 2);
            CHECK_EQ(proxy_after_insert.children()[0].length(), 3);
            CHECK_EQ(proxy_after_insert.children()[1].length(), 2);

            const auto& offsets = proxy_after_insert.buffers()[1];
            const auto* offset_data = offsets.data<std::int32_t>();
            CHECK_EQ(offset_data[0], 0);
            CHECK_EQ(offset_data[1], 1);
            CHECK_EQ(offset_data[2], 0);
            CHECK_EQ(offset_data[3], 2);
            CHECK_EQ(offset_data[4], 1);
            CHECK_EQ(proxy_after_insert.format(), "+ud:3,4");

            uarr.erase(uarr.cbegin() + 1);
            CHECK_EQ(uarr.size(), 4);
            CHECK_NULLABLE_VARIANT_EQ(uarr[1], std::uint16_t(0));
            CHECK_EQ(detail::array_access::get_arrow_proxy(uarr).children()[0].length(), 2);

            array erased_union(std::move(uarr));
            array source_union(erased_union);
            erased_union.insert(
                erased_union.cbegin() + 2,
                source_union.cbegin(),
                source_union.cbegin() + 1
            );
            CHECK_EQ(erased_union.size(), 5);
            CHECK_NULLABLE_VARIANT_EQ(erased_union[2], float32_t(0.0f));
        }

        TEST_CASE("in-place element assignment")
        {
            dense_union_array uarr(test::make_dense_union_proxy("+ud:3,4", 2));
            const auto initial_size = uarr.size();

            // Assign a value of an alternative already stored in the union.
            uarr[0] = make_nullable(std::uint16_t(5));
            CHECK_NULLABLE_VARIANT_EQ(uarr[0], std::uint16_t(5));
            CHECK_EQ(uarr.size(), initial_size);

            // Assign a value referenced from the same array.
            const array_traits::value_type expected{static_cast<array_traits::const_reference>(uarr[2])};
            uarr[1] = uarr[2];
            CHECK(array_traits::value_type{static_cast<array_traits::const_reference>(uarr[1])} == expected);

            // Assign a value of a new alternative: a child is created and the offsets are rebuilt.
            uarr[2] = make_nullable(std::string("dense"));
            CHECK_NULLABLE_VARIANT_EQ(uarr[2], std::string_view("dense"));
            CHECK_EQ(detail::array_access::get_arrow_proxy(uarr).children().size(), 3);
            CHECK_EQ(
                detail::array_access::get_arrow_proxy(uarr).buffers()[1].size() / sizeof(std::int32_t),
                initial_size
            );
            CHECK_EQ(uarr.size(), initial_size);
        }

        TEST_CASE("mutation edge cases")
        {
            SUBCASE("zero-count and empty-range insertion are no-ops")
            {
                dense_union_array uarr(test::make_dense_union_proxy("+ud:3,4", 2));
                std::vector<array_traits::value_type> empty_values;

                uarr.insert(uarr.cbegin() + 1, uarr[0], 0);
                uarr.insert(uarr.cbegin() + 1, empty_values.cbegin(), empty_values.cend());

                CHECK_EQ(uarr.size(), 4);
                CHECK_EQ(detail::array_access::get_arrow_proxy(uarr).format(), "+ud:3,4");
            }

            SUBCASE("caches repeated new alternatives")
            {
                dense_union_array uarr(test::make_dense_union_proxy("+ud:3,4", 2));
                std::vector<array_traits::value_type> values{
                    make_nullable(std::int32_t(7)),
                    make_nullable(std::int32_t(8))
                };

                uarr.insert(uarr.cend(), values.cbegin(), values.cend());

                CHECK_EQ(detail::array_access::get_arrow_proxy(uarr).format(), "+ud:3,4,0");
                CHECK_EQ(detail::array_access::get_arrow_proxy(uarr).children().size(), 3);
                CHECK_EQ(detail::array_access::get_arrow_proxy(uarr).children()[2].length(), 2);
                CHECK_NULLABLE_VARIANT_EQ(uarr[4], std::int32_t(7));
                CHECK_NULLABLE_VARIANT_EQ(uarr[5], std::int32_t(8));
            }

            SUBCASE("supports borrowed values and self-insertion")
            {
                dense_union_array uarr(test::make_dense_union_proxy("+ud:3,4", 2));
                uarr.insert(uarr.cend(), uarr[0]);

                array dynamic(std::move(uarr));
                dynamic.insert(dynamic.cbegin() + 1, dynamic.cbegin(), dynamic.cbegin() + 1);

                CHECK_EQ(dynamic.size(), 6);
                CHECK_NULLABLE_VARIANT_EQ(dynamic[1], float32_t(0.0f));
            }
        }

        TEST_CASE("rebuilds nested and noncanonical children")
        {
            auto list_child = list_array(
                array(primitive_array<std::int16_t>{std::vector<std::int16_t>{1, 2, 3}}),
                std::vector<std::int32_t>{0, 1, 3},
                true
            );
            auto large_string_child = big_string_array(std::vector<std::string>{"alpha", "beta"}, true);

            dense_union_array uarr(
                std::vector<array>{array(std::move(list_child)), array(std::move(large_string_child))},
                dense_union_array::type_id_buffer_type{std::vector<std::uint8_t>{0, 1, 0, 1}},
                dense_union_array::offset_buffer_type{std::vector<std::uint32_t>{0, 0, 1, 1}}
            );

            uarr.erase(uarr.cbegin() + 1);

            const auto& proxy = detail::array_access::get_arrow_proxy(uarr);
            CHECK_EQ(proxy.children()[0].format(), "+l");
            CHECK_EQ(proxy.children()[1].format(), "U");
            CHECK_EQ(proxy.children()[0].length(), 2);
            CHECK_EQ(proxy.children()[1].length(), 1);
            CHECK(uarr[0].has_value());
            CHECK(uarr[1].has_value());
            CHECK(uarr[2].has_value());
            array large_string_result{proxy.children()[1].view()};
            CHECK_NULLABLE_VARIANT_EQ(large_string_result[0], std::string_view("beta"));
        }

        TEST_CASE("preserves a nested union child during rebuild")
        {
            auto nested_union = dense_union_array(
                std::vector<array>{
                    array(primitive_array<std::int32_t>{std::vector<std::int32_t>{10}}),
                    array(string_array{std::vector<std::string>{"inner"}})
                },
                dense_union_array::type_id_buffer_type{std::vector<std::uint8_t>{0, 1}},
                dense_union_array::offset_buffer_type{std::vector<std::uint32_t>{0, 0}}
            );
            auto large_string_child = big_string_array(std::vector<std::string>{"alpha", "beta"}, true);

            dense_union_array uarr(
                std::vector<array>{array(std::move(nested_union)), array(std::move(large_string_child))},
                dense_union_array::type_id_buffer_type{std::vector<std::uint8_t>{0, 1, 0, 1}},
                dense_union_array::offset_buffer_type{std::vector<std::uint32_t>{0, 0, 1, 1}}
            );

            uarr.erase(uarr.cbegin() + 1);

            const auto& proxy = detail::array_access::get_arrow_proxy(uarr);
            CHECK_EQ(proxy.children()[0].format(), "+ud:0,1");
            CHECK_EQ(proxy.children()[0].length(), 2);
            CHECK_EQ(proxy.children()[1].format(), "U");
            CHECK_EQ(proxy.children()[1].length(), 1);
            CHECK(uarr[0].has_value());
            CHECK(uarr[1].has_value());
            CHECK(uarr[2].has_value());
            array nested_union_result{proxy.children()[0].view()};
            CHECK_NULLABLE_VARIANT_EQ(nested_union_result[0], std::int32_t(10));
            CHECK_NULLABLE_VARIANT_EQ(nested_union_result[1], std::string_view("inner"));
        }

        TEST_CASE("distinguishes parameterized child schemas")
        {
            dense_union_array decimal_union(
                std::vector<array>{
                    array(decimal_64_array{std::vector<std::int64_t>{100}, std::size_t{18}, 2})
                },
                dense_union_array::type_id_buffer_type{std::vector<std::uint8_t>{0}},
                dense_union_array::offset_buffer_type{std::vector<std::uint32_t>{0}}
            );
            std::vector<array_traits::value_type> decimal_values{
                make_nullable(decimal<std::int64_t>{123, 3}),
                make_nullable(decimal<std::int64_t>{456, 4})
            };

            decimal_union.insert(decimal_union.cend(), decimal_values.cbegin(), decimal_values.cend());

            const auto& decimal_proxy = detail::array_access::get_arrow_proxy(decimal_union);
            REQUIRE_EQ(decimal_proxy.children().size(), 3);
            CHECK_EQ(decimal_proxy.children()[0].format(), "d:18,2,64");
            CHECK_EQ(decimal_proxy.children()[1].format(), "d:18,3,64");
            CHECK_EQ(decimal_proxy.children()[2].format(), "d:18,4,64");

            const auto* new_york = date::locate_zone("America/New_York");
            const auto* utc = date::locate_zone("UTC");
            const auto* los_angeles = date::locate_zone("America/Los_Angeles");
            dense_union_array timestamp_union(
                std::vector<array>{
                    array(timestamp_seconds_array{
                        new_york,
                        std::vector<timestamp_second>{
                            timestamp_second{new_york, date::sys_seconds{std::chrono::seconds{0}}}
                        }
                    })
                },
                dense_union_array::type_id_buffer_type{std::vector<std::uint8_t>{0}},
                dense_union_array::offset_buffer_type{std::vector<std::uint32_t>{0}}
            );
            std::vector<array_traits::value_type> timestamp_values{
                make_nullable(timestamp_second{utc, date::sys_seconds{std::chrono::seconds{1}}}),
                make_nullable(timestamp_second{los_angeles, date::sys_seconds{std::chrono::seconds{2}}})
            };

            timestamp_union.insert(timestamp_union.cend(), timestamp_values.cbegin(), timestamp_values.cend());

            const auto& timestamp_proxy = detail::array_access::get_arrow_proxy(timestamp_union);
            REQUIRE_EQ(timestamp_proxy.children().size(), 3);
            CHECK(timestamp_proxy.children()[0].format() != timestamp_proxy.children()[1].format());
            CHECK(timestamp_proxy.children()[1].format() != timestamp_proxy.children()[2].format());
            CHECK(timestamp_proxy.children()[1].format().find("UTC") != std::string_view::npos);
            CHECK(timestamp_proxy.children()[2].format().find("America/Los_Angeles") != std::string_view::npos);
        }

#if defined(__cpp_lib_format)
        TEST_CASE("formatting")
        {
            const std::string format_string = "+ud:3,4";
            const std::size_t n_c = 2;

            auto proxy = test::make_dense_union_proxy(format_string, n_c);
            dense_union_array uarr(std::move(proxy));

            const std::string formatted = std::format("{}", uarr);
            constexpr std::string_view expected = "DenseUnion [name=test | size=4] <0, 0, 1, 1>";
            CHECK_EQ(formatted, expected);
        }
#endif
    }

    TEST_SUITE("union_reference")
    {
        TEST_CASE_TEMPLATE("assignment safety and live references", U, sparse_union_array, dense_union_array)
        {
            const auto make_union = []() -> U
            {
                if constexpr (std::same_as<U, sparse_union_array>)
                {
                    return U(test::make_sparse_union_proxy("+us:3,4", 4));
                }
                else
                {
                    return U(test::make_dense_union_proxy("+ud:3,4", 2));
                }
            };
            U uarr = make_union();

            SUBCASE("saved and copied proxies track type changes and nulls")
            {
                auto saved = uarr[0];
                auto copied = saved;
                auto moved = std::move(copied);
                uarr[0] = make_nullable(std::string("new child"));
                CHECK_NULLABLE_VARIANT_EQ(static_cast<array_traits::const_reference>(saved), std::string_view("new child"));
                CHECK_NULLABLE_VARIANT_EQ(static_cast<array_traits::const_reference>(moved), std::string_view("new child"));
                const array_traits::value_type expected{
                    static_cast<array_traits::const_reference>(uarr[2])
                };
                saved = uarr[2];
                CHECK(array_traits::value_type{static_cast<array_traits::const_reference>(saved)} == expected);
                saved = make_nullable(float32_t(0), false);
                CHECK_FALSE(saved.has_value());
                CHECK_FALSE(uarr[0].has_value());
                saved = moved;  // Both proxies refer to the same element.
                CHECK_FALSE(saved.has_value());
            }

            SUBCASE("comparisons and boolean conversion track assignments through other proxies")
            {
                auto first = uarr[0];
                auto second = uarr[1];
                const array_traits::value_type owned{make_nullable(std::int32_t(23))};
                first = owned;
                second = static_cast<array_traits::const_reference>(first);
                CHECK(static_cast<bool>(first));
                CHECK(first == second);
                CHECK_NULLABLE_VARIANT_EQ(static_cast<array_traits::const_reference>(second), std::int32_t(23));

                second = make_nullable(std::int32_t(0), false);
                CHECK_FALSE(static_cast<bool>(second));
                CHECK_FALSE(first == second);
                const auto& null_reference = second;
                first = null_reference;
                CHECK(first == second);
                CHECK_FALSE(static_cast<bool>(first));
                first = owned;
                CHECK_FALSE(first == second);
                CHECK_NULLABLE_VARIANT_EQ(static_cast<array_traits::const_reference>(first), std::int32_t(23));
            }

            SUBCASE("null children survive clearing and repopulating the union")
            {
                uarr[0] = array_traits::value_type{};
                CHECK_FALSE(uarr[0].has_value());
                const auto erased = uarr.erase(uarr.cbegin(), uarr.cend());
                CHECK(erased == uarr.end());
                CHECK(uarr.empty());
                uarr.push_back(array_traits::value_type{});
                REQUIRE_EQ(uarr.size(), 1);
                CHECK_FALSE(uarr[0].has_value());
                const auto null_reference = std::as_const(uarr)[0];
                uarr.resize(3, null_reference);
                REQUIRE_EQ(uarr.size(), 3);
                CHECK_FALSE(uarr[0].has_value());
                CHECK_FALSE(uarr[1].has_value());
                CHECK_FALSE(uarr[2].has_value());
                uarr[1] = make_nullable(std::int32_t(17));
                CHECK_NULLABLE_VARIANT_EQ(static_cast<array_traits::const_reference>(uarr[1]), std::int32_t(17));
                CHECK_FALSE(uarr[0].has_value());
                CHECK_FALSE(uarr[2].has_value());
            }

            SUBCASE("borrowed and sliced arrays reject assignment without changing their owner")
            {
                const U original = uarr;
                U view(detail::array_access::get_arrow_proxy(uarr).view());
                CHECK_THROWS_AS(view[0] = make_nullable(float32_t(9)), arrow_proxy_exception);
                CHECK_EQ(uarr, original);
                CHECK_EQ(view, original);
                U sliced(detail::array_access::get_arrow_proxy(uarr).slice(1, 3));
                const U original_slice = sliced;
                CHECK_THROWS_AS(sliced[0] = make_nullable(float32_t(9)), std::logic_error);
                CHECK_EQ(sliced, original_slice);
            }

            SUBCASE("existing child names and metadata survive rebuilding")
            {
                const auto& proxy = detail::array_access::get_arrow_proxy(uarr);
                const std::string first_name(proxy.children()[0].name().value());
                const std::string second_name(proxy.children()[1].name().value());
                uarr[0] = make_nullable(std::string("new child"));
                CHECK_EQ(proxy.name().value(), "test");
                CHECK_EQ(proxy.children()[0].name().value(), first_name);
                CHECK_EQ(proxy.children()[1].name().value(), second_name);
                REQUIRE(proxy.metadata().has_value());
                test_metadata(metadata_sample, *proxy.metadata());
            }

#if defined(__cpp_lib_format)
            SUBCASE("direct and type-erased formatting includes current proxy values")
            {
                auto saved = uarr[1];
                CHECK_EQ(std::format("{}", saved), (std::same_as<U, sparse_union_array> ? "1" : "0"));
                const array erased(&uarr);
                CHECK_EQ(std::format("{}", erased), std::format("{}", std::as_const(uarr)));
                saved = make_nullable(std::int32_t(42));
                CHECK_EQ(std::format("{}", saved), "42");
                CHECK_EQ(std::format("{}", uarr[1]), "42");
                saved = make_nullable(std::int32_t(0), false);
                CHECK_EQ(std::format("{}", saved), "null");
            }
#endif
        }

        TEST_CASE_TEMPLATE("failed child rebuilding leaves the entire union unchanged", U, sparse_union_array, dense_union_array)
        {
            struct_array records(std::vector<array>{
                array(primitive_array<int>(std::vector<int>{11, 12})),
                array(primitive_array<int>(std::vector<int>{21, 22}))
            });
            std::vector<array> children{
                array(primitive_array<int>(std::vector<int>{7, 8})),
                array(std::move(records))
            };
            U uarr = [&]() -> U
            {
                if constexpr (std::same_as<U, sparse_union_array>)
                {
                    return U(std::move(children), typename U::type_id_buffer_type(std::vector<std::uint8_t>{0, 1}));
                }
                else
                {
                    return U(
                        std::move(children),
                        typename U::type_id_buffer_type(std::vector<std::uint8_t>{0, 1}),
                        dense_union_array::offset_buffer_type(std::vector<std::uint32_t>{0, 1})
                    );
                }
            }();
            const U original = uarr;
            struct_array donor(std::vector<array>{array(primitive_array<int>(std::vector<int>{99}))});
            const array_traits::value_type incompatible{
                make_nullable(static_cast<struct_value>(donor[0].value()))
            };
            CHECK_THROWS(uarr.set_value(1, incompatible));
            CHECK_EQ(uarr, original);
            CHECK_NULLABLE_VARIANT_EQ(static_cast<array_traits::const_reference>(uarr[0]), 7);
        }
    }
}
