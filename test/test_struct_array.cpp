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

#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "sparrow/array.hpp"
#include "sparrow/layout/array_helper.hpp"
#include "sparrow/list_array.hpp"
#include "sparrow/map_array.hpp"
#include "sparrow/null_array.hpp"
#include "sparrow/primitive_array.hpp"
#include "sparrow/record_batch.hpp"
#include "sparrow/struct_array.hpp"
#include "sparrow/variable_size_binary_array.hpp"

#include "../test/external_array_data_creation.hpp"
#include "doctest/doctest.h"
#include "test_utils.hpp"

namespace sparrow
{
    namespace test
    {
        template <class T0, class T1>
        arrow_proxy make_struct_proxy(size_t n)
        {
            // n-children == 2
            std::vector<ArrowArray> children_arrays(2);
            std::vector<ArrowSchema> children_schemas(2);

            test::fill_schema_and_array<T0>(children_schemas[0], children_arrays[0], n, 0, {});
            children_schemas[0].name = "item 0";

            test::fill_schema_and_array<T1>(children_schemas[1], children_arrays[1], n, 0, {});
            children_schemas[1].name = "item 1";

            ArrowArray arr{};
            ArrowSchema schema{};
            test::fill_schema_and_array_for_struct_layout(
                schema,
                arr,
                std::move(children_schemas),
                std::move(children_arrays),
                {}
            );
            return arrow_proxy(std::move(arr), std::move(schema));
        }
    }

    TEST_SUITE("struct_array")
    {
        static_assert(is_struc_array_v<struct_array>);

        TEST_CASE("constructors")
        {
            primitive_array<std::int16_t> flat_arr(
                {{std::int16_t(0), std::int16_t(1), std::int16_t(2), std::int16_t(3)}, true, "flat_arr1"}
            );
            primitive_array<float32_t> flat_arr2({{4.0f, 5.0f, 6.0f, 7.0f}, true, "flat_arr2"});
            primitive_array<std::int32_t> flat_arr3(
                {{std::int32_t(8), std::int32_t(9), std::int32_t(10), std::int32_t(11)}, true, "flat_arr3"}
            );

            // detyped arrays
            array arr1(std::move(flat_arr));
            array arr2(std::move(flat_arr2));
            array arr3(std::move(flat_arr3));
            std::vector<array> children{std::move(arr1), std::move(arr2), std::move(arr3)};

            SUBCASE("with whildren, nullable, name and metadata")
            {
                const struct_array arr(children, false, "name", metadata_sample_opt);

                // check the size
                REQUIRE_EQ(arr.size(), 4);

                // check the children
                REQUIRE_EQ(arr[0].value().size(), 3);
                REQUIRE_EQ(arr[1].value().size(), 3);
                REQUIRE_EQ(arr[2].value().size(), 3);
                REQUIRE_EQ(arr[3].value().size(), 3);

                // check the values
                const auto child0 = arr[0].value();
                const auto child0_names = child0.names();
                REQUIRE_EQ(child0_names.size(), 3);
                CHECK_EQ(child0_names[0], "flat_arr1");
                CHECK_EQ(child0_names[1], "flat_arr2");
                CHECK_EQ(child0_names[2], "flat_arr3");

                CHECK_NULLABLE_VARIANT_EQ(child0[0], std::int16_t(0));
                CHECK_NULLABLE_VARIANT_EQ(child0[1], float32_t(4.0f));
                CHECK_NULLABLE_VARIANT_EQ(child0[2], std::int32_t(8));

                const auto child1 = arr[1].value();
                const auto child1_names = child1.names();
                REQUIRE_EQ(child1_names.size(), 3);
                CHECK_EQ(child1_names[0], "flat_arr1");
                CHECK_EQ(child1_names[1], "flat_arr2");
                CHECK_EQ(child1_names[2], "flat_arr3");
                CHECK_NULLABLE_VARIANT_EQ(child1[0], std::int16_t(1));
                CHECK_NULLABLE_VARIANT_EQ(child1[1], float32_t(5.0f));
                CHECK_NULLABLE_VARIANT_EQ(child1[2], std::int32_t(9));

                const auto child2 = arr[2].value();
                const auto child2_names = child2.names();
                REQUIRE_EQ(child2_names.size(), 3);
                CHECK_EQ(child2_names[0], "flat_arr1");
                CHECK_EQ(child2_names[1], "flat_arr2");
                CHECK_EQ(child2_names[2], "flat_arr3");
                CHECK_NULLABLE_VARIANT_EQ(child2[0], std::int16_t(2));
                CHECK_NULLABLE_VARIANT_EQ(child2[1], float32_t(6.0f));
                CHECK_NULLABLE_VARIANT_EQ(child2[2], std::int32_t(10));

                const auto child3 = arr[3].value();
                const auto child3_names = child3.names();
                REQUIRE_EQ(child3_names.size(), 3);
                CHECK_EQ(child3_names[0], "flat_arr1");
                CHECK_EQ(child3_names[1], "flat_arr2");
                CHECK_EQ(child3_names[2], "flat_arr3");
                CHECK_NULLABLE_VARIANT_EQ(child3[0], std::int16_t(3));
                CHECK_NULLABLE_VARIANT_EQ(child3[1], float32_t(7.0f));
                CHECK_NULLABLE_VARIANT_EQ(child3[2], std::int32_t(11));
            }

            SUBCASE("with whildren, bitmap, name and metadata")
            {
                std::vector<bool> bitmap{true, false, true, false};
                const struct_array arr(children, bitmap, "name", metadata_sample_opt);

                // check the size
                REQUIRE_EQ(arr.size(), 4);

                // check the children
                REQUIRE_EQ(arr[0].value().size(), 3);
                REQUIRE_EQ(arr[2].value().size(), 3);

                // check the values
                const auto child0 = arr[0].value();
                CHECK_NULLABLE_VARIANT_EQ(child0[0], std::int16_t(0));
                CHECK_NULLABLE_VARIANT_EQ(child0[1], float32_t(4.0f));
                CHECK_NULLABLE_VARIANT_EQ(child0[2], std::int32_t(8));

                CHECK_FALSE(arr[1].has_value());

                const auto child2 = arr[2].value();

                CHECK_NULLABLE_VARIANT_EQ(child2[0], std::int16_t(2));
                CHECK_NULLABLE_VARIANT_EQ(child2[1], float32_t(6.0f));
                CHECK_NULLABLE_VARIANT_EQ(child2[2], std::int32_t(10));

                CHECK_FALSE(arr[3].has_value());
            }
        }

        TEST_CASE("mutation")
        {
            struct_array arr(test::make_struct_proxy<std::int32_t, std::uint8_t>(3));
            struct_array source(test::make_struct_proxy<std::int32_t, std::uint8_t>(3));
            const auto inserted_struct = source[1].value();

            arr.insert(arr.cbegin() + 1, make_nullable(inserted_struct));
            REQUIRE_EQ(arr.size(), 4);
            CHECK_EQ(arr.raw_child(0)->get_arrow_proxy().length(), 4);
            CHECK_EQ(arr.raw_child(1)->get_arrow_proxy().length(), 4);
            CHECK_NULLABLE_VARIANT_EQ(arr[1].value()[0], std::int32_t(1));

            arr.insert(arr.cbegin() + 2, make_nullable(struct_value{}, false));
            REQUIRE_EQ(arr.size(), 5);
            CHECK_FALSE(arr[2].has_value());
            CHECK_EQ(arr.raw_child(0)->get_arrow_proxy().length(), 5);
            CHECK_EQ(arr.raw_child(1)->get_arrow_proxy().length(), 5);

            arr.erase(arr.cbegin() + 1, arr.cbegin() + 3);
            CHECK_EQ(arr.size(), 3);
            CHECK_EQ(arr.raw_child(0)->get_arrow_proxy().length(), 3);
            CHECK_EQ(arr.raw_child(1)->get_arrow_proxy().length(), 3);

            arr.resize(5, make_nullable(source[0].value()));
            CHECK_EQ(arr.size(), 5);
            CHECK_NULLABLE_VARIANT_EQ(arr[4].value()[0], std::int32_t(0));
            arr.resize(2, make_nullable(struct_value{}, false));
            CHECK_EQ(arr.size(), 2);

            array erased_target(test::make_struct_proxy<std::int32_t, std::uint8_t>(3));
            array erased_source(test::make_struct_proxy<std::int32_t, std::uint8_t>(3));
            erased_target.insert(
                erased_target.cend(),
                erased_source.cbegin(),
                erased_source.cbegin() + 1
            );
            CHECK_EQ(erased_target.size(), 4);
        }

        TEST_CASE("mutation edge cases")
        {
            SUBCASE("zero-count insertion and empty erasure are no-ops")
            {
                struct_array arr(test::make_struct_proxy<std::int32_t, std::uint8_t>(3));
                const auto original_size = arr.size();
                std::vector<nullable<struct_value>> empty_values;

                arr.insert(arr.cbegin() + 1, make_nullable(struct_value{}), 0);
                arr.insert(arr.cbegin() + 1, empty_values.cbegin(), empty_values.cend());
                // erase of an empty range returns the position without touching the array.
                const std::size_t size_before_empty_erase = arr.size();
                arr.erase(arr.cbegin() + 1, arr.cbegin() + 1);
                CHECK_EQ(arr.size(), size_before_empty_erase);

                CHECK_EQ(arr.size(), original_size);
            }

            SUBCASE("rejects mutations of sliced arrays")
            {
                struct_array source(test::make_struct_proxy<std::int32_t, std::uint8_t>(3));
                struct_array sliced(detail::array_access::get_arrow_proxy(source).slice(1, 3));

                CHECK_THROWS_AS(
                    sliced.insert(sliced.cbegin(), make_nullable(struct_value{})),
                    std::logic_error
                );
                CHECK_THROWS_AS(sliced.erase(sliced.cbegin()), std::logic_error);
                CHECK_THROWS_AS(sliced.set_value(0, source[0].value()), std::logic_error);
                CHECK_THROWS_AS(sliced[0].value() = source[0].value(), std::logic_error);
            }

            SUBCASE("rejects an incompatible field count")
            {
                struct_array arr(test::make_struct_proxy<std::int32_t, std::uint8_t>(3));
                struct_array incompatible(
                    std::vector<array>{array(primitive_array<std::int32_t>{std::vector<std::int32_t>{1}})}
                );

                CHECK_THROWS_AS(
                    arr.insert(arr.cend(), make_nullable(incompatible[0].value())),
                    std::invalid_argument
                );
            }

            SUBCASE("a failing field leaves the record unchanged")
            {
                // Two fields whose types differ, plus a donor whose second field is a string:
                // the mismatch is only detected on the second field, so a naive loop would
                // already have written the first. The pre-flight check must prevent that.
                std::vector<nullable<std::int32_t>> first{std::int32_t(11)};
                std::vector<nullable<std::int64_t>> second{std::int64_t(22)};
                struct_array arr(
                    std::vector<array>{
                        array(primitive_array<std::int32_t>(std::move(first))),
                        array(primitive_array<std::int64_t>(std::move(second))),
                    }
                );

                std::vector<nullable<std::int32_t>> donor_first{std::int32_t(99)};
                std::vector<nullable<std::string>> donor_second{std::string("mismatch")};
                struct_array donor(
                    std::vector<array>{
                        array(primitive_array<std::int32_t>(std::move(donor_first))),
                        array(string_array(std::move(donor_second))),
                    }
                );

                CHECK_THROWS_AS(arr.set_value(0, donor[0].value()), std::invalid_argument);
                // Neither field may have been written.
                CHECK_NULLABLE_VARIANT_EQ(arr[0].value()[0], std::int32_t(11));
                CHECK_NULLABLE_VARIANT_EQ(arr[0].value()[1], std::int64_t(22));
            }

            SUBCASE("a default-constructed struct_value assigns field defaults, not null")
            {
                struct_array arr(test::make_struct_proxy<std::int32_t, std::uint8_t>(2));
                arr[0] = struct_value{};
                // The element stays valid: the fields take their type defaults.
                REQUIRE(arr[0].has_value());
                CHECK_NULLABLE_VARIANT_EQ(arr[0].value()[0], std::int32_t(0));
                CHECK_NULLABLE_VARIANT_EQ(arr[0].value()[1], std::uint8_t(0));
            }

            SUBCASE("a map child does not claim in-place assignment")
            {
                // Map assignment rebuilds its entry buffers and can reject keys or child types.
                // It must use the transactional rebuild fallback, not the struct's unchecked
                // multi-child in-place write loop.
                map_array map_child(
                    array(primitive_array<std::int32_t>(std::vector<nullable<std::int32_t>>{std::int32_t(1)})),
                    array(primitive_array<std::int32_t>(std::vector<nullable<std::int32_t>>{std::int32_t(2)})),
                    map_array::offset_from_sizes(std::vector<std::size_t>{1})
                );
                CHECK_FALSE(supports_element_assignment(array(&map_child)));
            }

            SUBCASE("a failing map child does not partially update an earlier struct field")
            {
                map_array target_map(
                    array(string_array(std::vector<std::string>{"a"})),
                    array(primitive_array<int>(std::vector<int>{2})),
                    map_array::offset_from_sizes(std::vector<std::size_t>{1})
                );
                map_array donor_map(
                    array(string_array(std::vector<std::string>{"a"})),
                    array(string_array(std::vector<std::string>{"incompatible"})),
                    map_array::offset_from_sizes(std::vector<std::size_t>{1})
                );
                struct_array target(std::vector<array>{
                    array(primitive_array<int>(std::vector<int>{11})),
                    array(std::move(target_map))
                });
                struct_array donor(std::vector<array>{
                    array(primitive_array<int>(std::vector<int>{99})),
                    array(std::move(donor_map))
                });
                const struct_array original = target;
                CHECK_THROWS_AS(target[0] = donor[0], std::invalid_argument);
                CHECK_EQ(target, original);
                CHECK_NULLABLE_VARIANT_EQ(target[0].value()[0], 11);
            }

            SUBCASE("in-place element assignment")
            {
                struct_array arr(test::make_struct_proxy<std::int32_t, std::uint8_t>(3));

                // Assigning a reference from the same array.
                arr[0] = arr[1];
                REQUIRE(arr[0].has_value());
                CHECK_NULLABLE_VARIANT_EQ(arr[0].value()[0], std::int32_t(1));
                CHECK_NULLABLE_VARIANT_EQ(arr[0].value()[1], std::uint8_t(1));
                CHECK_EQ(arr.size(), 3);
                CHECK_EQ(arr.raw_child(0)->get_arrow_proxy().length(), 3);
                CHECK_EQ(arr.raw_child(1)->get_arrow_proxy().length(), 3);

                // Assigning a value from another array.
                struct_array source(test::make_struct_proxy<std::int32_t, std::uint8_t>(3));
                arr[2] = source[2];
                CHECK_NULLABLE_VARIANT_EQ(arr[2].value()[0], std::int32_t(2));
                CHECK_NULLABLE_VARIANT_EQ(arr[2].value()[1], std::uint8_t(2));

                // Assigning null through the proxy and assigning a value again.
                arr[1] = nullval;
                CHECK_FALSE(arr[1].has_value());
                arr[1] = arr[0];
                CHECK(arr[1].has_value());
                CHECK_NULLABLE_VARIANT_EQ(arr[1].value()[0], std::int32_t(1));

                // Assigning a null struct value keeps the element null.
                arr[0] = make_nullable(struct_value{}, false);
                CHECK_FALSE(arr[0].has_value());
            }

            SUBCASE("assignment writes the children in place")
            {
                struct_array arr(test::make_struct_proxy<std::int32_t, std::uint8_t>(4));

                // The value of one element changes: the children must keep their buffers rather
                // than be rebuilt, which is what an O(size) implementation does. Comparing the
                // child data pointers pins that: a rebuild installs fresh buffers.
                const std::int32_t*
                    child_0_before = arr.raw_child(0)->get_arrow_proxy().buffers()[1].data<std::int32_t>();
                const std::uint8_t*
                    child_1_before = arr.raw_child(1)->get_arrow_proxy().buffers()[1].data<std::uint8_t>();

                arr[2] = arr[0];

                CHECK_EQ(arr.raw_child(0)->get_arrow_proxy().buffers()[1].data<std::int32_t>(), child_0_before);
                CHECK_EQ(arr.raw_child(1)->get_arrow_proxy().buffers()[1].data<std::uint8_t>(), child_1_before);
                CHECK_NULLABLE_VARIANT_EQ(arr[2].value()[0], std::int32_t(0));
                CHECK_NULLABLE_VARIANT_EQ(arr[2].value()[1], std::uint8_t(0));

                // Only the assigned element changed in each child.
                CHECK_NULLABLE_VARIANT_EQ(arr[0].value()[0], std::int32_t(0));
                CHECK_NULLABLE_VARIANT_EQ(arr[1].value()[0], std::int32_t(1));
                CHECK_NULLABLE_VARIANT_EQ(arr[3].value()[0], std::int32_t(3));
            }

            SUBCASE("assignment refreshes a child whose buffers are replaced")
            {
                // A string child replaces its data buffer when the assigned string does not fit:
                // the assignment must leave the other elements readable and unchanged.
                std::vector<array> children;
                children.emplace_back(string_array{std::vector<nullable<std::string>>{"a", "bb", "ccc"}});
                children.emplace_back(primitive_array<std::int64_t>{std::vector<std::int64_t>{1, 2, 3}});
                struct_array arr{children};

                // Three elements: the child reallocates while the array holds several elements,
                // which is where the stale per-element views become visible.
                const std::string long_value(200, 'y');
                std::vector<array> wide_children;
                wide_children.emplace_back(
                    string_array{std::vector<nullable<std::string>>{long_value, long_value, long_value}}
                );
                wide_children.emplace_back(primitive_array<std::int64_t>{std::vector<std::int64_t>{7, 8, 9}});
                struct_array wide{wide_children};

                // Read every element before the assignment, as a user iterating the array would.
                for (std::size_t r = 0; r < arr.size(); ++r)
                {
                    (void) arr[r].value()[0];
                    (void) arr[r].value()[1];
                }

                arr[1] = wide[1];

                const auto assigned = std::get<nullable<std::string_view>>(arr[1].value()[0]).value();
                CHECK_EQ(assigned.size(), long_value.size());

                // The elements that were not assigned must still read their original values.
                CHECK_EQ(std::get<nullable<std::string_view>>(arr[0].value()[0]).value(), std::string_view("a"));
                CHECK_EQ(std::get<nullable<std::string_view>>(arr[2].value()[0]).value(), std::string_view("ccc"));
                CHECK_NULLABLE_VARIANT_EQ(arr[0].value()[1], std::int64_t(1));
                CHECK_NULLABLE_VARIANT_EQ(arr[2].value()[1], std::int64_t(3));
            }

            SUBCASE("assignment works for a nested struct child")
            {
                // The nested struct child is written in place when its own children support it.
                const auto make = []
                {
                    std::vector<array> grand_children;
                    grand_children.push_back(
                        array(primitive_array<std::int64_t>{std::vector<std::int64_t>{10, 20, 30}})
                    );
                    std::vector<array> children;
                    children.push_back(array(struct_array{grand_children}));
                    return struct_array{children};
                };

                struct_array arr = make();
                for (std::size_t r = 0; r < arr.size(); ++r)
                {
                    (void) arr[r].value()[0];
                }

                arr[1] = arr[2];

                // The child of the nested struct holds the primitive value.
                const auto nested = std::get<nullable<struct_const_reference>>(arr[1].value()[0]);
                REQUIRE(nested.has_value());
                CHECK_NULLABLE_VARIANT_EQ(nested.value()[0], std::int64_t(30));
                for (std::size_t r = 0; r < arr.size(); ++r)
                {
                    (void) arr[r].value()[0];
                }
            }

            SUBCASE("a child that cannot be written in place takes the rebuild fallback")
            {
                // decimal_array is deliberately excluded from the in-place path (its element
                // assignment does not compile with MSVC for int128_t / int256_t), so a struct
                // holding one must still assign correctly through rebuild_children.
                const auto make = []
                {
                    std::vector<array> children;
                    children.push_back(array(primitive_array<std::int64_t>{std::vector<std::int64_t>{1, 2, 3}}));
                    children.push_back(array(
                        decimal_array<decimal<std::int32_t>>{std::vector<std::int32_t>{10, 20, 30}, std::size_t(2), 0}
                    ));
                    return struct_array{children};
                };

                struct_array arr = make();

                // The decimal child cannot be written in place, so this assignment goes through
                // the rebuild fallback: the result must still be correct.
                arr[0] = arr[2];

                CHECK_NULLABLE_VARIANT_EQ(arr[0].value()[0], std::int64_t(3));
                CHECK_NULLABLE_VARIANT_EQ(arr[1].value()[0], std::int64_t(2));
                CHECK_EQ(arr.size(), 3);
            }

            SUBCASE("non-const iteration yields mutable proxies")
            {
                struct_array arr(test::make_struct_proxy<std::int32_t, std::uint8_t>(3));
                std::int32_t expected = 0;
                for (auto element : arr)
                {
                    REQUIRE(element.has_value());
                    CHECK_NULLABLE_VARIANT_EQ(element.value()[0], expected);
                    ++expected;
                }
                CHECK_EQ(expected, 3);

                auto it = arr.begin();
                *it = arr[1];
                CHECK_NULLABLE_VARIANT_EQ(arr[0].value()[0], std::int32_t(1));
                CHECK_NULLABLE_VARIANT_EQ(arr[0].value()[1], std::uint8_t(1));
            }

            SUBCASE("in-place assignment rejects an incompatible field count")
            {
                struct_array arr(test::make_struct_proxy<std::int32_t, std::uint8_t>(3));
                struct_array incompatible(
                    std::vector<array>{array(primitive_array<std::int32_t>{std::vector<std::int32_t>{1}})}
                );
                CHECK_THROWS_AS(arr.set_value(0, incompatible[0].value()), std::invalid_argument);
                CHECK_THROWS_AS(arr[0] = incompatible[0], std::invalid_argument);
            }
        }
    };

    TEST_CASE("struct_reference")
    {
        // Two children named "item 0" and "item 1", values 0..n-1 in each (see make_struct_proxy).
        const auto make = []
        {
            return struct_array(test::make_struct_proxy<std::int32_t, std::uint8_t>(3));
        };

        SUBCASE("size and empty")
        {
            struct_array arr = make();
            auto reference = arr[0].value();
            CHECK_EQ(reference.size(), 2);
            CHECK_FALSE(reference.empty());

            // A struct with zero children is the empty record: size() is 0 and empty() is true.
            // struct_array itself requires at least one child, so this is checked on the value.
            const struct_value empty_value{};
            CHECK_EQ(empty_value.size(), 0);
            CHECK(empty_value.empty());
        }

        SUBCASE("element access")
        {
            struct_array arr = make();
            auto reference = arr[1].value();

            CHECK_NULLABLE_VARIANT_EQ(reference[0], std::int32_t(1));
            CHECK_NULLABLE_VARIANT_EQ(reference[1], std::uint8_t(1));

            CHECK_NULLABLE_VARIANT_EQ(reference.at(0), std::int32_t(1));
            CHECK_THROWS_AS(reference.at(2), std::out_of_range);

            CHECK_NULLABLE_VARIANT_EQ(reference.at("item 0"), std::int32_t(1));
            CHECK_THROWS_AS(reference.at("missing"), std::out_of_range);

            CHECK_NULLABLE_VARIANT_EQ(reference.front(), std::int32_t(1));
            CHECK_NULLABLE_VARIANT_EQ(reference.back(), std::uint8_t(1));
        }

        SUBCASE("forward iteration")
        {
            struct_array arr = make();
            auto reference = arr[2].value();

            std::vector<array_traits::value_type> forward(reference.begin(), reference.end());
            REQUIRE_EQ(forward.size(), 2);
            CHECK_NULLABLE_VARIANT_EQ(forward[0], std::int32_t(2));
            CHECK_NULLABLE_VARIANT_EQ(forward[1], std::uint8_t(2));

            std::vector<array_traits::value_type> const_forward(reference.cbegin(), reference.cend());
            CHECK_EQ(forward, const_forward);
        }

        SUBCASE("reverse iteration")
        {
            struct_array arr = make();
            auto reference = arr[2].value();

            std::vector<array_traits::value_type> reverse(reference.rbegin(), reference.rend());
            REQUIRE_EQ(reverse.size(), 2);
            // Reversed: the last child comes first.
            CHECK_NULLABLE_VARIANT_EQ(reverse[0], std::uint8_t(2));
            CHECK_NULLABLE_VARIANT_EQ(reverse[1], std::int32_t(2));

            std::vector<array_traits::value_type> const_reverse(reference.crbegin(), reference.crend());
            CHECK_EQ(reverse, const_reverse);
        }

        SUBCASE("names")
        {
            struct_array arr = make();
            auto reference = arr[0].value();

            // names() yields the child names as optional string views.
            std::vector<std::optional<std::string_view>> collected;
            for (const auto& name : reference.names())
            {
                collected.push_back(name);
            }
            REQUIRE_EQ(collected.size(), 2);
            REQUIRE(collected[0].has_value());
            REQUIRE(collected[1].has_value());
            CHECK_EQ(*collected[0], std::string_view("item 0"));
            CHECK_EQ(*collected[1], std::string_view("item 1"));
        }

        SUBCASE("conversion to struct_value")
        {
            struct_array arr = make();
            auto reference = arr[1].value();

            const struct_value value = static_cast<struct_value>(reference);
            CHECK_EQ(value.size(), 2);
            CHECK_NULLABLE_VARIANT_EQ(value[0], std::int32_t(1));
            CHECK_NULLABLE_VARIANT_EQ(value[1], std::uint8_t(1));
            // The reference reads the same record as the value it converts to.
            CHECK(reference == value);
        }

        SUBCASE("equality")
        {
            struct_array arr = make();

            // Same element: equal.
            CHECK(arr[1].value() == arr[1].value());
            CHECK(arr[1].value() == static_cast<struct_value>(arr[1].value()));

            // Different elements of the same array: different records.
            CHECK_FALSE(arr[0].value() == arr[1].value());

            // The same values in another array are equal.
            struct_array other = make();
            CHECK(arr[1].value() == other[1].value());
            CHECK(arr[1].value() == static_cast<struct_value>(other[1].value()));
        }

        SUBCASE("assignment through the reference")
        {
            struct_array arr = make();

            // From a struct_value.
            arr[0].value() = static_cast<struct_value>(arr[2].value());
            CHECK_NULLABLE_VARIANT_EQ(arr[0].value()[0], std::int32_t(2));
            CHECK_NULLABLE_VARIANT_EQ(arr[0].value()[1], std::uint8_t(2));

            // From another reference (copy assignment).
            arr[1].value() = arr[0].value();
            CHECK_NULLABLE_VARIANT_EQ(arr[1].value()[0], std::int32_t(2));

            // Assigning an element to itself through two references leaves it unchanged.
            {
                auto lhs = arr[1].value();
                auto rhs = arr[1].value();
                lhs = rhs;
                CHECK_NULLABLE_VARIANT_EQ(arr[1].value()[0], std::int32_t(2));
            }

            // Move assignment: the destination element takes the source record.
            auto target = arr[0].value();
            auto source = arr[2].value();
            target = std::move(source);
            CHECK_NULLABLE_VARIANT_EQ(arr[0].value()[0], std::int32_t(2));
        }

        SUBCASE("the reference reads the element it was created from")
        {
            struct_array arr = make();
            auto reference = arr[1].value();

            // Assigning through the reference updates both the array and the reference itself.
            reference = static_cast<struct_value>(arr[2].value());
            CHECK_NULLABLE_VARIANT_EQ(reference[0], std::int32_t(2));
            CHECK_NULLABLE_VARIANT_EQ(arr[1].value()[0], std::int32_t(2));

            // The reference is index based: it keeps denoting the element at that index.
            CHECK_NULLABLE_VARIANT_EQ(reference[1], std::uint8_t(2));
            CHECK_EQ(reference.size(), 2);
        }

        SUBCASE("owning value detaches from the array")
        {
            struct_array arr = make();
            const struct_array& const_arr = arr;

            // value(i) const yields a view reading through the children; copying it into a
            // struct_value snapshots the fields.
            const struct_value before = const_arr[0].value();
            CHECK_NULLABLE_VARIANT_EQ(before[0], std::int32_t(0));
            CHECK_NULLABLE_VARIANT_EQ(before[1], std::uint8_t(0));

            // Mutating the element afterwards leaves the snapshot untouched.
            arr[0] = static_cast<struct_value>(const_arr[2].value());
            CHECK_NULLABLE_VARIANT_EQ(const_arr[0].value()[0], std::int32_t(2));
            CHECK_NULLABLE_VARIANT_EQ(before[0], std::int32_t(0));
            CHECK_NULLABLE_VARIANT_EQ(before[1], std::uint8_t(0));
            CHECK_FALSE(before == static_cast<struct_value>(const_arr[0].value()));
        }
    }

    TEST_CASE("struct_value")
    {
        // Two children named "item 0" and "item 1", values 0..n-1 in each (see make_struct_proxy).
        const auto make = []
        {
            return struct_array(test::make_struct_proxy<std::int32_t, std::uint8_t>(3));
        };

        SUBCASE("default construction is the empty record")
        {
            const struct_value value{};
            CHECK_EQ(value.size(), 0);
            CHECK(value.empty());
            CHECK(value.names().empty());
            CHECK(value.begin() == value.end());
            // Two empty records are equal, whatever their field count.
            CHECK(value == struct_value{});

            // An empty record is not equal to a non-empty one.
            const struct_value record = make()[0].value();
            CHECK_FALSE(value == record);
            CHECK_FALSE(record == value);
        }

        SUBCASE("element access")
        {
            const struct_value value = make()[1].value();

            CHECK_EQ(value.size(), 2);
            CHECK_FALSE(value.empty());
            CHECK_NULLABLE_VARIANT_EQ(value[0], std::int32_t(1));
            CHECK_NULLABLE_VARIANT_EQ(value[1], std::uint8_t(1));

            CHECK_NULLABLE_VARIANT_EQ(value.at(0), std::int32_t(1));
            CHECK_NULLABLE_VARIANT_EQ(value.at(1), std::uint8_t(1));
            CHECK_THROWS_AS(value.at(2), std::out_of_range);

            CHECK_NULLABLE_VARIANT_EQ(value.front(), std::int32_t(1));
            CHECK_NULLABLE_VARIANT_EQ(value.back(), std::uint8_t(1));
        }

        SUBCASE("access by name")
        {
            const struct_value value = make()[2].value();

            CHECK_NULLABLE_VARIANT_EQ(value.at("item 0"), std::int32_t(2));
            CHECK_NULLABLE_VARIANT_EQ(value.at("item 1"), std::uint8_t(2));
            CHECK_THROWS_AS(value.at("missing"), std::out_of_range);
            // A misspelled name must not fall back to a positional read.
            CHECK_THROWS_AS(value.at(""), std::out_of_range);
        }

        SUBCASE("names are owned and keep the absent-name case")
        {
            const struct_value value = make()[0].value();
            const auto& names = value.names();
            REQUIRE_EQ(names.size(), 2);
            REQUIRE(names[0].has_value());
            REQUIRE(names[1].has_value());
            CHECK_EQ(*names[0], std::string_view("item 0"));
            CHECK_EQ(*names[1], std::string_view("item 1"));

            // An unnamed child yields an engaged-empty optional, not an engaged name.
            std::vector<array> unnamed;
            unnamed.emplace_back(primitive_array<std::int32_t>{std::vector<std::int32_t>{7}});
            const struct_value unnamed_value = struct_array{unnamed}[0].value();
            REQUIRE_EQ(unnamed_value.names().size(), 1);
            CHECK_FALSE(unnamed_value.names()[0].has_value());
        }

        SUBCASE("iteration")
        {
            const struct_value value = make()[2].value();

            std::vector<array_traits::value_type> forward(value.begin(), value.end());
            REQUIRE_EQ(forward.size(), 2);
            CHECK_NULLABLE_VARIANT_EQ(forward[0], std::int32_t(2));
            CHECK_NULLABLE_VARIANT_EQ(forward[1], std::uint8_t(2));
            CHECK_EQ(forward, std::vector<array_traits::value_type>(value.cbegin(), value.cend()));

            std::vector<array_traits::value_type> reverse(value.rbegin(), value.rend());
            REQUIRE_EQ(reverse.size(), 2);
            CHECK_NULLABLE_VARIANT_EQ(reverse[0], std::uint8_t(2));
            CHECK_NULLABLE_VARIANT_EQ(reverse[1], std::int32_t(2));
            CHECK_EQ(
                reverse,
                std::vector<array_traits::value_type>(value.crbegin(), value.crend())
            );

            // The iterators are random access and indexable.
            CHECK_EQ(static_cast<std::size_t>(value.end() - value.begin()), value.size());
            CHECK_NULLABLE_VARIANT_EQ(value.begin()[1], std::uint8_t(2));
        }

        SUBCASE("equality ignores names and compares fields in order")
        {
            const struct_value lhs = make()[1].value();
            const struct_value same = make()[1].value();
            const struct_value other = make()[2].value();

            CHECK(lhs == same);
            CHECK_FALSE(lhs == other);
            CHECK_FALSE(lhs == struct_value{});

            // A record rebuilt with different names but the same field values is equal.
            std::vector<array> renamed;
            renamed.emplace_back(
                array(primitive_array<std::int32_t>(std::vector<std::int32_t>{1}))
            );
            renamed.back().set_name("renamed 0");
            renamed.emplace_back(
                array(primitive_array<std::uint8_t>(std::vector<std::uint8_t>{1}))
            );
            renamed.back().set_name("renamed 1");
            const struct_value renamed_value = struct_array{renamed}[0].value();
            CHECK_EQ(renamed_value.names()[0].value(), std::string_view("renamed 0"));
            CHECK(lhs == renamed_value);
        }

        SUBCASE("copy and move do not alias the array")
        {
            struct_array arr = make();

            const struct_value original = arr[0].value();
            struct_value copy = original;
            struct_value moved = std::move(copy);

            arr[0] = static_cast<struct_value>(arr[2].value());
            CHECK_NULLABLE_VARIANT_EQ(arr[0].value()[0], std::int32_t(2));
            CHECK_NULLABLE_VARIANT_EQ(original[0], std::int32_t(0));
            CHECK_NULLABLE_VARIANT_EQ(moved[0], std::int32_t(0));

            // Reassigning an owning value replaces its fields.
            struct_value assigned = arr[0].value();
            assigned = original;
            CHECK_NULLABLE_VARIANT_EQ(assigned[0], std::int32_t(0));
        }

        SUBCASE("assignment through an owning value keeps field count compatibility")
        {
            struct_array arr = make();
            struct_value value = arr[1].value();

            // The record is an owning snapshot: assigning it does not resize it.
            arr[1] = value;
            CHECK_NULLABLE_VARIANT_EQ(arr[1].value()[0], std::int32_t(1));
            CHECK_EQ(value.size(), 2);
        }

#if defined(__cpp_lib_format)
        SUBCASE("formatting")
        {
            const struct_value value = make()[1].value();
            const std::string formatted = std::format("{}", value);
            CHECK_EQ(formatted, "<1, 1>");

            // Same rendering through operator<<.
            std::ostringstream stream;
            stream << value;
            CHECK_EQ(stream.str(), formatted);

            // The empty record renders as an empty angle-bracket pair.
            CHECK_EQ(std::format("{}", struct_value{}), "<>");

            // No trailing separator: a single field has none.
            std::vector<array> single;
            single.emplace_back(primitive_array<std::int32_t>{std::vector<std::int32_t>{5}});
            CHECK_EQ(std::format("{}", struct_array{single}[0].value()), "<5>");

            // The view formats identically to the owning value it materializes into.
            const struct_array arr = make();
            const struct_const_reference view = arr[1].value();
            CHECK_EQ(std::format("{}", view), formatted);
            std::ostringstream view_stream;
            view_stream << view;
            CHECK_EQ(view_stream.str(), formatted);
        }
#endif

        SUBCASE("cross-type equality with a view")
        {
            struct_array arr = make();
            const struct_value value = arr[1].value();

            // Both operand orders are defined, and a view compares by field values.
            CHECK(value == arr[1].value());
            CHECK(arr[1].value() == value);
            CHECK_FALSE(value == arr[0].value());
            CHECK_FALSE(arr[0].value() == value);

            // The owning value keeps comparing equal to a fresh snapshot of its own element,
            // while the mutated element no longer matches it.
            arr[1] = static_cast<struct_value>(arr[2].value());
            CHECK_FALSE(value == arr[1].value());
            CHECK(value == value);

            // Snapshotting the untouched element 0 gives a different record.
            CHECK_FALSE(value == struct_value{arr[0].value()});
            // Element 1 now holds element 2's fields, so it differs from the original snapshot.
            CHECK_FALSE(value == struct_value{arr[1].value()});
        }
    }

    TEST_CASE("struct_const_reference aliases the array")
    {
        struct_array arr(test::make_struct_proxy<std::int32_t, std::uint8_t>(3));
        const struct_array& const_arr = arr;

        // The view reads through the children: it reflects later mutations of the element.
        const struct_const_reference view = const_arr[0].value();
        CHECK_NULLABLE_VARIANT_EQ(view[0], std::int32_t(0));

        arr[0] = static_cast<struct_value>(const_arr[2].value());
        CHECK_NULLABLE_VARIANT_EQ(view[0], std::int32_t(2));

        // A view of another element is not affected.
        const struct_const_reference untouched = const_arr[1].value();
        CHECK_NULLABLE_VARIANT_EQ(untouched[0], std::int32_t(1));

        // Views compare by field values: the view still denotes element 0, now holding <2, 2>.
        CHECK(view == const_arr[0].value());
        CHECK(view == static_cast<struct_value>(const_arr[0].value()));
        CHECK_FALSE(view == untouched);
        CHECK(const_arr[1].value() == untouched);
    }

    TEST_CASE("array_make_from_element with a struct value")
    {
        // The owning struct value can be turned into a one-element struct array; a view cannot,
        // because it does not own its fields.
        const auto make = []
        {
            return struct_array(test::make_struct_proxy<std::int32_t, std::uint8_t>(3));
        };

        SUBCASE("an engaged struct value yields a one-element struct array")
        {
            const struct_array source = make();
            const array_traits::value_type value = nullable<struct_value>(source[1].value());

            array built = array_make_from_element(value);
            REQUIRE_EQ(built.size(), 1);
            CHECK_EQ(built.data_type(), data_type::STRUCT);

            const auto element = std::get<nullable<struct_const_reference>>(std::as_const(built)[0]);
            REQUIRE(element.has_value());
            CHECK_NULLABLE_VARIANT_EQ(element.value()[0], std::int32_t(1));
            CHECK_NULLABLE_VARIANT_EQ(element.value()[1], std::uint8_t(1));
        }

        SUBCASE("a disengaged struct value yields a null element")
        {
            const array_traits::value_type value = make_nullable(struct_value{}, false);

            array built = array_make_from_element(value);
            REQUIRE_EQ(built.size(), 1);
            CHECK_FALSE(built[0].has_value());
        }

        SUBCASE("the built element detaches from the source array")
        {
            struct_array source = make();
            const array_traits::value_type value = nullable<struct_value>(source[1].value());
            array built = array_make_from_element(value);

            source[1] = static_cast<struct_value>(source[2].value());

            CHECK_NULLABLE_VARIANT_EQ(
                std::get<nullable<struct_const_reference>>(std::as_const(built)[0]).value()[0],
                std::int32_t(1)
            );
            CHECK_NULLABLE_VARIANT_EQ(source[1].value()[0], std::int32_t(2));
        }

        SUBCASE("a struct view materializes into an owning record")
        {
            // array_traits::value_type has no view alternative: the view is materialized into a
            // nullable<struct_value> when stored, so the built array owns its fields.
            const struct_array source = make();
            const array_traits::value_type view = nullable<struct_const_reference>(source[1].value());

            array built = array_make_from_element(view);
            REQUIRE_EQ(built.size(), 1);
            const auto element = std::get<nullable<struct_const_reference>>(std::as_const(built)[0]);
            REQUIRE(element.has_value());
            CHECK_NULLABLE_VARIANT_EQ(element.value()[0], std::int32_t(1));
        }

        SUBCASE("a list value is copied with its child type")
        {
            array flat(primitive_array<std::int32_t>{std::vector<std::int32_t>{1, 2}});
            const array list_array_source{
                list_array{std::move(flat), list_array::offset_from_sizes(std::vector<std::size_t>{2}), true}
            };
            const array_traits::value_type value = list_array_source[0];

            const array built = array_make_from_element(value);
            REQUIRE_EQ(built.size(), 1);
            CHECK(built[0] == list_array_source[0]);
        }

        SUBCASE("a struct value round-trips through insert")
        {
            const struct_array source = make();
            const array_traits::value_type value = nullable<struct_value>(source[2].value());

            // append_values routes through array_make_from_element, then inserts.
            array destination{make()};
            append_values(destination, std::vector<array_traits::value_type>{value});
            REQUIRE_EQ(destination.size(), 4);
            const auto appended = std::get<nullable<struct_const_reference>>(std::as_const(destination)[3]);
            REQUIRE(appended.has_value());
            CHECK_NULLABLE_VARIANT_EQ(appended.value()[0], std::int32_t(2));
            CHECK_NULLABLE_VARIANT_EQ(appended.value()[1], std::uint8_t(2));
        }
    }

    TEST_CASE("struct_array slicing")
    {
        // Rows: <0>, null, <2>, <3>, <4>
        const auto make = []
        {
            std::vector<array> children;
            children.push_back(array(primitive_array<std::int32_t>(std::vector<std::int32_t>{0, 1, 2, 3, 4})));
            return struct_array(std::move(children), std::vector<bool>{true, false, true, true, true});
        };
        const array original(make());
        const auto check_rows = [&original](const array& sliced, std::size_t start, std::size_t size)
        {
            REQUIRE_EQ(sliced.size(), size);
            for (std::size_t i = 0; i < size; ++i)
            {
                CHECK(sliced[i] == original[start + i]);
            }
        };

        SUBCASE("slice")
        {
            const array sliced = original.slice(1, 4);
            check_rows(sliced, 1, 3);
            CHECK_FALSE(sliced[0].has_value());
            const auto row = std::get<nullable<struct_const_reference>>(sliced[1]);
            CHECK_NULLABLE_VARIANT_EQ(row.value()[0], std::int32_t(2));
        }

        SUBCASE("slice_view")
        {
            check_rows(original.slice_view(2, 5), 2, 3);
        }

        SUBCASE("slice of a slice")
        {
            check_rows(original.slice(1, 5).slice(2, 4), 3, 2);
        }

        SUBCASE("slice_inplace")
        {
            array sliced = original;
            sliced.slice_inplace(2, 4);
            check_rows(sliced, 2, 2);
        }

        SUBCASE("mutable access")
        {
            struct_array source = make();
            struct_array sliced(detail::array_access::get_arrow_proxy(source).slice(2, 5));
            CHECK_NULLABLE_VARIANT_EQ(sliced[1].value()[0], std::int32_t(3));
        }

        SUBCASE("nested struct")
        {
            std::vector<array> children;
            children.push_back(original);
            const array nested(struct_array(std::move(children), true));
            const array sliced = nested.slice(2, 4);
            CHECK(sliced[0] == nested[2]);
            CHECK(sliced[1] == nested[3]);
            CHECK_FALSE(sliced[0] == nested[0]);
        }

        SUBCASE("conversion to a record batch")
        {
            std::vector<array> children;
            children.push_back(array(primitive_array<std::int32_t>(std::vector<std::int32_t>{0, 1, 2}, false, "a")));
            struct_array source(std::move(children), true);
            struct_array sliced(detail::array_access::get_arrow_proxy(source).slice(1, 3));

            const record_batch batch(std::move(sliced));

            REQUIRE_EQ(batch.nb_rows(), 2);
            CHECK_NULLABLE_VARIANT_EQ(batch.get_column(0)[0], std::int32_t(1));
            CHECK_NULLABLE_VARIANT_EQ(batch.get_column(0)[1], std::int32_t(2));
        }

        SUBCASE("inserting from a slice")
        {
            array destination(make());
            const array source = original.slice(3, 5);
            destination.insert(destination.cend(), source.cbegin(), source.cend());
            REQUIRE_EQ(destination.size(), 7);
            CHECK(destination[5] == original[3]);
            CHECK(destination[6] == original[4]);
        }
    }

    TEST_CASE("struct_array nested mutation")
    {
        const auto make_struct = [](array child)
        {
            std::vector<array> children;
            children.push_back(std::move(child));
            return struct_array(std::move(children), true);
        };
        const auto make_ints = [](std::vector<std::int32_t> values)
        {
            return array(primitive_array<std::int32_t>(std::move(values)));
        };
        const auto make_nested = [&]
        {
            return make_struct(array(make_struct(make_ints({1, 2}))));
        };

        SUBCASE("appending a null row")
        {
            struct_array arr = make_nested();
            const struct_array original = make_nested();
            arr.push_back(make_nullable(struct_value{}, false));
            REQUIRE_EQ(arr.size(), 3);
            CHECK(arr[0] == original[0]);
            CHECK(arr[1] == original[1]);
            CHECK_FALSE(arr[2].has_value());
        }

        SUBCASE("appending a default row")
        {
            struct_array arr = make_nested();
            const struct_array expected = make_struct(array(make_struct(make_ints({1, 2, 0}))));
            arr.resize(3, make_nullable(struct_value{}));
            CHECK(arr == expected);
        }

        SUBCASE("inserting in the middle")
        {
            struct_array arr = make_nested();
            const struct_array original = make_nested();
            arr.insert(std::next(arr.cbegin()), make_nullable(struct_value(original[1].value())));
            CHECK(arr == make_struct(array(make_struct(make_ints({1, 2, 2})))));
        }

        SUBCASE("appending to a big string child")
        {
            const auto make = [&](std::vector<std::string> values)
            {
                return make_struct(array(big_string_array(std::move(values))));
            };
            struct_array arr = make({"a", "b"});
            const struct_array other = make({"c"});
            arr.push_back(make_nullable(struct_value(other[0].value())));
            CHECK(arr == make({"a", "b", "c"}));
        }

        SUBCASE("inserting after a slice shorter than the children")
        {
            array arr = array(make_struct(make_ints({1, 2, 3}))).slice(0, 2);
            const array other(make_struct(make_ints({4})));
            arr.insert(arr.cend(), other.cbegin(), other.cend());
            CHECK(arr == array(make_struct(make_ints({1, 2, 4}))));
        }

        SUBCASE("inserting a view of the array into itself")
        {
            array arr(make_nested());
            const array source = arr.view();
            arr.insert(arr.cend(), source.cbegin(), source.cend());
            CHECK(arr == array(make_struct(array(make_struct(make_ints({1, 2, 1, 2}))))));
        }

        SUBCASE("inserting a view of an array without any buffer into itself")
        {
            array arr(make_struct(array(null_array(2))));
            const array source = arr.view();
            arr.insert(arr.cend(), source.cbegin(), source.cend());
            CHECK(arr == array(make_struct(array(null_array(4)))));
        }
    }

    TEST_CASE_TEMPLATE("struct[T, uint8]", T, std::uint8_t, std::int32_t, float32_t, float64_t)
    {
        using inner_scalar_type = T;
        // using inner_nullable_type = nullable<inner_scalar_type>;

        // number of elements in the struct array
        const std::size_t n = 4;
        const std::size_t n2 = 3;

        // create a struct array
        arrow_proxy proxy = test::make_struct_proxy<inner_scalar_type, uint8_t>(n);
        struct_array struct_arr(std::move(proxy));
        REQUIRE(struct_arr.size() == n);

        SUBCASE("copy")
        {
#ifdef SPARROW_TRACK_COPIES
            copy_tracker::reset(copy_tracker::key<struct_array>());
#endif
            struct_array struct_arr2(struct_arr);
            CHECK_EQ(struct_arr, struct_arr2);
#ifdef SPARROW_TRACK_COPIES
            CHECK_EQ(copy_tracker::count(copy_tracker::key<struct_array>()), 1);
#endif

            struct_array struct_arr3(test::make_struct_proxy<inner_scalar_type, uint8_t>(n2));
            CHECK_NE(struct_arr3, struct_arr);
            struct_arr3 = struct_arr;
            CHECK_EQ(struct_arr3, struct_arr);
        }

        SUBCASE("move")
        {
            struct_array struct_arr2(struct_arr);
            struct_array struct_arr3(std::move(struct_arr2));
            CHECK_EQ(struct_arr3, struct_arr);

            struct_array struct_arr4(test::make_struct_proxy<inner_scalar_type, uint8_t>(n2));
            CHECK_NE(struct_arr4, struct_arr);
            struct_arr4 = std::move(struct_arr3);
            CHECK_EQ(struct_arr4, struct_arr);
        }

        SUBCASE("operator[]")
        {
            for (std::size_t i = 0; i < n; ++i)
            {
                auto val = struct_arr[i];
                REQUIRE(val.has_value());
                auto struct_val = val.value();
                REQUIRE_EQ(struct_val.size(), 2);

                auto val0_variant = struct_val[0];
                auto val1_variant = struct_val[1];

                REQUIRE(val0_variant.has_value());
                REQUIRE(val1_variant.has_value());

                // using const_scalar_ref = const inner_scalar_type&;
                using nullable_inner_scalar_type = nullable<const inner_scalar_type&, bool>;
                using nullable_uint8_t = nullable<const std::uint8_t&, bool>;

                // visit the variant
                std::visit(
                    [&i](auto&& val0)
                    {
                        if constexpr (std::is_same_v<std::decay_t<decltype(val0)>, nullable_inner_scalar_type>)
                        {
                            CHECK_EQ(val0.value(), static_cast<inner_scalar_type>(i));
                        }
                        else
                        {
                            FAIL("unexpected type");
                        }
                    },
                    val0_variant
                );

                std::visit(
                    [&i](auto&& val1)
                    {
                        if constexpr (std::is_same_v<std::decay_t<decltype(val1)>, nullable_uint8_t>)
                        {
                            CHECK_EQ(val1.value(), static_cast<inner_scalar_type>(i));
                        }
                        else
                        {
                            FAIL("unexpected type");
                        }
                    },
                    val1_variant
                );
            }
        }

        SUBCASE("at")
        {
            for (std::size_t i = 0; i < n; ++i)
            {
                auto val = struct_arr[i];
                REQUIRE(val.has_value());
                auto struct_val = val.value();
                REQUIRE_EQ(struct_val.size(), 2);

                auto val0_variant = struct_val.at(0);
                auto val1_variant = struct_val.at(1);

                REQUIRE(val0_variant.has_value());
                REQUIRE(val1_variant.has_value());

                // using const_scalar_ref = const inner_scalar_type&;
                using nullable_inner_scalar_type = nullable<const inner_scalar_type&, bool>;
                using nullable_uint8_t = nullable<const std::uint8_t&, bool>;

                // visit the variant
                std::visit(
                    [&i](auto&& val0)
                    {
                        if constexpr (std::is_same_v<std::decay_t<decltype(val0)>, nullable_inner_scalar_type>)
                        {
                            CHECK_EQ(val0.value(), static_cast<inner_scalar_type>(i));
                        }
                        else
                        {
                            FAIL("unexpected type");
                        }
                    },
                    val0_variant
                );

                std::visit(
                    [&i](auto&& val1)
                    {
                        if constexpr (std::is_same_v<std::decay_t<decltype(val1)>, nullable_uint8_t>)
                        {
                            CHECK_EQ(val1.value(), static_cast<inner_scalar_type>(i));
                        }
                        else
                        {
                            FAIL("unexpected type");
                        }
                    },
                    val1_variant
                );
            }
        }

        SUBCASE("at outside bounds")
        {
            auto val = struct_arr[0];
            REQUIRE(val.has_value());
            auto struct_val = val.value();
            REQUIRE_EQ(struct_val.size(), 2);
            CHECK_THROWS_AS(struct_val.at(2), std::out_of_range);
            CHECK_THROWS_AS(struct_val.at(100), std::out_of_range);
        }

        SUBCASE("operator==(struct_value, struct_value)")
        {
            CHECK(struct_arr[0] == struct_arr[0]);
            CHECK(struct_arr[0] != struct_arr[1]);
        }

        SUBCASE("consistency")
        {
            test::generic_consistency_test(struct_arr);
        }

        SUBCASE("add_child")
        {
            primitive_array<std::int16_t> new_child(
                {{std::int16_t(90), std::int16_t(91), std::int16_t(92), std::int16_t(93)}, true, "new_child"}
            );
            struct_arr.add_child(std::move(new_child));
            CHECK_EQ(struct_arr.children_count(), 3);
            CHECK_EQ(struct_arr.names().back(), "new_child");
            CHECK_NULLABLE_VARIANT_EQ(struct_arr[0].value().at(2), std::int16_t(90));
        }

        SUBCASE("set_child")
        {
            primitive_array<std::int16_t> new_child(
                {{std::int16_t(90), std::int16_t(91), std::int16_t(92), std::int16_t(93)}, true, "new_child"}
            );
            struct_arr.set_child(std::move(new_child), 1);
            CHECK_EQ(struct_arr.children_count(), 2);
            CHECK_EQ(struct_arr.names().back(), "new_child");
            CHECK_NULLABLE_VARIANT_EQ(struct_arr[0].value().at(1), std::int16_t(90));
        }

        SUBCASE("pop_children")
        {
            struct_arr.pop_children(1);
            CHECK_EQ(struct_arr.children_count(), 1);
        }

#if defined(__cpp_lib_format)
        SUBCASE("formatting")
        {
            const std::string formatted = std::format("{}", struct_arr);
            constexpr std::string_view expected = "|item 0|item 1|\n"
                                                  "---------------\n"
                                                  "|     0|     0|\n"
                                                  "|     1|     1|\n"
                                                  "|     2|     2|\n"
                                                  "|     3|     3|\n"
                                                  "---------------";
            CHECK_EQ(formatted, expected);

            // operator<< goes through the same formatter.
            std::ostringstream stream;
            stream << struct_arr;
            CHECK_EQ(stream.str(), formatted);

            // A null element formats as an empty cell (ref.has_value() == false).
            struct_array with_null = struct_arr;
            with_null[1] = nullval;
            const std::string with_null_formatted = std::format("{}", with_null);
            CHECK_NE(with_null_formatted, formatted);
        }
#endif

        SUBCASE("struct_value iterators")
        {
            // Get a struct_value from the array
            auto val = struct_arr[0];
            REQUIRE(val.has_value());
            auto struct_val = val.value();
            REQUIRE_EQ(struct_val.size(), 2);

            // begin() and end() iteration
            int count1 = 0;
            for (auto it = struct_val.begin(); it != struct_val.end(); ++it)
            {
                CHECK(it->has_value());
                ++count1;
            }
            CHECK_EQ(count1, 2);

            // cbegin() and cend() iteration
            int count2 = 0;
            for (auto it = struct_val.cbegin(); it != struct_val.cend(); ++it)
            {
                CHECK(it->has_value());
                ++count2;
            }
            CHECK_EQ(count2, 2);

            // Range-based for loop
            int count3 = 0;
            for (const auto& elem : struct_val)
            {
                CHECK(elem.has_value());
                ++count3;
            }
            CHECK_EQ(count3, 2);
        }

        SUBCASE("struct_value begin/end iteration")
        {
            auto val = struct_arr[2];
            REQUIRE(val.has_value());
            auto struct_val = val.value();
            REQUIRE_EQ(struct_val.size(), 2);
            int i = 0;
            for (auto it = struct_val.begin(); it != struct_val.end(); ++it, ++i)
            {
                if (i == 0)
                {
                    CHECK_NULLABLE_VARIANT_EQ(*it, static_cast<inner_scalar_type>(2));
                }
                else if (i == 1)
                {
                    CHECK_NULLABLE_VARIANT_EQ(*it, static_cast<std::uint8_t>(2));
                }
            }
            CHECK_EQ(i, 2);
        }

        SUBCASE("struct_value cbegin/cend iteration")
        {
            auto val = struct_arr[2];
            REQUIRE(val.has_value());
            auto struct_val = val.value();
            REQUIRE_EQ(struct_val.size(), 2);
            int i = 0;
            for (auto it = struct_val.cbegin(); it != struct_val.cend(); ++it, ++i)
            {
                if (i == 0)
                {
                    CHECK_NULLABLE_VARIANT_EQ(*it, static_cast<inner_scalar_type>(2));
                }
                else if (i == 1)
                {
                    CHECK_NULLABLE_VARIANT_EQ(*it, static_cast<std::uint8_t>(2));
                }
            }
            CHECK_EQ(i, 2);
        }

        SUBCASE("struct_value range-based for loop")
        {
            auto val = struct_arr[2];
            REQUIRE(val.has_value());
            auto struct_val = val.value();
            REQUIRE_EQ(struct_val.size(), 2);
            int i = 0;
            for (const auto& elem : struct_val)
            {
                if (i == 0)
                {
                    CHECK_NULLABLE_VARIANT_EQ(elem, static_cast<inner_scalar_type>(2));
                }
                else if (i == 1)
                {
                    CHECK_NULLABLE_VARIANT_EQ(elem, static_cast<std::uint8_t>(2));
                }
                ++i;
            }
            CHECK_EQ(i, 2);
        }
    }
}
