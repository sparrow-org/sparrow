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

#include <atomic>
#include <vector>

#include "sparrow/array.hpp"
#include "sparrow/debug/copy_tracker.hpp"
#include "sparrow/map_array.hpp"
#include "sparrow/null_array.hpp"
#include "sparrow/primitive_array.hpp"
#include "sparrow/struct_array.hpp"
#include "sparrow/variable_size_binary_array.hpp"

#include "doctest/doctest.h"
#include "test_utils.hpp"

namespace sparrow
{
    namespace test
    {
        static const std::vector<std::string> keys =
            {"Dark Knight", "Dark Knight", "Meet the Parents", "Superman", "Meet the Parents", "Superman"};
        static const std::vector<int> items = {10, 8, 4, 5, 10, 0};
        static const std::vector<std::size_t> sizes = {1, 3, 0, 2};  //{ 0, 1, 4, 4, 6};
        static const std::unordered_set<std::size_t> where_nulls{2};

        struct map_array_underlying
        {
            array flat_keys;
            array flat_items;
            map_array::offset_buffer_type offsets;

            map_array_underlying()
                : flat_keys(string_array(keys))
                , flat_items(primitive_array<int>(items, where_nulls))
                , offsets(map_array::offset_from_sizes(sizes))
            {
            }
        };

        void check_array(const map_array& map_arr)
        {
            // check the size
            REQUIRE_EQ(map_arr.size(), sizes.size());

            // check the sizes
            for (std::size_t i = 0; i < sizes.size(); ++i)
            {
                if (where_nulls.contains(i))
                {
                    continue;
                }
                CHECK_EQ(map_arr[i].value().size(), sizes[i]);
            }

            // Check the values
            std::size_t flat_index = 0;
            for (std::size_t i = 0; i < sizes.size(); ++i)
            {
                if (where_nulls.contains(i))
                {
                    continue;
                }
                auto m = map_arr[i];
                for (const auto& v : m.value())
                {
                    CHECK_NULLABLE_VARIANT_EQ(v.first, std::string_view(keys[flat_index]));
                    if (v.second.has_value())
                    {
                        CHECK_NULLABLE_VARIANT_EQ(v.second, items[flat_index]);
                    }
                    ++flat_index;
                }
            }

            CHECK(detail::array_access::get_arrow_proxy(map_arr).flags().contains(ArrowFlag::MAP_KEYS_SORTED));
        }

        map_array make_map_array()
        {
            map_array_underlying mau;
            return map_array(
                std::move(mau.flat_keys),
                std::move(mau.flat_items),
                std::move(mau.offsets),
                where_nulls
            );
        }
    }

    TEST_SUITE("map_array")
    {
        static_assert(is_map_array_v<map_array>);

        TEST_CASE("constructors")
        {
            test::map_array_underlying mau;

            SUBCASE("from children arrays, offset and ...")
            {
                SUBCASE("... validity bitmap")
                {
                    map_array arr(
                        std::move(mau.flat_keys),
                        std::move(mau.flat_items),
                        std::move(mau.offsets),
                        test::where_nulls
                    );
                    test::check_array(arr);
                }

                SUBCASE("... nullable == true")
                {
                    map_array arr(std::move(mau.flat_keys), std::move(mau.flat_items), std::move(mau.offsets), true);
                    test::check_array(arr);
                }

                SUBCASE("... nullable == false")
                {
                    map_array arr(std::move(mau.flat_keys), std::move(mau.flat_items), std::move(mau.offsets), false);
                    test::check_array(arr);
                }
            }
        }

        TEST_CASE("copy")
        {
            test::map_array_underlying mau;
            map_array arr(
                std::move(mau.flat_keys),
                std::move(mau.flat_items),
                std::move(mau.offsets),
                test::where_nulls
            );

            map_array arr2(arr);
            CHECK_EQ(arr, arr2);

            const std::vector<std::string> keys2 = {"John", "Peter", "Paul"};
            const std::vector<int> items2 = {3, 2, 5};
            const std::vector<std::size_t> sizes2 = {2, 1};

            map_array arr3(
                array(string_array(keys2)),
                array(primitive_array<int>(items2)),
                map_array::offset_from_sizes(sizes2)
            );
            arr = arr3;
            CHECK_EQ(arr, arr3);
            CHECK_NE(arr, arr2);

            CHECK(detail::array_access::get_arrow_proxy(arr).flags().contains(ArrowFlag::MAP_KEYS_SORTED));
        }

        TEST_CASE("move")
        {
            test::map_array_underlying mau;
            map_array arr(
                std::move(mau.flat_keys),
                std::move(mau.flat_items),
                std::move(mau.offsets),
                test::where_nulls
            );

            map_array arr2(arr);
            map_array arr3(std::move(arr2));
            CHECK_EQ(arr3, arr);

            const std::vector<std::string> keys2 = {"John", "Peter", "Paul"};
            const std::vector<int> items2 = {3, 2, 5};
            const std::vector<std::size_t> sizes2 = {2, 1};

            map_array arr4(
                array(string_array(keys2)),
                array(primitive_array<int>(items2)),
                map_array::offset_from_sizes(sizes2)
            );
            CHECK_NE(arr4, arr);
            arr4 = std::move(arr3);
            CHECK_EQ(arr4, arr);
        }

        TEST_CASE("consistency")
        {
            test::map_array_underlying mau;
            map_array arr(
                std::move(mau.flat_keys),
                std::move(mau.flat_items),
                std::move(mau.offsets),
                test::where_nulls
            );
            test::generic_consistency_test(arr);
        }

        TEST_CASE("mutation")
        {
            map_array arr = test::make_map_array();
            map_array source = test::make_map_array();
            const auto inserted_map = source[1].value();

            arr.insert(arr.cbegin() + 1, make_nullable(inserted_map));
            REQUIRE_EQ(arr.size(), 5);
            CHECK_EQ(arr.raw_keys_array()->get_arrow_proxy().length(), 9);
            CHECK_EQ(detail::array_access::get_arrow_proxy(arr).buffers()[1].size() / sizeof(std::int32_t), 6);
            CHECK_EQ(detail::array_access::get_arrow_proxy(arr).flags().contains(ArrowFlag::MAP_KEYS_SORTED), true);

            arr.erase(arr.cbegin() + 1);
            CHECK_EQ(arr.size(), 4);
            CHECK_EQ(arr.raw_keys_array()->get_arrow_proxy().length(), 6);

            arr.insert(arr.cend(), make_nullable(map_value{}));
            arr.insert(arr.cend(), make_nullable(map_value{}, false));
            REQUIRE_EQ(arr.size(), 6);
            CHECK(arr[4].has_value());
            CHECK_EQ(arr[4].value().size(), 0);
            CHECK_FALSE(arr[5].has_value());

            arr.resize(8, make_nullable(map_value{}));
            CHECK_EQ(arr.size(), 8);
            CHECK(arr[7].has_value());
            CHECK_EQ(arr[7].value().size(), 0);
            arr.resize(4, make_nullable(map_value{}, false));
            CHECK_EQ(arr.size(), 4);

            array erased_target(test::make_map_array());
            array erased_source(test::make_map_array());
            erased_target.insert(
                erased_target.cend(),
                erased_source.cbegin(),
                erased_source.cbegin() + 1
            );
            CHECK_EQ(erased_target.size(), 5);
        }

        TEST_CASE("in-place element assignment")
        {
            map_array arr = test::make_map_array();

            // Replace map 0 ({"Dark Knight": 10}) with map 1 (3 entries).
            arr[0] = arr[1];
            REQUIRE(arr[0].has_value());
            CHECK_EQ(arr[0].value().size(), 3);
            CHECK(arr[0].value().contains(make_nullable<std::string>("Meet the Parents")));
            CHECK_EQ(arr.size(), 4);
            CHECK_EQ(arr.raw_keys_array()->get_arrow_proxy().length(), 8);

            // Replace a map with a map from another array.
            map_array source = test::make_map_array();
            arr[3] = source[1];
            CHECK_EQ(arr[3].value().size(), 3);
            CHECK(arr[3].value().contains(make_nullable<std::string>("Superman")));

            // Assigning null and assigning a value again.
            arr[1] = nullval;
            CHECK_FALSE(arr[1].has_value());
            arr[1] = arr[0];
            CHECK(arr[1].has_value());
            CHECK_EQ(arr[1].value().size(), 3);

            // Assigning a borrowed map value.
            const map_value borrowed = arr[3].value();
            arr[0] = borrowed;
            CHECK_EQ(arr[0].value().size(), 3);
            CHECK(arr[0].value().contains(make_nullable<std::string>("Superman")));

            // The map reference forwards the read API.
            const auto map0 = arr[0].value();
            CHECK(map0.contains(make_nullable<std::string>("Superman")));
            CHECK_EQ(std::distance(map0.begin(), map0.end()), 3);
        }

        TEST_CASE("non-const iteration yields mutable proxies")
        {
            map_array arr = test::make_map_array();
            std::size_t null_count = 0;
            for (auto element : arr)
            {
                if (!element.has_value())
                {
                    ++null_count;
                }
            }
            CHECK_EQ(null_count, 1);

            auto it = arr.begin();
            *it = arr[1];
            CHECK_EQ(arr[0].value().size(), 3);
            CHECK(arr[0].value().contains(make_nullable<std::string>("Meet the Parents")));
        }

        TEST_CASE("mutable references preserve lookup and iteration after replacement")
        {
            map_array arr = test::make_map_array();
            auto saved = arr[1].value();
            auto copied = saved;
            auto moved = std::move(copied);
            CHECK(saved == moved);
            CHECK(saved == static_cast<map_value>(moved));
            CHECK_FALSE(saved.empty());
            CHECK_NULLABLE_VARIANT_EQ(saved[std::string("Dark Knight")], 8);
            CHECK_FALSE(saved.at(std::string("Meet the Parents")).has_value());
            CHECK_THROWS_AS(saved.at(std::string("Joker")), std::out_of_range);
            CHECK_THROWS_AS(saved[std::string("Joker")], std::out_of_range);
            CHECK(saved.find(std::string("Joker")) == saved.end());
            CHECK_EQ(saved.cend() - saved.cbegin(), 3);
            CHECK_NULLABLE_VARIANT_EQ(saved.cbegin()->first, std::string_view("Dark Knight"));
            CHECK_NULLABLE_VARIANT_EQ((saved.cend() - 1)->first, std::string_view("Superman"));

            auto reverse = saved.rbegin();
            for (const std::string_view key : {"Superman", "Meet the Parents", "Dark Knight"})
            {
                REQUIRE(reverse != saved.rend());
                CHECK_NULLABLE_VARIANT_EQ(reverse->first, key);
                ++reverse;
            }
            CHECK(reverse == saved.rend());
            CHECK_NULLABLE_VARIANT_EQ(saved.crbegin()->first, std::string_view("Superman"));
            CHECK_NULLABLE_VARIANT_EQ((saved.crend() - 1)->first, std::string_view("Dark Knight"));

            // Assignment refreshes the assigned reference; the other references are invalidated.
            saved = arr[0].value();
            CHECK(saved == arr[0].value());
            CHECK_EQ(saved.size(), 1);
            CHECK_NULLABLE_VARIANT_EQ(saved.at(std::string("Dark Knight")), 10);
            saved = map_value{};
            CHECK(saved.empty());
            CHECK(saved.begin() == saved.end());
            CHECK(saved.crbegin() == saved.crend());
            CHECK(arr[1].value().empty());
            CHECK_FALSE(saved == arr[0].value());
            auto replacement = arr[0].value();
            saved = std::move(replacement);
            CHECK_NULLABLE_VARIANT_EQ(saved.at(std::string("Dark Knight")), 10);
            CHECK_NULLABLE_VARIANT_EQ(arr[0].value().at(std::string("Dark Knight")), 10);
        }

        TEST_CASE("concurrent reads through a shared map_reference")
        {
            map_array arr = test::make_map_array();
            const auto element = arr[1];
            const auto& shared = element.value();

            std::atomic<std::size_t> mismatches{0};
            test::run_concurrently(
                [&](int)
                {
                    for (int i = 0; i < 1000; ++i)
                    {
                        if (shared.size() != 3 || !shared.contains(std::string("Superman"))
                            || shared.begin() == shared.end())
                        {
                            ++mismatches;
                        }
                    }
                }
            );
            CHECK_EQ(mismatches.load(), 0);
        }

        TEST_CASE("cleared maps retain their schema and accept new entries")
        {
            map_array arr = test::make_map_array();
            const map_array source = test::make_map_array();
            const auto next = arr.erase(arr.cbegin(), arr.cend());
            CHECK(next == arr.end());
            CHECK(arr.empty());
            CHECK_EQ(arr.raw_keys_array()->get_arrow_proxy().length(), 0);
            CHECK_EQ(arr.raw_items_array()->get_arrow_proxy().length(), 0);
            arr.push_back(source[1]);
            REQUIRE_EQ(arr.size(), 1);
            CHECK_NULLABLE_VARIANT_EQ(arr[0].value().at(std::string("Superman")), 5);
            arr.resize(3, source[0]);
            REQUIRE_EQ(arr.size(), 3);
            CHECK_NULLABLE_VARIANT_EQ(arr[1].value().at(std::string("Dark Knight")), 10);
            CHECK_NULLABLE_VARIANT_EQ(arr[2].value().at(std::string("Dark Knight")), 10);
            arr.resize(0, source[0]);
            CHECK(arr.empty());
            arr.push_back(source[0]);
            REQUIRE_EQ(arr.size(), 1);
            CHECK_NULLABLE_VARIANT_EQ(arr[0].value().at(std::string("Dark Knight")), 10);
        }

        TEST_CASE("in-place element assignment edge cases")
        {
            SUBCASE("rejects mutations of sliced arrays")
            {
                map_array source = test::make_map_array();
                map_array sliced(detail::array_access::get_arrow_proxy(source).slice(1, 3));

                CHECK_THROWS_AS(sliced.set_value(0, source[0].value()), std::logic_error);
                CHECK_THROWS_AS(sliced[0] = source[0], std::logic_error);
            }

            SUBCASE("rejects mutations of unsorted maps")
            {
                map_array unsorted(
                    array(string_array{std::vector<std::string>{"b", "a"}}),
                    array(primitive_array<std::int32_t>{std::vector<std::int32_t>{1, 2}}),
                    map_array::offset_from_sizes(std::vector<std::size_t>{2, 0})
                );
                CHECK_THROWS_AS(unsorted.set_value(0, map_value{}), std::invalid_argument);
                CHECK_THROWS_AS(unsorted[0] = unsorted[1], std::invalid_argument);
            }

#ifdef SPARROW_TRACK_COPIES
            SUBCASE("replacing an element does not copy the array")
            {
                map_array arr = test::make_map_array();
                copy_tracker::reset(copy_tracker::key<map_array>());
                arr[0] = arr[1];
                CHECK_EQ(copy_tracker::count(copy_tracker::key<map_array>()), 0);
                CHECK_EQ(arr[0].value().size(), 3);
            }
#endif

            SUBCASE("assigned proxy reads the current offsets after replacement")
            {
                map_array arr = test::make_map_array();
                auto first = arr[0].value();
                first = arr[1].value();
                CHECK_EQ(first.size(), 3);
                CHECK(first.contains(make_nullable<std::string>("Superman")));
                CHECK_EQ(std::distance(first.begin(), first.end()), 3);
                auto last = arr[3].value();
                CHECK_EQ(last.size(), 2);
                CHECK_NULLABLE_VARIANT_EQ(last.at(make_nullable<std::string>("Meet the Parents")), 10);
                first = last;
                CHECK_EQ(first.size(), 2);
                CHECK_EQ(arr[0].value().size(), 2);
                CHECK_NULLABLE_VARIANT_EQ(arr[0].value().at(make_nullable<std::string>("Meet the Parents")), 10);
            }

            SUBCASE("failed replacement leaves entries, offsets and validity unchanged")
            {
                map_array arr = test::make_map_array();
                const map_array original = arr;
                SUBCASE("incompatible mapped type")
                {
                    map_array donor(
                        array(string_array(std::vector<std::string>{"a"})),
                        array(string_array(std::vector<std::string>{"wrong type"})),
                        map_array::offset_from_sizes(std::vector<std::size_t>{1})
                    );
                    CHECK_THROWS_AS(arr[0] = donor[0], std::invalid_argument);
                }
                SUBCASE("incompatible key type")
                {
                    map_array donor(
                        array(primitive_array<int>(std::vector<int>{1})),
                        array(primitive_array<int>(std::vector<int>{42})),
                        map_array::offset_from_sizes(std::vector<std::size_t>{1})
                    );
                    CHECK_THROWS_AS(arr[0] = donor[0], std::invalid_argument);
                }
                SUBCASE("replacement keys are not strictly increasing")
                {
                    map_array donor(
                        array(string_array(std::vector<std::string>{"b", "a"})),
                        array(primitive_array<int>(std::vector<int>{1, 2})),
                        map_array::offset_from_sizes(std::vector<std::size_t>{2})
                    );
                    CHECK_THROWS_AS(arr[0] = donor[0], std::invalid_argument);
                }
                SUBCASE("replacement contains duplicate keys")
                {
                    map_array donor(
                        array(string_array(std::vector<std::string>{"a", "a"})),
                        array(primitive_array<int>(std::vector<int>{1, 2})),
                        map_array::offset_from_sizes(std::vector<std::size_t>{2})
                    );
                    CHECK_THROWS_AS(arr[0] = donor[0], std::invalid_argument);
                }
                CHECK_EQ(arr, original);
                CHECK_EQ(arr.raw_keys_array()->get_arrow_proxy().length(), 6);
                CHECK_EQ(arr.raw_items_array()->get_arrow_proxy().length(), 6);
                CHECK_FALSE(arr[2].has_value());
            }

            SUBCASE("offset-zero borrowed view cannot replace its children")
            {
                map_array owner = test::make_map_array();
                const map_array original = owner;
                map_array view(detail::array_access::get_arrow_proxy(owner).view());
                CHECK_THROWS_AS(view.set_value(0, owner[1].value()), arrow_proxy_exception);
                CHECK_EQ(owner, original);
                CHECK_EQ(view, original);
            }

            SUBCASE("replacement keeps entry lengths and null flags consistent")
            {
                map_array arr = test::make_map_array();
                arr[0] = arr[1];
                const auto& proxy = detail::array_access::get_arrow_proxy(arr);
                CHECK_EQ(proxy.children()[0].length(), 8);
                CHECK_EQ(arr.raw_keys_array()->get_arrow_proxy().length(), 8);
                CHECK_EQ(arr.raw_items_array()->get_arrow_proxy().length(), 8);
                CHECK_FALSE(arr[2].has_value());
                arr[2] = arr[0];
                CHECK(arr[2].has_value());
                CHECK_EQ(arr[2].value().size(), 3);
                CHECK_EQ(proxy.children()[0].length(), 11);
                arr.set_value(0, map_value{});
                CHECK(arr[0].has_value());
                CHECK(arr[0].value().empty());
                CHECK_EQ(proxy.children()[0].length(), 8);
            }

            SUBCASE("rebuilding entries preserves schema names")
            {
                map_array arr = test::make_map_array();
                auto& proxy = detail::array_access::get_arrow_proxy(arr);
                proxy.set_name("maps");
                arr.raw_keys_array()->get_arrow_proxy().set_name("keys");
                arr.raw_items_array()->get_arrow_proxy().set_name("values");
                arr[0] = arr[1];
                CHECK_EQ(proxy.name().value(), "maps");
                CHECK_EQ(proxy.children()[0].children()[0].name().value(), "keys");
                CHECK_EQ(proxy.children()[0].children()[1].name().value(), "values");
            }
        }

        TEST_CASE("mutation edge cases")
        {
            SUBCASE("zero-count insertion and empty erasure are no-ops")
            {
                map_array arr = test::make_map_array();
                const auto original_size = arr.size();

                arr.insert(arr.cbegin() + 1, make_nullable(map_value{}), 0);
                arr.erase(arr.cbegin() + 1, arr.cbegin() + 1);

                CHECK_EQ(arr.size(), original_size);
            }

            SUBCASE("rejects mutations of sliced arrays")
            {
                map_array source = test::make_map_array();
                map_array sliced(detail::array_access::get_arrow_proxy(source).slice(1, 3));

                CHECK_THROWS_AS(sliced.insert(sliced.cbegin(), make_nullable(map_value{})), std::logic_error);
                CHECK_THROWS_AS(sliced.erase(sliced.cbegin()), std::logic_error);
            }

            SUBCASE("rejects mutations of unsorted maps")
            {
                map_array unsorted(
                    array(string_array{std::vector<std::string>{"b", "a"}}),
                    array(primitive_array<std::int32_t>{std::vector<std::int32_t>{1, 2}}),
                    map_array::offset_from_sizes(std::vector<std::size_t>{2, 0})
                );

                CHECK_FALSE(
                    detail::array_access::get_arrow_proxy(unsorted).flags().contains(ArrowFlag::MAP_KEYS_SORTED)
                );
                CHECK_THROWS_AS(
                    unsorted.insert(unsorted.cend(), make_nullable(map_value{})),
                    std::invalid_argument
                );
                CHECK_THROWS_AS(unsorted.erase(unsorted.cbegin()), std::invalid_argument);
            }
        }

        TEST_CASE("map_value")
        {
            test::map_array_underlying mau;
            map_array arr(
                std::move(mau.flat_keys),
                std::move(mau.flat_items),
                std::move(mau.offsets),
                test::where_nulls
            );

            SUBCASE("access")
            {
                std::size_t flat_index = 0;
                for (std::size_t i = 0; i < arr.size(); ++i)
                {
                    if (test::where_nulls.contains(i))
                    {
                        continue;
                    }
                    auto m = arr[i].value();

                    auto it = m.cbegin();
                    for (std::size_t j = 0; j < m.size(); ++j)
                    {
                        auto k = test::keys[flat_index];
                        CHECK_EQ(m[k], m.at(k));
                        CHECK_EQ(m[k], it->second);
                        ++flat_index;
                        ++it;
                    }
                }

                auto m = arr[0].value();
                CHECK_THROWS_AS(m[std::string("Batman")], std::out_of_range);
            }

            SUBCASE("find")
            {
                auto m = arr[1].value();
                auto iter = m.find(std::string("Superman"));
                CHECK_EQ(iter, m.begin() + 2);

                auto not_found = m.find(std::string("Joker"));
                CHECK_EQ(not_found, m.end());
            }

            SUBCASE("contains")
            {
                auto m = arr[1].value();
                CHECK(m.contains(std::string("Superman")));
                CHECK(!m.contains(std::string("Joker")));
            }

            SUBCASE("lookup with a key of another integer type")
            {
                map_array int_keys_arr(
                    array(primitive_array<std::int64_t>(std::vector<std::int64_t>{1, 2, 3})),
                    array(primitive_array<std::int32_t>(std::vector<std::int32_t>{10, 20, 30})),
                    map_array::offset_from_sizes(std::vector<std::size_t>{3})
                );
                const auto int_map = int_keys_arr[0].value();
                const array_traits::value_type key = nullable<std::int32_t>(2);
                const array_traits::value_type missing_key = nullable<std::int32_t>(4);
                CHECK(int_map.contains(key));
                CHECK_EQ(int_map.find(key), int_map.begin() + 1);
                CHECK_FALSE(int_map.contains(missing_key));
            }
        }

#if defined(__cpp_lib_format)
        TEST_CASE("formatting")
        {
            test::map_array_underlying mau;
            map_array arr(
                std::move(mau.flat_keys),
                std::move(mau.flat_items),
                std::move(mau.offsets),
                test::where_nulls
            );
            const std::string formatted = std::format("{}", arr);
            constexpr std::string_view
                expected = "Map [name=nullptr | size=4] <<Dark Knight: 10, >, <Dark Knight: 8, Meet the Parents: null, Superman: 5, >, null, <Meet the Parents: 10, Superman: 0, >>";
            CHECK_EQ(formatted, expected);

            const auto element = arr[0];
            CHECK_EQ(std::format("{}", element.value()), "<Dark Knight: 10, >");
            CHECK_EQ(std::format("{}", element), "<Dark Knight: 10, >");
            CHECK_EQ(std::format("{}", arr[2]), "null");
            const array erased(&arr);
            CHECK_EQ(std::format("{}", erased), expected);

            arr[0] = arr[1];
            CHECK_EQ(std::format("{}", arr[0].value()), "<Dark Knight: 8, Meet the Parents: null, Superman: 5, >");
        }
#endif
    }
}

namespace sparrow
{
    TEST_SUITE("nested mutation memory safety")
    {
        namespace
        {
            map_array make_int_map()
            {
                return map_array(
                    array(primitive_array<std::int32_t>(std::vector<std::int32_t>{1, 2})),
                    array(primitive_array<std::int32_t>(std::vector<std::int32_t>{3, 4})),
                    map_array::offset_from_sizes(std::vector<std::size_t>{1, 1}),
                    true
                );
            }
        }

        TEST_CASE("inserting several map rows")
        {
            map_array arr = make_int_map();
            const map_array other = make_int_map();
            std::vector<map_array::value_type> rows;
            rows.push_back(make_nullable(map_value(other[0].value())));
            rows.push_back(make_nullable(map_value(other[1].value())));
            arr.insert(arr.cend(), rows.begin(), rows.end());
            REQUIRE_EQ(arr.size(), 4);
            CHECK(arr[2] == other[0]);
            CHECK(arr[3] == other[1]);
        }

        TEST_CASE("inserting map rows with a null into a map without null")
        {
            map_array arr = make_int_map();
            const map_array other = make_int_map();
            std::vector<map_array::value_type> rows;
            rows.push_back(make_nullable(map_value(other[0].value())));
            rows.push_back(make_nullable(map_value(other[1].value()), false));
            arr.insert(std::next(arr.cbegin()), rows.begin(), rows.end());
            REQUIRE_EQ(arr.size(), 4);
            CHECK_EQ(arr.null_count(), 1);
            CHECK(arr[0] == other[0]);
            CHECK(arr[1] == other[0]);
            CHECK_FALSE(arr[2].has_value());
            CHECK(arr[3] == other[1]);
        }

        TEST_CASE("inserting several map rows with a null in the middle")
        {
            // Rows: valid, null.
            map_array arr(
                array(primitive_array<std::int32_t>(std::vector<std::int32_t>{1, 2})),
                array(primitive_array<std::int32_t>(std::vector<std::int32_t>{3, 4})),
                map_array::offset_from_sizes(std::vector<std::size_t>{1, 1}),
                std::vector<bool>{true, false}
            );
            const map_array other = make_int_map();
            std::vector<map_array::value_type> rows;
            rows.push_back(make_nullable(map_value(other[1].value())));
            rows.push_back(make_nullable(map_value(other[0].value()), false));
            rows.push_back(make_nullable(map_value(other[0].value())));
            arr.insert(std::next(arr.cbegin()), rows.begin(), rows.end());
            REQUIRE_EQ(arr.size(), 5);
            CHECK_EQ(arr.null_count(), 2);
            CHECK(arr[0] == other[0]);
            CHECK(arr[1] == other[1]);
            CHECK_FALSE(arr[2].has_value());
            CHECK(arr[3] == other[0]);
            CHECK_FALSE(arr[4].has_value());
        }

        TEST_CASE("inserting a view of a map array into itself")
        {
            const array original(make_int_map());

            array from_view = original;
            const array view = from_view.view();
            from_view.insert(from_view.cend(), view.cbegin(), view.cend());
            REQUIRE_EQ(from_view.size(), 4);
            CHECK(from_view.slice(0, 2) == original);
            CHECK(from_view.slice(2, 4) == original);

            array from_slice_view = original;
            const array slice_view = from_slice_view.slice_view(1, 2);
            from_slice_view.insert(from_slice_view.cend(), slice_view.cbegin(), slice_view.cend());
            REQUIRE_EQ(from_slice_view.size(), 3);
            CHECK(from_slice_view.slice(0, 2) == original);
            CHECK(from_slice_view[2] == original[1]);
        }

        TEST_CASE("inserting a map array into itself")
        {
            array arr(make_int_map());
            const array original = arr;
            arr.insert(arr.cend(), arr.cbegin(), arr.cend());
            REQUIRE_EQ(arr.size(), 4);
            CHECK(arr.slice(0, 2) == original);
            CHECK(arr.slice(2, 4) == original);
        }

        TEST_CASE("appending a struct nested in a struct")
        {
            const auto make = []
            {
                std::vector<array> inner;
                inner.push_back(array(primitive_array<std::int32_t>(std::vector<std::int32_t>{1, 2})));
                std::vector<array> outer;
                outer.push_back(array(struct_array(std::move(inner), true)));
                return struct_array(std::move(outer), true);
            };
            struct_array arr = make();
            const struct_array other = make();
            arr.push_back(make_nullable(struct_value(other[1].value())));
            REQUIRE_EQ(arr.size(), 3);
            CHECK(arr[2] == other[1]);
        }

        TEST_CASE("null arrays accept range insertion and erasure")
        {
            array arr(null_array(2));
            arr.insert(arr.cend(), arr.cbegin(), arr.cend());
            CHECK_EQ(arr.size(), 4);
            arr.erase(arr.cbegin());
            CHECK_EQ(arr.size(), 3);
        }
    }
}
