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

#include <algorithm>
#include <array>
#include <concepts>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sparrow/array.hpp"
#include "sparrow/dictionary_encoded_array.hpp"
#include "sparrow/layout/array_factory.hpp"
#include "sparrow/layout/array_access.hpp"
#include "sparrow/layout/array_helper.hpp"
#include "sparrow/layout/array_wrapper.hpp"
#include "sparrow/layout/list_value.hpp"
#include "sparrow/layout/map_value.hpp"
#include "sparrow/layout/struct_const_reference.hpp"
#include "sparrow/layout/struct_value.hpp"
#include "sparrow/date_array.hpp"
#include "sparrow/decimal_array.hpp"
#include "sparrow/duration_array.hpp"
#include "sparrow/fixed_width_binary_array.hpp"
#include "sparrow/interval_array.hpp"
#include "sparrow/list_array.hpp"
#include "sparrow/null_array.hpp"
#include "sparrow/time_array.hpp"
#include "sparrow/timestamp_without_timezone_array.hpp"
#include "sparrow/variable_size_binary_view_array.hpp"
#include "sparrow/map_array.hpp"
#include "sparrow/primitive_array.hpp"
#include "sparrow/run_end_encoded_array.hpp"
#include "sparrow/struct_array.hpp"
#include "sparrow/timestamp_array.hpp"
#include "sparrow/union_array.hpp"
#include "sparrow/variable_size_binary_array.hpp"
#include "sparrow/utils/contracts.hpp"
#include "sparrow/utils/nullable.hpp"
#include "sparrow/utils/sparrow_exception.hpp"
#include "sparrow/variable_size_binary_array.hpp"

#include "../test/external_array_data_creation.hpp"
#include "doctest/doctest.h"
#include "test_utils.hpp"

namespace sparrow
{
    using testing_types = std::tuple<
        primitive_array<bool>,
        primitive_array<std::int8_t>,
        primitive_array<std::uint8_t>,
        primitive_array<std::int16_t>,
        primitive_array<std::uint16_t>,
        primitive_array<std::int32_t>,
        primitive_array<std::uint32_t>,
        primitive_array<std::int64_t>,
        primitive_array<std::uint64_t>,
        primitive_array<float16_t>,
        primitive_array<float32_t>,
        primitive_array<float64_t>>;

    namespace test
    {
        template <class T>
        array make_array(size_t n, size_t offset = 0)
        {
            ArrowSchema sc{};
            ArrowArray ar{};
            test::fill_schema_and_array<T>(sc, ar, n, offset, {});
            return array(std::move(ar), std::move(sc));
        }

        inline auto make_int_array(std::initializer_list<std::int32_t> values)
        {
            std::vector<nullable<std::int32_t>> nullable_values;
            nullable_values.reserve(values.size());
            for (const auto value : values)
            {
                nullable_values.push_back(make_nullable(value));
            }
            return primitive_array<std::int32_t>(nullable_values);
        }
    }

    TEST_SUITE("array")
    {
        TEST_CASE("array helper overloads")
        {
            using value_type = array_traits::value_type;

            SUBCASE("array_make_from_element preserves copied and moved strings")
            {
                const value_type copied_value{nullable<std::string>("copied")};
                const array copied_array = array_make_from_element(copied_value);
                REQUIRE_EQ(copied_array.size(), 1);
                CHECK_NULLABLE_VARIANT_EQ(copied_array[0], std::string_view("copied"));

                value_type moved_value{nullable<std::string>("moved")};
                const array moved_array = array_make_from_element(std::move(moved_value));
                REQUIRE_EQ(moved_array.size(), 1);
                CHECK_NULLABLE_VARIANT_EQ(moved_array[0], std::string_view("moved"));
            }

            SUBCASE("array_make_from_element preserves copied and moved binary values")
            {
                const std::vector<byte_t> expected{byte_t(1), byte_t(2)};

                const value_type copied_value{nullable<std::vector<byte_t>>(expected)};
                const array copied_array = array_make_from_element(copied_value);
                const value_type copied_element{copied_array[0]};
                REQUIRE(std::get<nullable<std::vector<byte_t>>>(copied_element).has_value());
                CHECK_EQ(std::get<nullable<std::vector<byte_t>>>(copied_element).get(), expected);

                value_type moved_value{nullable<std::vector<byte_t>>(expected)};
                const array moved_array = array_make_from_element(std::move(moved_value));
                const value_type moved_element{moved_array[0]};
                REQUIRE(std::get<nullable<std::vector<byte_t>>>(moved_element).has_value());
                CHECK_EQ(std::get<nullable<std::vector<byte_t>>>(moved_element).get(), expected);
            }

            SUBCASE("array_make_from_element preserves null and primitive values")
            {
                const value_type null_value{nullable<null_type>{}};
                const array null_array = array_make_from_element(null_value);
                REQUIRE_EQ(null_array.size(), 1);
                CHECK_FALSE(null_array[0].has_value());

                value_type primitive_value{nullable<std::int32_t>(42)};
                const array primitive_array = array_make_from_element(std::move(primitive_value));
                REQUIRE_EQ(primitive_array.size(), 1);
                CHECK_NULLABLE_VARIANT_EQ(primitive_array[0], std::int32_t(42));
            }

            SUBCASE("append_values supports copied and moved vectors")
            {
                array destination = array_make_from_element(value_type{nullable<std::int32_t>(0)});

                const std::vector<value_type> copied_values{
                    value_type{nullable<std::int32_t>(1)},
                    value_type{nullable<std::int32_t>(2)}
                };
                append_values(destination, copied_values);

                std::vector<value_type> moved_values;
                moved_values.emplace_back(nullable<std::int32_t>(3));
                moved_values.emplace_back(nullable<std::int32_t>(4));
                append_values(destination, std::move(moved_values));

                REQUIRE_EQ(destination.size(), 5);
                for (std::int32_t i = 0; i < 5; ++i)
                {
                    CHECK_NULLABLE_VARIANT_EQ(destination[static_cast<std::size_t>(i)], i);
                }
            }

            SUBCASE("append_values accepts another layout of the same value type")
            {
                array destination(big_string_array(std::vector<std::string>{"a"}));
                const std::vector<value_type> values{value_type{nullable<std::string>("b")}};

                append_values(destination, values);
                append_values(destination, std::vector<value_type>{value_type{nullable<std::string>("c")}});

                CHECK(destination == array(big_string_array(std::vector<std::string>{"a", "b", "c"})));
            }
        }

        TEST_CASE("array_traits::const_reference converts to array_traits::value_type")
        {
            // Each alternative of the const reference maps onto exactly one alternative of the
            // value variant, its owning counterpart (see impl::materialized).
            static_assert(impl::materializable_into<array_traits::const_reference, array_traits::value_type>);

            SUBCASE("nulls and primitive values")
            {
                const array ar{array(
                    primitive_array<std::int32_t>(std::vector<nullable<std::int32_t>>{nullable<std::int32_t>(42)})
                )};
                const array_traits::value_type value = ar[0];
                REQUIRE(std::holds_alternative<nullable<std::int32_t>>(value));
                CHECK_EQ(std::get<nullable<std::int32_t>>(value).get(), 42);

                const array null_ar{array(
                    primitive_array<std::int32_t>(std::vector<nullable<std::int32_t>>{nullval})
                )};
                const array_traits::value_type null_value = null_ar[0];
                CHECK(!std::get<nullable<std::int32_t>>(null_value).has_value());
            }

            SUBCASE("views are copied into their owning container")
            {
                const array string_array = array_make_from_element(
                    array_traits::value_type{nullable<std::string>("copied")}
                );
                const std::string_view view = std::get<nullable<std::string_view>>(string_array[0]).get();
                const array_traits::value_type string_value = string_array[0];
                REQUIRE(std::holds_alternative<nullable<std::string>>(string_value));
                CHECK_EQ(std::get<nullable<std::string>>(string_value).get(), "copied");
                CHECK_NE(std::get<nullable<std::string>>(string_value).get().data(), view.data());

                const std::vector<byte_t> expected{byte_t(1), byte_t(2)};
                const array binary_array = array_make_from_element(
                    array_traits::value_type{nullable<std::vector<byte_t>>(expected)}
                );
                const array_traits::value_type binary_value = binary_array[0];
                REQUIRE(std::holds_alternative<nullable<std::vector<byte_t>>>(binary_value));
                CHECK_EQ(std::get<nullable<std::vector<byte_t>>>(binary_value).get(), expected);
            }
        }

        TEST_CASE_TEMPLATE_DEFINE("constructor", AR, array_constructor_id)
        {
            constexpr size_t size = 10;
            using T = typename AR::inner_value_type;
            SUBCASE("from Arrow C Structures")
            {
                array spar = test::make_array<T>(size);

                CHECK_EQ(spar.size(), size);
            }
            SUBCASE("from moved typed array")
            {
                ArrowSchema sc{};
                ArrowArray ar{};
                test::fill_schema_and_array<T>(sc, ar, size, 0, {});
                auto pr = primitive_array<T>(arrow_proxy(std::move(ar), std::move(sc)));
                auto spar = array(std::move(pr));
                CHECK_EQ(spar.size(), size);
            }
            SUBCASE("from typed array ref")
            {
                ArrowSchema sc{};
                ArrowArray ar{};
                test::fill_schema_and_array<T>(sc, ar, size, 0, {});
                auto pr = primitive_array<T>(arrow_proxy(std::move(ar), std::move(sc)));
                auto spar = array(&pr);
                CHECK_EQ(spar.size(), size);
            }
        }
        TEST_CASE_TEMPLATE_APPLY(array_constructor_id, testing_types);

        TEST_CASE_TEMPLATE_DEFINE("operator==", AR, equal_operator_id)
        {
            constexpr size_t size = 10;
            using T = typename AR::inner_value_type;

            array spar = test::make_array<T>(size);
            array spar2 = test::make_array<T>(size);
            CHECK(spar == spar2);

            array spar3 = test::make_array<T>(size + 2u);
            CHECK(spar != spar3);
        }
        TEST_CASE_TEMPLATE_APPLY(equal_operator_id, testing_types);

        TEST_CASE_TEMPLATE_DEFINE("data_type", AR, data_type_id)
        {
            using scalar_value_type = typename AR::inner_value_type;
            constexpr size_t size = 10;
            array ar = test::make_array<scalar_value_type>(size);
            data_type dt = ar.data_type();

            CHECK_EQ(dt, detail::get_data_type_from_array<AR>::get());
        }
        TEST_CASE_TEMPLATE_APPLY(data_type_id, testing_types);

        TEST_CASE_TEMPLATE_DEFINE("at", AR, at_id)
        {
            using const_reference = typename AR::const_reference;
            using scalar_value_type = typename AR::inner_value_type;

            constexpr size_t size = 10;
            array ar = test::make_array<scalar_value_type>(size);
            auto pa = primitive_array<scalar_value_type>(test::make_arrow_proxy<scalar_value_type>(size));

            for (std::size_t i = 0; i < pa.size(); ++i)
            {
                CHECK_EQ(std::get<const_reference>(ar.at(i)), pa[i]);
            }
            CHECK_THROWS_AS(ar.at(size), std::out_of_range);
        }
        TEST_CASE_TEMPLATE_APPLY(at_id, testing_types);

        TEST_CASE_TEMPLATE_DEFINE("operator[]", AR, access_operator_id)
        {
            using const_reference = typename AR::const_reference;
            using scalar_value_type = typename AR::inner_value_type;

            constexpr size_t size = 10;
            array ar = test::make_array<scalar_value_type>(size);
            auto pa = primitive_array<scalar_value_type>(test::make_arrow_proxy<scalar_value_type>(size));

            for (std::size_t i = 0; i < pa.size(); ++i)
            {
                CHECK_EQ(std::get<const_reference>(std::as_const(ar)[i]), pa[i]);
            }
        }
        TEST_CASE_TEMPLATE_APPLY(access_operator_id, testing_types);

        TEST_CASE_TEMPLATE_DEFINE("front", AR, front_id)
        {
            using const_reference = typename AR::const_reference;
            using scalar_value_type = typename AR::inner_value_type;

            constexpr size_t size = 10;
            array ar = test::make_array<scalar_value_type>(size);
            auto pa = primitive_array<scalar_value_type>(test::make_arrow_proxy<scalar_value_type>(size));
            CHECK_EQ(std::get<const_reference>(ar.front()), pa.front());
        }
        TEST_CASE_TEMPLATE_APPLY(front_id, testing_types);

        TEST_CASE_TEMPLATE_DEFINE("back", AR, back_id)
        {
            using const_reference = typename AR::const_reference;
            using scalar_value_type = typename AR::inner_value_type;

            constexpr size_t size = 10;
            array ar = test::make_array<scalar_value_type>(size);
            auto pa = primitive_array<scalar_value_type>(test::make_arrow_proxy<scalar_value_type>(size));
            CHECK_EQ(std::get<const_reference>(ar.back()), pa.back());
        }
        TEST_CASE_TEMPLATE_APPLY(back_id, testing_types);

        TEST_CASE_TEMPLATE_DEFINE("owns_arrow_strucure", AR, owns_arrow_structure_id)
        {
            SUBCASE("owning")
            {
                constexpr size_t size = 10;
                using scalar_value_type = typename AR::inner_value_type;
                array ar = test::make_array<scalar_value_type>(size);

                CHECK(owns_arrow_array(ar));
                CHECK(owns_arrow_schema(ar));
            }

            SUBCASE("not owning")
            {
                constexpr size_t offset = 0;
                constexpr size_t size = 10;
                using scalar_value_type = typename AR::inner_value_type;
                ArrowSchema sc{};
                ArrowArray ar{};
                test::fill_schema_and_array<scalar_value_type>(sc, ar, size, offset, {});
                array a(&ar, &sc);

                CHECK(!owns_arrow_array(a));
                CHECK(!owns_arrow_schema(a));
                sc.release(&sc);
                ar.release(&ar);
            }
        }
        TEST_CASE_TEMPLATE_APPLY(owns_arrow_structure_id, testing_types);

        TEST_CASE_TEMPLATE_DEFINE("get_arrow_structure", AR, get_arrow_structure_id)
        {
            constexpr size_t offset = 0;
            constexpr size_t size = 10;
            using scalar_value_type = typename AR::inner_value_type;

            ArrowSchema sc_ctrl{};
            ArrowArray ar_ctrl{};
            test::fill_schema_and_array<scalar_value_type>(sc_ctrl, ar_ctrl, size, offset, {});
            auto pa_ctrl = primitive_array<scalar_value_type>(
                arrow_proxy(std::move(ar_ctrl), std::move(sc_ctrl))
            );

            SUBCASE("not owning")
            {
                ArrowSchema sc{};
                ArrowArray ar{};
                test::fill_schema_and_array<scalar_value_type>(sc, ar, size, offset, {});
                array a(&ar, &sc);

                auto [ar_ptr, sc_ptr] = get_arrow_structures(a);
                // Now sc_ptr and ar_ptr points to &sc and &ar

                auto pa = primitive_array<scalar_value_type>(arrow_proxy(ar_ptr, sc_ptr));

                CHECK_EQ(pa, pa_ctrl);

                sc.release(&sc);
                ar.release(&ar);
                sc_ptr = nullptr;
                ar_ptr = nullptr;
            }

            SUBCASE("owning")
            {
                ArrowSchema sc{};
                ArrowArray ar{};
                test::fill_schema_and_array<scalar_value_type>(sc, ar, size, offset, {});
                array a(std::move(ar), std::move(sc));

                auto [ar_ptr, sc_ptr] = get_arrow_structures(a);
                // Now sc_ptr and ar_ptr points to &sc and &ar

                auto pa = primitive_array<scalar_value_type>(arrow_proxy(ar_ptr, sc_ptr));

                CHECK_EQ(pa, pa_ctrl);

                sc_ptr = nullptr;
                ar_ptr = nullptr;
            }
        }
        TEST_CASE_TEMPLATE_APPLY(get_arrow_structure_id, testing_types);

        TEST_CASE_TEMPLATE_DEFINE("extract_arrow_structure", AR, extract_arrow_structure_id)
        {
            constexpr size_t offset = 0;
            constexpr size_t size = 10;
            using scalar_value_type = typename AR::inner_value_type;

            ArrowSchema sc_ctrl{};
            ArrowArray ar_ctrl{};
            test::fill_schema_and_array<scalar_value_type>(sc_ctrl, ar_ctrl, size, offset, {});
            auto pa_ctrl = primitive_array<scalar_value_type>(
                arrow_proxy(std::move(ar_ctrl), std::move(sc_ctrl))
            );

            SUBCASE("not owning")
            {
                ArrowSchema sc{};
                ArrowArray ar{};
                test::fill_schema_and_array<scalar_value_type>(sc, ar, size, offset, {});
                array a(&ar, &sc);

                CHECK_THROWS(extract_arrow_array(std::move(a)));
                CHECK_THROWS(extract_arrow_schema(std::move(a)));

                sc.release(&sc);
                ar.release(&ar);
            }

            SUBCASE("owning")
            {
                ArrowSchema sc{};
                ArrowArray ar{};
                test::fill_schema_and_array<scalar_value_type>(sc, ar, size, offset, {});
                array a(std::move(ar), std::move(sc));

                auto [ar_dst, sc_dst] = extract_arrow_structures(std::move(a));

                auto pa = primitive_array<scalar_value_type>(arrow_proxy(std::move(ar_dst), std::move(sc_dst)));

                CHECK_EQ(pa, pa_ctrl);
            }
        }
        TEST_CASE_TEMPLATE_APPLY(extract_arrow_structure_id, testing_types);

        TEST_CASE_TEMPLATE_DEFINE("get_arrow_array and get_arrow_schema", AR, get_arrow_array_id)
        {
            constexpr size_t offset = 0;
            constexpr size_t size = 10;
            using scalar_value_type = typename AR::inner_value_type;

            ArrowSchema sc_ctrl{};
            ArrowArray ar_ctrl{};
            test::fill_schema_and_array<scalar_value_type>(sc_ctrl, ar_ctrl, size, offset, {});
            auto pa_ctrl = primitive_array<scalar_value_type>(
                arrow_proxy(std::move(ar_ctrl), std::move(sc_ctrl))
            );

            ArrowSchema sc{};
            ArrowArray ar{};
            test::fill_schema_and_array<scalar_value_type>(sc, ar, size, offset, {});
            array a(std::move(ar), std::move(sc));

            SUBCASE("non const")
            {
                ArrowArray* ar_ptr = get_arrow_array(a);
                ArrowSchema* sc_ptr = get_arrow_schema(a);
                auto pa = primitive_array<scalar_value_type>(arrow_proxy(ar_ptr, sc_ptr));
                CHECK_EQ(pa, pa_ctrl);
                ar_ptr = nullptr;
            }

            SUBCASE("const")
            {
                const ArrowArray* ar_ptr = get_arrow_array(a);
                const ArrowSchema* sc_ptr = get_arrow_schema(a);
                auto pa = primitive_array<scalar_value_type>(
                    arrow_proxy(const_cast<ArrowArray*>(ar_ptr), const_cast<ArrowSchema*>(sc_ptr))
                );
                CHECK_EQ(pa, pa_ctrl);
                ar_ptr = nullptr;
            }
        }
        TEST_CASE_TEMPLATE_APPLY(get_arrow_array_id, testing_types);

        TEST_CASE_TEMPLATE_DEFINE("visit", AR, visit_id)
        {
            constexpr size_t offset = 0;
            constexpr size_t size = 10;
            using scalar_value_type = typename AR::inner_value_type;

            ArrowSchema sc{};
            ArrowArray ar{};
            test::fill_schema_and_array<scalar_value_type>(sc, ar, size, offset, {});
            array arr(std::move(ar), std::move(sc));

            size_t res = arr.visit(
                [](const auto& impl)
                {
                    return impl.size();
                }
            );
            CHECK_EQ(res, size);
        }
        TEST_CASE_TEMPLATE_APPLY(visit_id, testing_types);

        namespace detail
        {
            template <class T>
            T next_test_value(T val)
            {
                return ++val;
            }

            template <>
            inline bool next_test_value(bool val)
            {
                return !val;
            }
        }

        TEST_CASE_TEMPLATE_DEFINE("view", AR, view_id)
        {
            using scalar_value_type = typename AR::inner_value_type;
            constexpr size_t size = 10;
            array ar = test::make_array<scalar_value_type>(size);
            CHECK_FALSE(ar.is_view());
            auto ar_view = ar.view();
            CHECK(ar_view.is_view());
        }
        TEST_CASE_TEMPLATE_APPLY(view_id, testing_types);

        TEST_CASE_TEMPLATE_DEFINE("slice", AR, slice_id)
        {
            using const_reference = typename AR::const_reference;
            using scalar_value_type = typename AR::inner_value_type;

            constexpr size_t size = 10;
            array ar = test::make_array<scalar_value_type>(size);

            REQUIRE_EQ(ar.size(), size);
            scalar_value_type scalar_value = 0;
            for (size_t i = 0; i < size; ++i)
            {
                CHECK_EQ(std::get<const_reference>(std::as_const(ar)[i]), make_nullable(scalar_value));
                scalar_value = detail::next_test_value(scalar_value);
            }

            const auto slice_1_5 = ar.slice(1, 5);
            REQUIRE_EQ(slice_1_5.size(), 4);
            scalar_value = static_cast<scalar_value_type>(1);
            for (size_t i = 0; i < slice_1_5.size(); ++i)
            {
                CHECK_EQ(std::get<const_reference>(slice_1_5[i]).get(), scalar_value);
                scalar_value = detail::next_test_value(scalar_value);
            }
            CHECK_EQ(slice_1_5.metadata(), ar.metadata());

            const auto slice_2_8 = ar.slice(2, 8);
            REQUIRE_EQ(slice_2_8.size(), 6);
            if constexpr (std::same_as<scalar_value_type, bool>)
            {
                scalar_value = false;
            }
            else
            {
                scalar_value = static_cast<scalar_value_type>(2);
            }
            for (size_t i = 0; i < slice_2_8.size(); ++i)
            {
                CHECK_EQ(std::get<const_reference>(slice_2_8[i]).get(), scalar_value);
                scalar_value = detail::next_test_value(scalar_value);
            }
        }
        TEST_CASE_TEMPLATE_APPLY(slice_id, testing_types);

        TEST_CASE_TEMPLATE_DEFINE("slice_view", AR, slice_view_id)
        {
            using const_reference = typename AR::const_reference;
            using scalar_value_type = typename AR::inner_value_type;

            constexpr size_t size = 10;
            array ar = test::make_array<scalar_value_type>(size);

            REQUIRE_EQ(ar.size(), size);
            scalar_value_type scalar_value = 0;
            for (size_t i = 0; i < size; ++i)
            {
                CHECK_EQ(std::get<const_reference>(std::as_const(ar)[i]).get(), scalar_value);
                scalar_value = detail::next_test_value(scalar_value);
            }

            const auto slice_1_5 = ar.slice_view(1, 5);
            REQUIRE_EQ(slice_1_5.size(), 4);
            scalar_value = static_cast<scalar_value_type>(1);
            for (size_t i = 0; i < slice_1_5.size(); ++i)
            {
                CHECK_EQ(std::get<const_reference>(slice_1_5[i]).get(), scalar_value);
                scalar_value = detail::next_test_value(scalar_value);
            }

            const auto slice_2_8 = ar.slice_view(2, 8);
            REQUIRE_EQ(slice_2_8.size(), 6);
            if constexpr (std::same_as<scalar_value_type, bool>)
            {
                scalar_value = false;
            }
            else
            {
                scalar_value = static_cast<scalar_value_type>(2);
            }
            for (size_t i = 0; i < slice_2_8.size(); ++i)
            {
                CHECK_EQ(std::get<const_reference>(slice_2_8[i]).get(), scalar_value);
                scalar_value = detail::next_test_value(scalar_value);
            }
        }
        TEST_CASE_TEMPLATE_APPLY(slice_view_id, testing_types);

        TEST_CASE_TEMPLATE_DEFINE("slice_inplace", AR, slice_inplace_id)
        {
            using const_reference = typename AR::const_reference;
            using scalar_value_type = typename AR::inner_value_type;

            constexpr size_t size = 10;
            array ar = test::make_array<scalar_value_type>(size);

            ar.slice_inplace(2, 8);
            REQUIRE_EQ(ar.size(), 6);
            CHECK_EQ(ar.offset(), 2);

            scalar_value_type scalar_value = 0;
            if constexpr (std::same_as<scalar_value_type, bool>)
            {
                scalar_value = false;
            }
            else
            {
                scalar_value = static_cast<scalar_value_type>(2);
            }
            for (size_t i = 0; i < ar.size(); ++i)
            {
                CHECK_EQ(std::get<const_reference>(std::as_const(ar)[i]).get(), scalar_value);
                scalar_value = detail::next_test_value(scalar_value);
            }

            ar.slice_inplace(1, 4);
            REQUIRE_EQ(ar.size(), 3);
            CHECK_EQ(ar.offset(), 3);

            if constexpr (std::same_as<scalar_value_type, bool>)
            {
                scalar_value = true;
            }
            else
            {
                scalar_value = static_cast<scalar_value_type>(3);
            }
            for (size_t i = 0; i < ar.size(); ++i)
            {
                CHECK_EQ(std::get<const_reference>(std::as_const(ar)[i]).get(), scalar_value);
                scalar_value = detail::next_test_value(scalar_value);
            }
        }
        TEST_CASE_TEMPLATE_APPLY(slice_inplace_id, testing_types);

        TEST_CASE("insert")
        {
            using array_type = primitive_array<std::int32_t>;

            SUBCASE("from another array")
            {
                array destination(test::make_int_array({1, 2, 3}));
                array source(test::make_int_array({8, 9}));

                const auto iter = destination.insert(destination.cbegin() + 1, source.cbegin(), source.cend(), 2);

                CHECK_EQ(iter, destination.cbegin() + 1);
                CHECK(destination == array(test::make_int_array({1, 8, 9, 8, 9, 2, 3})));
            }

            SUBCASE("self insertion copies the source slice first")
            {
                array destination(test::make_int_array({1, 2, 3}));

                destination.insert(destination.cbegin() + 1, destination.cbegin(), destination.cbegin() + 2, 2);

                CHECK(destination == array(test::make_int_array({1, 1, 2, 1, 2, 2, 3})));
            }

            SUBCASE("different arrays sharing the same layout still copy the source slice")
            {
                array_type typed_array(test::make_int_array({1, 2, 3}));
                array destination(&typed_array);
                array source(&typed_array);

                destination.insert(destination.cbegin() + 1, source.cbegin(), source.cbegin() + 2, 2);

                CHECK_EQ(typed_array, test::make_int_array({1, 1, 2, 1, 2, 2, 3}));
            }

            SUBCASE("nulls inserted into an array without null")
            {
                // Ten elements, so that the validity bits span two bytes.
                primitive_array<std::int32_t> destination(std::vector<std::int32_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
                const std::vector<nullable<std::int32_t>> values{nullval, nullable<std::int32_t>(42), nullval};

                destination.insert(std::next(destination.cbegin(), 7), values.begin(), values.end());

                REQUIRE_EQ(destination.size(), 13);
                CHECK_EQ(destination.null_count(), 2);
                for (std::size_t i = 0; i < destination.size(); ++i)
                {
                    CHECK_EQ(destination[i].has_value(), i != 7 && i != 9);
                }
                CHECK_EQ(destination[6].value(), 6);
                CHECK_EQ(destination[8].value(), 42);
                CHECK_EQ(destination[10].value(), 7);
                CHECK_EQ(destination[12].value(), 9);
            }

            SUBCASE("a view of the destination copies the source slice first")
            {
                array destination(test::make_int_array({1, 2, 3}));
                const array source = destination.view();

                destination.insert(destination.cbegin() + 1, source.cbegin(), source.cbegin() + 2, 2);

                CHECK(destination == array(test::make_int_array({1, 1, 2, 1, 2, 2, 3})));
            }

            SUBCASE("a slice view of the destination copies the source slice first")
            {
                array destination(test::make_int_array({1, 2, 3}));
                const array source = destination.slice_view(1, 3);

                destination.insert(destination.cbegin(), source.cbegin(), source.cend());

                CHECK(destination == array(test::make_int_array({2, 3, 1, 2, 3})));
            }

            SUBCASE("different concrete array types with the same data type throw")
            {
                using extended_array_type = primitive_array<std::int32_t, simple_extension<"sparrow.test.array.insert">>;

                array destination(test::make_int_array({1, 2, 3}));
                array source(extended_array_type(test::make_arrow_proxy<std::int32_t>(2, 0)));

                CHECK_THROWS_AS(
                    destination.insert(destination.cbegin() + 1, source.cbegin(), source.cend()),
                    sparrow::contract_assertion_error
                );
            }

            SUBCASE("insert with count repeats the range")
            {
                array destination(test::make_int_array({1, 2, 3}));
                array source(test::make_int_array({7, 8}));

                const auto iter = destination.insert(destination.cbegin() + 1, source.cbegin(), source.cend(), 3);

                CHECK_EQ(iter, destination.cbegin() + 1);
                CHECK(destination == array(test::make_int_array({1, 7, 8, 7, 8, 7, 8, 2, 3})));
            }

            SUBCASE("zero count and empty range are no-ops")
            {
                array destination(test::make_int_array({1, 2, 3}));
                array source(test::make_int_array({7, 8}));
                const auto zero_count = destination.insert(
                    destination.cbegin() + 1,
                    source.cbegin(),
                    source.cend(),
                    0
                );
                const auto empty_range = destination.insert(
                    destination.cbegin() + 1,
                    source.cbegin(),
                    source.cbegin()
                );

                CHECK_EQ(zero_count, destination.cbegin() + 1);
                CHECK_EQ(empty_range, destination.cbegin() + 1);
                CHECK(destination == array(test::make_int_array({1, 2, 3})));
            }

            SUBCASE("inserts a string range")
            {
                array destination(string_array{std::vector<std::string>{"a", "d"}});
                array source(string_array{std::vector<std::string>{"b", "c"}});

                destination.insert(destination.cbegin() + 1, source.cbegin(), source.cend(), 2);

                const array expected(string_array{std::vector<std::string>{"a", "b", "c", "b", "c", "d"}});
                CHECK_EQ(destination, expected);
            }

            SUBCASE("pos belonging to a different array throws")
            {
                array destination(test::make_int_array({1, 2, 3}));
                array other(test::make_int_array({4, 5}));

                CHECK_THROWS_AS(
                    destination.insert(other.cbegin(), other.cbegin(), other.cend()),
                    sparrow::contract_assertion_error
                );
            }

            SUBCASE("null source iterators throw")
            {
                array destination(test::make_int_array({1, 2, 3}));
                array::const_iterator null_iter{};

                CHECK_THROWS_AS(
                    destination.insert(destination.cbegin(), null_iter, null_iter),
                    sparrow::contract_assertion_error
                );
            }

            SUBCASE("source iterators from different arrays throw")
            {
                array destination(test::make_int_array({1, 2, 3}));
                array source_a(test::make_int_array({4, 5}));
                array source_b(test::make_int_array({6, 7}));

                CHECK_THROWS_AS(
                    destination.insert(destination.cbegin(), source_a.cbegin(), source_b.cend()),
                    sparrow::contract_assertion_error
                );
            }

            SUBCASE("pos out of range throws")
            {
                array destination(test::make_int_array({1, 2, 3}));
                array source(test::make_int_array({9}));
                // Manufacture an iterator past end by advancing beyond size()
                const auto past_end = destination.cbegin() + 10;

                CHECK_THROWS_AS(
                    destination.insert(past_end, source.cbegin(), source.cend()),
                    sparrow::contract_assertion_error
                );
            }

            SUBCASE("reversed source range throws")
            {
                array destination(test::make_int_array({1, 2, 3}));
                array source(test::make_int_array({4, 5, 6}));

                CHECK_THROWS_AS(
                    destination.insert(destination.cbegin(), source.cend(), source.cbegin()),
                    sparrow::contract_assertion_error
                );
            }
        }

        TEST_CASE("erase")
        {
            SUBCASE("erase range [first, last)")
            {
                array destination(test::make_int_array({1, 2, 3, 4, 5}));

                const auto iter = destination.erase(destination.cbegin() + 1, destination.cbegin() + 3);

                CHECK_EQ(iter, destination.cbegin() + 1);
                CHECK(destination == array(test::make_int_array({1, 4, 5})));
            }

            SUBCASE("erase single element at pos")
            {
                array destination(test::make_int_array({10, 20, 30, 40}));

                const auto iter = destination.erase(destination.cbegin() + 1);

                CHECK_EQ(iter, destination.cbegin() + 1);
                CHECK(destination == array(test::make_int_array({10, 30, 40})));
            }

            SUBCASE("erase first element")
            {
                array destination(test::make_int_array({1, 2, 3}));

                const auto iter = destination.erase(destination.cbegin());

                CHECK_EQ(iter, destination.cbegin());
                CHECK(destination == array(test::make_int_array({2, 3})));
            }

            SUBCASE("erase last element")
            {
                array destination(test::make_int_array({1, 2, 3}));

                const auto iter = destination.erase(destination.cend() - 1);

                CHECK_EQ(iter, destination.cend());
                CHECK(destination == array(test::make_int_array({1, 2})));
            }

            SUBCASE("empty range is a no-op")
            {
                array destination(test::make_int_array({1, 2, 3}));

                const auto iter = destination.erase(destination.cbegin() + 1, destination.cbegin() + 1);

                CHECK_EQ(iter, destination.cbegin() + 1);
                CHECK(destination == array(test::make_int_array({1, 2, 3})));
            }

            SUBCASE("erase(pos) with iterator from different array throws")
            {
                array destination(test::make_int_array({1, 2, 3}));
                array other(test::make_int_array({4, 5}));

                CHECK_THROWS_AS(destination.erase(other.cbegin()), sparrow::contract_assertion_error);
            }

            SUBCASE("erase(pos) at end (out of range) throws")
            {
                array destination(test::make_int_array({1, 2, 3}));

                CHECK_THROWS_AS(destination.erase(destination.cend()), sparrow::contract_assertion_error);
            }
        }

        TEST_CASE("push_back")
        {
            SUBCASE("appends value")
            {
                array arr(test::make_int_array({1, 2, 3}));
                arr.push_back(make_nullable(42));
                CHECK(arr == array(test::make_int_array({1, 2, 3, 42})));
            }

            SUBCASE("appends null")
            {
                array arr(test::make_int_array({1, 2, 3}));
                arr.push_back(sparrow::nullable<std::int32_t>{});
                CHECK_EQ(arr.size(), 4u);
                CHECK_EQ(arr.null_count(), 1);
                CHECK_FALSE(arr.back().has_value());
            }

            SUBCASE("converts value to layout type")
            {
                array arr(test::make_int_array({1}));
                arr.push_back(make_nullable<float64_t>(2.5));
                CHECK(arr == array(test::make_int_array({1, 2})));
            }

            SUBCASE("appends the null variant alternative")
            {
                array arr(test::make_int_array({1}));
                arr.push_back(array::value_type{nullable<null_type>{}});

                REQUIRE_EQ(arr.size(), 2u);
                CHECK_FALSE(arr.back().has_value());
            }

            SUBCASE("rejects an incompatible value")
            {
                array arr(test::make_int_array({1}));

                CHECK_THROWS_AS(arr.push_back(make_nullable(std::string{"text"})), std::invalid_argument);
            }
        }

        TEST_CASE("pop_back")
        {
            SUBCASE("removes last element")
            {
                array arr(test::make_int_array({1, 2, 3}));
                arr.pop_back();
                CHECK(arr == array(test::make_int_array({1, 2})));
            }

            SUBCASE("empty array throws")
            {
                array arr(test::make_int_array({}));
                CHECK_THROWS_AS(arr.pop_back(), sparrow::contract_assertion_error);
            }
        }

        TEST_CASE("resize")
        {
            SUBCASE("grow with value")
            {
                array arr(test::make_int_array({1, 2}));
                arr.resize(5, make_nullable(9));
                CHECK(arr == array(test::make_int_array({1, 2, 9, 9, 9})));
            }

            SUBCASE("grow with nulls")
            {
                array arr(test::make_int_array({1, 2}));
                arr.resize(5);
                CHECK_EQ(arr.size(), 5u);
                CHECK_EQ(arr.null_count(), 3);
            }

            SUBCASE("shrink")
            {
                array arr(test::make_int_array({1, 2, 3, 4, 5}));
                arr.resize(2);
                CHECK(arr == array(test::make_int_array({1, 2})));
            }

            SUBCASE("no-op when size unchanged")
            {
                array arr(test::make_int_array({1, 2, 3}));
                arr.resize(3);
                CHECK(arr == array(test::make_int_array({1, 2, 3})));
            }

            SUBCASE("grows with a converted value")
            {
                array arr(test::make_int_array({1}));
                arr.resize(3, make_nullable<float64_t>(2.5));

                CHECK(arr == array(test::make_int_array({1, 2, 2})));
            }
        }

        TEST_CASE("mutable subscript")
        {
            using value_type = array::value_type;
            using const_reference = array::const_reference;

            static_assert(std::same_as<decltype(std::declval<const array&>()[0]), const_reference>);
            static_assert(std::same_as<decltype(std::declval<array&>()[0]), array::reference>);

            SUBCASE("writes numeric and boolean values")
            {
                array ints(test::make_int_array({1, 2, 3}));
                ints[1] = make_nullable(std::int32_t(42));
                CHECK_NULLABLE_VARIANT_EQ(ints[1], std::int32_t(42));
                CHECK_NULLABLE_VARIANT_EQ(ints[0], std::int32_t(1));
                CHECK_NULLABLE_VARIANT_EQ(ints[2], std::int32_t(3));
                CHECK_EQ(ints.size(), 3u);
                CHECK_EQ(ints.null_count(), 0);

                array bools(primitive_array<bool>(std::vector<nullable<bool>>{{true}, {false}, {true}}));
                bools[0] = make_nullable(false);
                bools[2] = nullval;
                CHECK_NULLABLE_VARIANT_EQ(bools[0], false);
                CHECK_FALSE(bools[2].has_value());
                CHECK_EQ(bools.null_count(), 1);
                bools[2] = make_nullable(true);
                CHECK_NULLABLE_VARIANT_EQ(bools[2], true);
                CHECK_EQ(bools.null_count(), 0);
            }

            SUBCASE("null and valid writes keep size, null count and neighbours")
            {
                array arr(test::make_int_array({1, 2, 3}));

                arr[1] = nullval;
                REQUIRE_EQ(arr.size(), 3u);
                CHECK_EQ(arr.null_count(), 1);
                CHECK_FALSE(std::as_const(arr)[1].has_value());
                CHECK_NULLABLE_VARIANT_EQ(arr[0], std::int32_t(1));
                CHECK_NULLABLE_VARIANT_EQ(arr[2], std::int32_t(3));

                arr[1] = make_nullable(std::int32_t(7));
                CHECK_EQ(arr.null_count(), 0);
                CHECK_NULLABLE_VARIANT_EQ(arr[1], std::int32_t(7));
                CHECK_NULLABLE_VARIANT_EQ(arr[0], std::int32_t(1));

                arr[2] = nullval;
                CHECK_EQ(arr.null_count(), 1);
                CHECK_FALSE(arr[2].has_value());
                CHECK_NULLABLE_VARIANT_EQ(arr[1], std::int32_t(7));
                CHECK_EQ(arr.size(), 3u);
            }

            SUBCASE("converts numeric values without changing the layout type")
            {
                array ints(test::make_int_array({1}));
                ints[0] = make_nullable<float64_t>(2.5);
                CHECK_NULLABLE_VARIANT_EQ(ints[0], std::int32_t(2));
                CHECK_EQ(ints.data_type(), data_type::INT32);

                array doubles(primitive_array<float64_t>(std::vector<float64_t>{1.0}));
                doubles[0] = make_nullable(std::int32_t(3));
                CHECK_NULLABLE_VARIANT_EQ(doubles[0], float64_t(3.0));
                CHECK_EQ(doubles.data_type(), data_type::DOUBLE);
            }

            SUBCASE("proxy reads, conversions and equality are live")
            {
                array arr(test::make_int_array({5, 5, 9}));
                array::reference ref = arr[0];
                CHECK(ref.has_value());
                CHECK(static_cast<bool>(ref));

                const const_reference borrowed = ref;
                const value_type owned = ref;
                CHECK(borrowed.has_value());
                CHECK_EQ(std::get<nullable<std::int32_t>>(owned).get(), 5);

                CHECK(ref == arr[1]);
                CHECK(borrowed == arr[1]);  // reversed candidate of the friend comparison
                CHECK(arr[1] == borrowed);

                arr[0] = nullval;
                CHECK_FALSE(ref.has_value());
                CHECK_FALSE(static_cast<bool>(ref));
                CHECK_EQ(arr.null_count(), 1);
            }

            SUBCASE("copies hold the referent while assignment writes the value")
            {
                array arr(test::make_int_array({1, 2, 3}));

                auto copied = arr[0];
                arr[0] = make_nullable(std::int32_t(10));
                CHECK_EQ(std::get<nullable<std::int32_t>>(static_cast<value_type>(copied)).get(), 10);
                arr[0] = nullval;
                CHECK_FALSE(copied.has_value());

                array::reference target = arr[1];
                array::reference source = arr[2];
                target = source;
                CHECK_NULLABLE_VARIANT_EQ(std::as_const(arr)[1], std::int32_t(3));
                CHECK_NULLABLE_VARIANT_EQ(std::as_const(arr)[2], std::int32_t(3));

                arr[2] = make_nullable(std::int32_t(8));
                // The assignment never rebinds: target still reads position 1.
                CHECK_NULLABLE_VARIANT_EQ(target, std::int32_t(3));
                CHECK_NULLABLE_VARIANT_EQ(source, std::int32_t(8));
            }

            SUBCASE("rejects incompatible values without modifying the element")
            {
                array arr(test::make_int_array({1, 2, 3}));
                CHECK_THROWS_AS(arr[1] = make_nullable(std::string("text")), std::invalid_argument);
                CHECK(arr == array(test::make_int_array({1, 2, 3})));
                CHECK_EQ(arr.size(), 3u);
                CHECK_EQ(arr.null_count(), 0);
            }

            SUBCASE("rejects read-only and empty-release backing before writing")
            {
                ArrowSchema sc{};
                ArrowArray ar{};
                test::fill_schema_and_array<std::int32_t>(sc, ar, 3, 0, {});
                {
                    // A const ArrowArray is an immutable proxy: writes are rejected, reads still work.
                    array external(
                        arrow_proxy(static_cast<const ArrowArray*>(&ar), static_cast<const ArrowSchema*>(&sc))
                    );
                    CHECK_THROWS_AS(external[1] = make_nullable(std::int32_t(9)), arrow_proxy_exception);
                    CHECK_NULLABLE_VARIANT_EQ(std::as_const(external)[1], std::int32_t(1));
                }
                sc.release(&sc);
                ar.release(&ar);

                array owner(test::make_int_array({1, 2, 3}));
                array view = owner.slice_view(0, 3);
                CHECK_THROWS_AS(view[0] = make_nullable(std::int32_t(9)), arrow_proxy_exception);
                CHECK(owner == array(test::make_int_array({1, 2, 3})));
            }

            SUBCASE("writes through borrowed and offset views reach their source")
            {
                primitive_array<std::int32_t> layout{{std::int32_t(1), std::int32_t(2), std::int32_t(3)}};
                array borrowed(&layout);
                borrowed[1] = make_nullable(std::int32_t(20));
                CHECK_EQ(std::as_const(layout)[1].value(), 20);

                primitive_array<std::int32_t> sliced_layout{{
                    std::int32_t(1),
                    std::int32_t(2),
                    std::int32_t(3),
                    std::int32_t(4)
                }};
                sliced_layout.slice_inplace(1, 4);
                array borrowed_slice(&sliced_layout);
                REQUIRE_EQ(borrowed_slice.offset(), 1u);
                borrowed_slice[0] = make_nullable(std::int32_t(21));
                borrowed_slice[2] = nullval;
                CHECK_EQ(std::as_const(sliced_layout)[0].value(), 21);
                CHECK_EQ(std::as_const(sliced_layout)[1].value(), 3);
                CHECK_FALSE(std::as_const(sliced_layout)[2].has_value());
                CHECK_EQ(borrowed_slice.null_count(), 1);

                array owner(test::make_int_array({1, 2, 3, 4, 5, 6}));
                array owner_view = owner.view();
                owner_view[3] = make_nullable(std::int32_t(40));
                CHECK_NULLABLE_VARIANT_EQ(std::as_const(owner)[3], std::int32_t(40));

                array sliced(test::make_int_array({1, 2, 3, 4, 5, 6}));
                sliced.slice_inplace(2, 6);
                sliced[0] = make_nullable(std::int32_t(30));
                sliced[1] = nullval;
                REQUIRE_EQ(sliced.size(), 4u);
                CHECK_EQ(sliced.null_count(), 1);
                CHECK_NULLABLE_VARIANT_EQ(sliced[0], std::int32_t(30));
                CHECK_FALSE(sliced[1].has_value());
                CHECK_NULLABLE_VARIANT_EQ(sliced[2], std::int32_t(5));
                CHECK_NULLABLE_VARIANT_EQ(sliced[3], std::int32_t(6));

                sliced[1] = make_nullable(std::int32_t(4));
                CHECK_EQ(sliced.null_count(), 0);
                CHECK_NULLABLE_VARIANT_EQ(sliced[1], std::int32_t(4));
            }

            SUBCASE("string writes resize the buffers and keep proxies live")
            {
                array arr(string_array{std::vector<std::string>{"alpha", "beta", "gamma"}});

                arr[0] = make_nullable(std::string("alphabet"));
                CHECK_NULLABLE_VARIANT_EQ(arr[0], std::string_view("alphabet"));
                CHECK_NULLABLE_VARIANT_EQ(arr[1], std::string_view("beta"));

                arr[2] = arr[1];
                CHECK_NULLABLE_VARIANT_EQ(arr[2], std::string_view("beta"));

                const value_type snapshot = arr[0];  // owning copy
                array::reference live = arr[1];      // index based, reads the current value
                arr[0] = make_nullable(std::string("x"));
                arr[2] = make_nullable(std::string("0123456789012345678901234567890123456789"));
                CHECK_NULLABLE_VARIANT_EQ(arr[0], std::string_view("x"));
                CHECK_NULLABLE_VARIANT_EQ(arr[2], std::string_view("0123456789012345678901234567890123456789"));

                arr[0] = snapshot;
                CHECK_NULLABLE_VARIANT_EQ(arr[0], std::string_view("alphabet"));

                // The proxy reads the current value of its position, not the value it was created from.
                arr[0] = live;
                CHECK_NULLABLE_VARIANT_EQ(arr[0], std::string_view("beta"));
                CHECK_NULLABLE_VARIANT_EQ(arr[1], std::string_view("beta"));

                // Overlapping proxies: the source is materialized before the destination buffers move.
                arr[0] = arr[2];
                CHECK_NULLABLE_VARIANT_EQ(arr[0], std::string_view("0123456789012345678901234567890123456789"));
                CHECK_NULLABLE_VARIANT_EQ(arr[2], std::string_view("0123456789012345678901234567890123456789"));

                arr[0] = make_nullable(std::string("z"));
                CHECK_NULLABLE_VARIANT_EQ(arr[0], std::string_view("z"));
                CHECK_NULLABLE_VARIANT_EQ(arr[1], std::string_view("beta"));
                CHECK_EQ(arr.size(), 3u);

                arr[0] = nullval;
                CHECK_EQ(arr.null_count(), 1);
                CHECK_FALSE(arr[0].has_value());
                CHECK_NULLABLE_VARIANT_EQ(arr[1], std::string_view("beta"));
                CHECK_NULLABLE_VARIANT_EQ(arr[2], std::string_view("0123456789012345678901234567890123456789"));

                arr[0] = arr[2];
                CHECK_EQ(arr.null_count(), 0);
                CHECK_NULLABLE_VARIANT_EQ(arr[0], std::string_view("0123456789012345678901234567890123456789"));
                CHECK_NULLABLE_VARIANT_EQ(arr[2], std::string_view("0123456789012345678901234567890123456789"));
                CHECK_EQ(arr.size(), 3u);
            }

            SUBCASE("reads stay reachable through the const subscript")
            {
                array arr(test::make_int_array({7}));
                const const_reference borrowed = std::as_const(arr)[0];
                CHECK_EQ(std::get<nullable<const std::int32_t&>>(borrowed).get(), 7);

                std::size_t valid_count = 0;
                std::visit(
                    [&valid_count](const auto& value)
                    {
                        valid_count += value.has_value() ? 1u : 0u;
                    },
                    static_cast<const const_reference::base_type&>(borrowed)
                );
                CHECK_EQ(valid_count, 1u);

                const value_type owned = static_cast<value_type>(arr[0]);
                CHECK_EQ(std::get<nullable<std::int32_t>>(owned).get(), 7);
                CHECK(arr[0] == borrowed);
            }
        }

        // Writes through array::operator[] on every flat layout: replace, null, restore, at the
        // first, a middle and the last position, comparing with an array built from scratch.
        template <class V, class Make>
        void check_untyped_writes(const std::vector<V>& vals, Make make)
        {
            REQUIRE_GE(vals.size(), 4u);
            using nv = nullable<V>;
            using value_type = array::value_type;
            std::vector<nv> expected;
            for (const auto& v : vals)
            {
                expected.emplace_back(v);
            }
            array arr(make(expected));
            const auto matches_expected = [&]
            {
                return arr == array(make(expected));
            };
            REQUIRE(matches_expected());

            for (const std::size_t i : {std::size_t(0), std::size_t(1), vals.size() - 1})
            {
                const nv replacement(vals[(i + 2) % vals.size()]);
                const nv original = expected[i];

                arr[i] = value_type(replacement);
                expected[i] = replacement;
                CHECK(matches_expected());
                CHECK_EQ(arr.null_count(), 0);

                arr[i] = nullval;
                expected[i] = nv{};
                CHECK(matches_expected());
                CHECK_EQ(arr.null_count(), 1);
                CHECK_FALSE(std::as_const(arr)[i].has_value());

                arr[i] = value_type(original);
                expected[i] = original;
                CHECK(matches_expected());
                CHECK_EQ(arr.null_count(), 0);
            }
            CHECK_EQ(arr.size(), vals.size());
        }

        TEST_CASE("mutable subscript on every flat layout")
        {
            using namespace std::chrono;
            SUBCASE("date, time, duration and interval")
            {
                const auto date_days_values = std::vector<date_days>{
                    date_days(days(1)),
                    date_days(days(2)),
                    date_days(days(3)),
                    date_days(days(4))
                };
                check_untyped_writes<date_days>(
                    date_days_values,
                    [](const auto& v)
                    {
                        return date_days_array(v);
                    }
                );
                check_untyped_writes<date_milliseconds>(
                    {date_milliseconds(milliseconds(1)),
                     date_milliseconds(milliseconds(2)),
                     date_milliseconds(milliseconds(3)),
                     date_milliseconds(milliseconds(4))},
                    [](const auto& v)
                    {
                        return date_milliseconds_array(v);
                    }
                );
                check_untyped_writes<chrono::time_seconds>(
                    {chrono::time_seconds(1), chrono::time_seconds(2), chrono::time_seconds(3), chrono::time_seconds(4)},
                    [](const auto& v)
                    {
                        return time_seconds_array(v);
                    }
                );
                check_untyped_writes<chrono::time_nanoseconds>(
                    {chrono::time_nanoseconds(1),
                     chrono::time_nanoseconds(2),
                     chrono::time_nanoseconds(3),
                     chrono::time_nanoseconds(4)},
                    [](const auto& v)
                    {
                        return time_nanoseconds_array(v);
                    }
                );
                check_untyped_writes<seconds>(
                    {seconds(1), seconds(2), seconds(3), seconds(4)},
                    [](const auto& v)
                    {
                        return duration_seconds_array(v);
                    }
                );
                check_untyped_writes<nanoseconds>(
                    {nanoseconds(1), nanoseconds(2), nanoseconds(3), nanoseconds(4)},
                    [](const auto& v)
                    {
                        return duration_nanoseconds_array(v);
                    }
                );
                check_untyped_writes<chrono::months>(
                    {chrono::months(1), chrono::months(2), chrono::months(3), chrono::months(4)},
                    [](const auto& v)
                    {
                        return months_interval_array(v);
                    }
                );
                check_untyped_writes<days_time_interval>(
                    {days_time_interval{days(1), milliseconds(1)},
                     days_time_interval{days(2), milliseconds(2)},
                     days_time_interval{days(3), milliseconds(3)},
                     days_time_interval{days(4), milliseconds(4)}},
                    [](const auto& v)
                    {
                        return days_time_interval_array(v);
                    }
                );
                check_untyped_writes<month_day_nanoseconds_interval>(
                    {month_day_nanoseconds_interval{chrono::months(1), days(1), nanoseconds(1)},
                     month_day_nanoseconds_interval{chrono::months(2), days(2), nanoseconds(2)},
                     month_day_nanoseconds_interval{chrono::months(3), days(3), nanoseconds(3)},
                     month_day_nanoseconds_interval{chrono::months(4), days(4), nanoseconds(4)}},
                    [](const auto& v)
                    {
                        return month_day_nanoseconds_interval_array(v);
                    }
                );
            }

            SUBCASE("timestamps keep their time zone")
            {
                static const date::time_zone* zone = date::locate_zone("America/New_York");
                using T = timestamp_second;
                const auto make_ts = [](int i)
                {
                    return T(zone, date::sys_time<seconds>{seconds(i)});
                };
                check_untyped_writes<T>(
                    {make_ts(1), make_ts(2), make_ts(3), make_ts(4)},
                    [](const auto& v)
                    {
                        return timestamp_array<T>(zone, v);
                    }
                );
            }

            SUBCASE("strings and binaries of both offset widths")
            {
                check_untyped_writes<std::string>(
                    {"a", "bb", "a longer string than the others", ""},
                    [](const auto& v)
                    {
                        return string_array(v);
                    }
                );
                check_untyped_writes<std::string>(
                    {"a", "bb", "a longer string than the others", ""},
                    [](const auto& v)
                    {
                        return big_string_array(v);
                    }
                );
                const auto bytes = [](std::initializer_list<int> init)
                {
                    std::vector<byte_t> out;
                    for (const int b : init)
                    {
                        out.push_back(byte_t(b));
                    }
                    return out;
                };
                const std::vector<std::vector<byte_t>> blobs{bytes({1}), bytes({2, 3}), bytes({4, 5, 6, 7}), bytes({})};
                check_untyped_writes<std::vector<byte_t>>(
                    blobs,
                    [](const auto& v)
                    {
                        return binary_array(v);
                    }
                );
                check_untyped_writes<std::vector<byte_t>>(
                    blobs,
                    [](const auto& v)
                    {
                        return big_binary_array(v);
                    }
                );
            }

            SUBCASE("fixed-width binary")
            {
                using bytes3 = std::array<byte_t, 3>;
                const auto make_fw = [](const std::vector<nullable<std::vector<byte_t>>>& v)
                {
                    std::vector<bytes3> data;
                    std::vector<std::size_t> nulls;
                    for (std::size_t i = 0; i < v.size(); ++i)
                    {
                        bytes3 item{};
                        if (v[i].has_value())
                        {
                            std::copy(v[i].value().begin(), v[i].value().end(), item.begin());
                        }
                        else
                        {
                            nulls.push_back(i);
                        }
                        data.push_back(item);
                    }
                    return fixed_width_binary_array(data, nulls);
                };
                const auto blob = [](int a)
                {
                    return std::vector<byte_t>{byte_t(a), byte_t(a + 1), byte_t(a + 2)};
                };
                check_untyped_writes<std::vector<byte_t>>({blob(1), blob(10), blob(20), blob(30)}, make_fw);
            }

            SUBCASE("decimals rescale through the untyped subscript")
            {
                using dec = decimal<std::int32_t>;
                const auto make_dec = [](const std::vector<nullable<dec>>& v)
                {
                    std::vector<std::int32_t> data;
                    std::vector<bool> valid;
                    for (const auto& item : v)
                    {
                        data.push_back(item.has_value() ? item.value().storage() : 0);
                        valid.push_back(item.has_value());
                    }
                    return decimal_array<dec>(data, valid, std::size_t{10}, 2);
                };
                check_untyped_writes<dec>({dec(100, 2), dec(250, 2), dec(399, 2), dec(401, 2)}, make_dec);

                array arr(make_dec({nullable<dec>(dec(100, 2)), nullable<dec>(dec(200, 2))}));
                arr[0] = array::value_type(nullable<dec>(dec(7, 0)));  // 7 at scale 0 -> 700 at scale 2
                CHECK(arr[0] == array(make_dec({nullable<dec>(dec(700, 2)), nullable<dec>(dec(200, 2))}))[0]);
            }

            SUBCASE("float16 and timestamps without time zone")
            {
                check_untyped_writes<float16_t>(
                    {float16_t(1.5f), float16_t(2.5f), float16_t(3.5f), float16_t(4.5f)},
                    [](const auto& v)
                    {
                        return primitive_array<float16_t>(v);
                    }
                );
                check_untyped_writes<zoned_time_without_timezone_seconds>(
                    {zoned_time_without_timezone_seconds(1),
                     zoned_time_without_timezone_seconds(2),
                     zoned_time_without_timezone_seconds(3),
                     zoned_time_without_timezone_seconds(4)},
                    [](const auto& v)
                    {
                        return timestamp_without_timezone_seconds_array(v);
                    }
                );
            }

            SUBCASE("string and binary views, inline and out-of-line")
            {
                const std::vector<std::string> strings{
                    "tiny",
                    "exactly12chr",
                    "a string longer than twelve bytes",
                    "another long string, longer than twelve bytes"
                };
                check_untyped_writes<std::string>(
                    strings,
                    [](const auto& v)
                    {
                        return string_view_array(v);
                    }
                );
                const auto blob = [](std::size_t n, int seed)
                {
                    std::vector<byte_t> out;
                    for (std::size_t i = 0; i < n; ++i)
                    {
                        out.push_back(byte_t(seed + static_cast<int>(i)));
                    }
                    return out;
                };
                check_untyped_writes<std::vector<byte_t>>(
                    {blob(3, 1), blob(12, 10), blob(13, 30), blob(40, 50)},
                    [](const auto& v)
                    {
                        return binary_view_array(v);
                    }
                );
            }

            SUBCASE("null arrays accept null writes without changing the size")
            SUBCASE("null arrays accept null writes without changing the size")
            {
                array arr(null_array(3));
                CHECK_NOTHROW(arr[1] = nullval);
                CHECK_EQ(arr.size(), 3u);
                CHECK_EQ(arr.null_count(), 3);
            }
        }

        TEST_CASE("mutable subscript without validity bitmap or with unknown null count")
        {
            SUBCASE("non-nullable arrays allocate validity on the first null")
            {
                array arr(primitive_array<std::int32_t>(std::vector<std::int32_t>{1, 2, 3}, false));
                REQUIRE_EQ(arr.null_count(), 0);
                auto& proxy = ::sparrow::detail::array_access::get_arrow_proxy(arr);
                REQUIRE((!proxy.bitmap().has_value() || proxy.bitmap()->data() == nullptr));

                arr[1] = make_nullable(std::int32_t(9));
                CHECK_NULLABLE_VARIANT_EQ(arr[1], std::int32_t(9));
                CHECK_EQ(arr.null_count(), 0);

                arr[1] = nullval;
                CHECK((proxy.bitmap().has_value() && proxy.bitmap()->data() != nullptr));
                CHECK_FALSE(std::as_const(arr)[1].has_value());
                CHECK_EQ(arr.null_count(), 1);
                CHECK_NULLABLE_VARIANT_EQ(arr[0], std::int32_t(1));
                CHECK_NULLABLE_VARIANT_EQ(arr[2], std::int32_t(3));

                arr[1] = make_nullable(std::int32_t(5));
                CHECK_NULLABLE_VARIANT_EQ(arr[1], std::int32_t(5));
                CHECK_EQ(arr.null_count(), 0);
            }

            SUBCASE("unknown null count is recomputed after a write")
            {
                array arr(test::make_int_array({1, 2, 3}));
                arr[0] = nullval;
                ::sparrow::detail::array_access::get_arrow_proxy(arr).set_null_count(-1);
                REQUIRE_LT(::sparrow::detail::array_access::get_arrow_proxy(arr).null_count(), 0);

                arr[1] = nullval;
                CHECK_EQ(arr.null_count(), 2);
                CHECK_FALSE(std::as_const(arr)[0].has_value());
                CHECK_FALSE(std::as_const(arr)[1].has_value());
                CHECK_NULLABLE_VARIANT_EQ(arr[2], std::int32_t(3));

                ::sparrow::detail::array_access::get_arrow_proxy(arr).set_null_count(-1);
                arr[0] = make_nullable(std::int32_t(8));
                CHECK_EQ(arr.null_count(), 1);
                CHECK_NULLABLE_VARIANT_EQ(arr[0], std::int32_t(8));
            }

            SUBCASE("self assignment and cross-array assignment")
            {
                array ints(test::make_int_array({1, 2, 3}));
                array other_ints(test::make_int_array({10, 20, 30}));
                ints[1] = ints[1];
                CHECK_NULLABLE_VARIANT_EQ(ints[1], std::int32_t(2));
                ints[1] = other_ints[2];
                CHECK_NULLABLE_VARIANT_EQ(ints[1], std::int32_t(30));
                CHECK(other_ints == array(test::make_int_array({10, 20, 30})));

                array strings(string_array{std::vector<std::string>{"alpha", "beta"}});
                array other_strings(string_array{std::vector<std::string>{"x", "a much longer replacement"}});
                strings[0] = strings[0];
                CHECK_NULLABLE_VARIANT_EQ(strings[0], std::string_view("alpha"));
                strings[0] = other_strings[1];
                CHECK_NULLABLE_VARIANT_EQ(strings[0], std::string_view("a much longer replacement"));
                CHECK_NULLABLE_VARIANT_EQ(strings[1], std::string_view("beta"));
                CHECK(other_strings == array(string_array{std::vector<std::string>{"x", "a much longer replacement"}}));

                const auto make_lists = [](std::vector<std::int16_t> flat, std::vector<std::size_t> sizes)
                {
                    return array(list_array(
                        array(primitive_array<std::int16_t>(std::move(flat))),
                        list_array::offset_from_sizes(sizes),
                        true
                    ));
                };
                array lists = make_lists({1, 2, 3, 4}, {1, 3});
                array other_lists = make_lists({7, 8}, {2});
                lists[1] = lists[1];
                CHECK(lists == make_lists({1, 2, 3, 4}, {1, 3}));
                lists[0] = other_lists[0];
                CHECK(lists == make_lists({7, 8, 2, 3, 4}, {2, 3}));
                CHECK(other_lists == make_lists({7, 8}, {2}));
            }
        }

        // Copies row `from` over row `to`, nulls it, then restores it, for list-like layouts.
        // `expected_after_copy` is the array expected after the first write.
        template <class Layout, class Make>
        void check_list_like_writes(Make make)
        {
            array arr(make());
            const array original(make());
            REQUIRE_EQ(arr.size(), 3u);

            arr[0] = arr[2];
            CHECK(std::as_const(arr)[0] == std::as_const(arr)[2]);
            CHECK(std::as_const(arr)[1] == std::as_const(original)[1]);
            CHECK(std::as_const(arr)[2] == std::as_const(original)[2]);
            CHECK_EQ(arr.null_count(), 0);

            arr[1] = nullval;
            CHECK_FALSE(std::as_const(arr)[1].has_value());
            CHECK_EQ(arr.null_count(), 1);
            CHECK(std::as_const(arr)[0] == std::as_const(original)[2]);
            CHECK(std::as_const(arr)[2] == std::as_const(original)[2]);

            arr[1] = std::as_const(original)[1];
            // Nested values are views: restore from the untouched copy, not from a snapshot of arr.
            arr[0] = std::as_const(original)[0];
            CHECK_EQ(arr.null_count(), 0);
            CHECK_EQ(arr.size(), 3u);
            for (std::size_t i = 0; i < 3; ++i)
            {
                CHECK(std::as_const(arr)[i] == std::as_const(original)[i]);
            }
        }

        TEST_CASE("mutable subscript on list-like and dense union layouts")
        {
            const std::vector<nullable<std::int16_t>> flat{
                nullable<std::int16_t>(std::int16_t(1)),
                nullable<std::int16_t>(std::int16_t(2)),
                nullable<std::int16_t>(std::int16_t(3)),
                nullable<std::int16_t>(std::int16_t(4)),
                nullable<std::int16_t>(std::int16_t(5)),
                nullable<std::int16_t>(std::int16_t(6))
            };

            SUBCASE("list and big list")
            {
                check_list_like_writes<list_array>(
                    [&]
                    {
                        return list_array(
                            array(primitive_array<std::int16_t>(flat)),
                            list_array::offset_from_sizes(std::vector<std::size_t>{1, 3, 2}),
                            true
                        );
                    }
                );
                check_list_like_writes<big_list_array>(
                    [&]
                    {
                        return big_list_array(
                            array(primitive_array<std::int16_t>(flat)),
                            big_list_array::offset_from_sizes(std::vector<std::size_t>{1, 3, 2}),
                            true
                        );
                    }
                );
            }

            SUBCASE("list views and big list views")
            {
                check_list_like_writes<list_view_array>(
                    [&]
                    {
                        return list_view_array(
                            array(primitive_array<std::int16_t>(flat)),
                            std::vector<std::int32_t>{0, 1, 4},
                            std::vector<std::int32_t>{1, 3, 2},
                            std::vector<std::size_t>{}
                        );
                    }
                );
                check_list_like_writes<big_list_view_array>(
                    [&]
                    {
                        return big_list_view_array(
                            array(primitive_array<std::int16_t>(flat)),
                            std::vector<std::int64_t>{0, 1, 4},
                            std::vector<std::int64_t>{1, 3, 2},
                            std::vector<std::size_t>{}
                        );
                    }
                );
            }

            SUBCASE("fixed-size lists")
            {
                check_list_like_writes<fixed_sized_list_array>(
                    [&]
                    {
                        return fixed_sized_list_array(std::uint64_t{2}, array(primitive_array<std::int16_t>(flat)), true);
                    }
                );
            }

            SUBCASE("dense unions switch the active child on write")
            {
                array arr(dense_union_array(
                    std::vector<array>{
                        array(primitive_array<std::int32_t>(std::vector<std::int32_t>{10, 20})),
                        array(string_array(std::vector<std::string>{"a", "b"}))
                    },
                    dense_union_array::type_id_buffer_type{std::vector<std::uint8_t>{0, 1, 0, 1}},
                    dense_union_array::offset_buffer_type{std::vector<std::uint32_t>{0, 0, 1, 1}}
                ));
                REQUIRE_EQ(arr.size(), 4u);
                CHECK_NULLABLE_VARIANT_EQ(arr[0], std::int32_t(10));
                CHECK_NULLABLE_VARIANT_EQ(arr[1], std::string_view("a"));

                arr[0] = make_nullable(std::int32_t(99));
                CHECK_NULLABLE_VARIANT_EQ(arr[0], std::int32_t(99));
                CHECK_NULLABLE_VARIANT_EQ(arr[2], std::int32_t(20));

                arr[1] = make_nullable(std::string("longer replacement"));
                CHECK_NULLABLE_VARIANT_EQ(arr[1], std::string_view("longer replacement"));
                CHECK_NULLABLE_VARIANT_EQ(arr[3], std::string_view("b"));

                arr[2] = nullval;
                CHECK_FALSE(std::as_const(arr)[2].has_value());
                CHECK_NULLABLE_VARIANT_EQ(arr[0], std::int32_t(99));
                CHECK_NULLABLE_VARIANT_EQ(arr[1], std::string_view("longer replacement"));
                CHECK_NULLABLE_VARIANT_EQ(arr[3], std::string_view("b"));
                CHECK_EQ(arr.size(), 4u);
            }
        }

        TEST_CASE("mutable subscript on nested layouts")
        {
            using value_type = array::value_type;
            using const_reference = array::const_reference;

            SUBCASE("list rows keep offsets and flat values consistent")
            {
                const auto list_row = [](const array& a, std::size_t i) -> list_value
                {
                    const const_reference element = std::as_const(a)[i];
                    return std::get<nullable<list_value>>(element).value();
                };

                array flat(primitive_array<std::int16_t>(std::vector<std::int16_t>{1, 2, 3, 4, 5, 6}));
                list_array lists(
                    std::move(flat),
                    list_array::offset_from_sizes(std::vector<std::size_t>{1, 2, 3}),
                    true
                );
                array arr(std::move(lists));
                REQUIRE_EQ(arr.size(), 3u);
                REQUIRE_EQ(list_row(arr, 0).size(), 1u);
                CHECK_NULLABLE_VARIANT_EQ(list_row(arr, 0)[0], std::int16_t(1));

                arr[0] = arr[2];
                CHECK_EQ(list_row(arr, 0).size(), 3u);
                CHECK_NULLABLE_VARIANT_EQ(list_row(arr, 0)[0], std::int16_t(4));
                CHECK_NULLABLE_VARIANT_EQ(list_row(arr, 0)[2], std::int16_t(6));
                CHECK_EQ(list_row(arr, 1).size(), 2u);
                CHECK_NULLABLE_VARIANT_EQ(list_row(arr, 1)[0], std::int16_t(2));
                CHECK_EQ(list_row(arr, 2).size(), 3u);

                arr[1] = nullval;
                CHECK_FALSE(arr[1].has_value());
                CHECK_EQ(arr.null_count(), 1);
                CHECK_EQ(list_row(arr, 0).size(), 3u);
                CHECK_EQ(list_row(arr, 2).size(), 3u);

                array other_flat(primitive_array<std::int16_t>(std::vector<std::int16_t>{7, 8}));
                arr[2] = make_nullable(list_value(&other_flat, 0, 2));
                CHECK_EQ(list_row(arr, 2).size(), 2u);
                CHECK_NULLABLE_VARIANT_EQ(list_row(arr, 2)[0], std::int16_t(7));
                CHECK_NULLABLE_VARIANT_EQ(list_row(arr, 2)[1], std::int16_t(8));
                CHECK_NULLABLE_VARIANT_EQ(list_row(arr, 0)[0], std::int16_t(4));
                CHECK_EQ(arr.null_count(), 1);
            }

            SUBCASE("map rows rebuild entries and reject duplicate keys")
            {
                const auto map_row = [](const array& a, std::size_t i) -> map_value
                {
                    const const_reference element = std::as_const(a)[i];
                    return std::get<nullable<map_value>>(element).value();
                };
                const auto make_map = []()
                {
                    array keys(string_array(std::vector<std::string>{"a", "b", "c", "d"}));
                    array items(primitive_array<std::int32_t>(std::vector<std::int32_t>{1, 2, 3, 4}));
                    return map_array(
                        std::move(keys),
                        std::move(items),
                        map_array::offset_from_sizes(std::vector<std::size_t>{2, 1, 1}),
                        true
                    );
                };

                array arr(make_map());
                REQUIRE_EQ(arr.size(), 3u);
                REQUIRE_EQ(map_row(arr, 0).size(), 2u);
                REQUIRE_EQ(map_row(arr, 1).size(), 1u);

                arr[0] = arr[1];
                const map_value replaced = map_row(arr, 0);
                REQUIRE_EQ(replaced.size(), 1u);
                REQUIRE(replaced.begin() != replaced.end());
                CHECK_NULLABLE_VARIANT_EQ((*replaced.begin()).first, std::string_view("c"));
                CHECK_NULLABLE_VARIANT_EQ((*replaced.begin()).second, std::int32_t(3));
                CHECK_EQ(map_row(arr, 2).size(), 1u);

                arr[1] = nullval;
                CHECK_FALSE(arr[1].has_value());
                CHECK_EQ(arr.null_count(), 1);
                CHECK_EQ(map_row(arr, 0).size(), 1u);
                CHECK_EQ(map_row(arr, 2).size(), 1u);

                array donor(map_array(
                    array(string_array(std::vector<std::string>{"a", "a"})),
                    array(primitive_array<std::int32_t>(std::vector<std::int32_t>{1, 2})),
                    map_array::offset_from_sizes(std::vector<std::size_t>{2}),
                    true
                ));
                const value_type duplicate_keys = donor[0];
                CHECK_THROWS_AS(arr[2] = duplicate_keys, std::invalid_argument);
                CHECK_EQ(map_row(arr, 2).size(), 1u);
                CHECK_FALSE(arr[1].has_value());
                CHECK_EQ(arr.size(), 3u);
            }

            SUBCASE("struct rows write their fields in place")
            {
                const auto struct_row = [](const array& a, std::size_t i) -> struct_const_reference
                {
                    const const_reference element = std::as_const(a)[i];
                    return std::get<nullable<struct_const_reference>>(element).value();
                };
                const auto make_struct = []()
                {
                    return struct_array(
                        std::vector<array>{
                            array(primitive_array<std::int32_t>(std::vector<std::int32_t>{1, 2, 3})),
                            array(string_array(std::vector<std::string>{"a", "b", "c"}))
                        }
                    );
                };

                array arr(make_struct());
                REQUIRE_EQ(arr.size(), 3u);

                arr[0] = arr[1];
                CHECK_NULLABLE_VARIANT_EQ(struct_row(arr, 0)[0], std::int32_t(2));
                CHECK_NULLABLE_VARIANT_EQ(struct_row(arr, 0)[1], std::string_view("b"));
                CHECK_NULLABLE_VARIANT_EQ(struct_row(arr, 2)[1], std::string_view("c"));

                arr[2] = nullval;
                CHECK_FALSE(arr[2].has_value());
                CHECK_EQ(arr.null_count(), 1);
                CHECK_NULLABLE_VARIANT_EQ(struct_row(arr, 1)[0], std::int32_t(2));

                arr[2] = arr[0];
                CHECK_EQ(arr.null_count(), 0);
                CHECK_NULLABLE_VARIANT_EQ(struct_row(arr, 2)[0], std::int32_t(2));
                CHECK_NULLABLE_VARIANT_EQ(struct_row(arr, 2)[1], std::string_view("b"));

                array narrow(struct_array(
                    std::vector<array>{array(primitive_array<std::int32_t>(std::vector<std::int32_t>{9}))}
                ));
                CHECK_THROWS_AS(arr[0] = narrow[0], std::invalid_argument);
                CHECK_NULLABLE_VARIANT_EQ(struct_row(arr, 0)[0], std::int32_t(2));
                CHECK_NULLABLE_VARIANT_EQ(struct_row(arr, 0)[1], std::string_view("b"));
                CHECK_EQ(arr.size(), 3u);
            }

            SUBCASE("dictionary writes keep duplicate keys and other rows")
            {
                using dict_type = dictionary_encoded_array<std::int32_t>;

                // Rows 0 and 1 share key 0, so clearing row 0 leaves key 0 referenced by row 1:
                // compact_dictionary takes its early return and no key is renumbered.
                dict_type dict(
                    dict_type::keys_buffer_type{0, 0, 1},
                    array(string_array(std::vector<std::string>{"a", "b"})),
                    true
                );
                array arr(std::move(dict));
                REQUIRE_EQ(arr.size(), 3u);
                REQUIRE_EQ(arr.null_count(), 0);
                CHECK_NULLABLE_VARIANT_EQ(arr[0], std::string_view("a"));
                CHECK_NULLABLE_VARIANT_EQ(arr[1], std::string_view("a"));
                CHECK_NULLABLE_VARIANT_EQ(arr[2], std::string_view("b"));
                REQUIRE(arr.dictionary().has_value());
                REQUIRE_EQ(arr.dictionary()->size(), 2u);

                arr[0] = nullval;
                CHECK_FALSE(arr[0].has_value());
                CHECK_EQ(arr.null_count(), 1);
                CHECK_NULLABLE_VARIANT_EQ(arr[1], std::string_view("a"));
                CHECK_NULLABLE_VARIANT_EQ(arr[2], std::string_view("b"));
                REQUIRE_EQ(arr.dictionary()->size(), 2u);
                REQUIRE_EQ(arr.size(), 3u);

                // The last reference to "a" is cleared: "a" is dropped and "b" becomes key 0.
                arr[1] = nullval;
                CHECK_FALSE(arr[1].has_value());
                CHECK_FALSE(arr[0].has_value());
                CHECK_EQ(arr.null_count(), 2);
                CHECK_NULLABLE_VARIANT_EQ(arr[2], std::string_view("b"));
                REQUIRE_EQ(arr.dictionary()->size(), 1u);

                arr[0] = arr[2];
                CHECK_NULLABLE_VARIANT_EQ(arr[0], std::string_view("b"));
                CHECK_NULLABLE_VARIANT_EQ(arr[2], std::string_view("b"));
                CHECK_EQ(arr.null_count(), 1);
                REQUIRE_EQ(arr.dictionary()->size(), 1u);
            }

            SUBCASE("union rows replace payloads and accept nulls")
            {
                std::vector<array> children{
                    array(primitive_array<std::int32_t>(std::vector<std::int32_t>{1, 2, 3})),
                    array(string_array(std::vector<std::string>{"x", "y", "z"}))
                };
                sparse_union_array union_arr(
                    std::move(children),
                    sparse_union_array::type_id_buffer_type{std::vector<std::uint8_t>{0, 1, 1}}
                );
                array arr(std::move(union_arr));
                REQUIRE_EQ(arr.size(), 3u);
                CHECK_NULLABLE_VARIANT_EQ(arr[0], std::int32_t(1));
                CHECK_NULLABLE_VARIANT_EQ(arr[1], std::string_view("y"));

                arr[0] = make_nullable(std::int32_t(42));
                CHECK_NULLABLE_VARIANT_EQ(arr[0], std::int32_t(42));
                CHECK_NULLABLE_VARIANT_EQ(arr[1], std::string_view("y"));

                arr[1] = nullval;
                CHECK_FALSE(arr[1].has_value());
                CHECK_NULLABLE_VARIANT_EQ(arr[0], std::int32_t(42));
                CHECK_NULLABLE_VARIANT_EQ(arr[2], std::string_view("z"));
                CHECK_EQ(arr.size(), 3u);
            }

            SUBCASE("run-end writes split runs and reject other payload types")
            {
                array acc_lengths(primitive_array<std::int32_t>(
                    std::vector<std::int32_t>{1, 3, 6, 7, 8}
                ));
                array encoded(primitive_array<std::uint64_t>(
                    std::vector<std::uint64_t>{1, 0, 42, 0, 9},
                    std::vector<std::size_t>{1, 3}
                ));
                run_end_encoded_array ree(std::move(acc_lengths), std::move(encoded));
                array arr(std::move(ree));
                REQUIRE_EQ(arr.size(), 8u);
                CHECK_EQ(arr.data_type(), data_type::RUN_ENCODED);
                CHECK_EQ(arr.null_count(), 3);
                CHECK_NULLABLE_VARIANT_EQ(arr[3], std::uint64_t(42));

                arr[3] = make_nullable(std::uint64_t(7));
                REQUIRE_EQ(arr.size(), 8u);
                CHECK_NULLABLE_VARIANT_EQ(arr[3], std::uint64_t(7));
                CHECK_NULLABLE_VARIANT_EQ(arr[4], std::uint64_t(42));
                CHECK_EQ(arr.null_count(), 3);

                arr[4] = nullval;
                REQUIRE_EQ(arr.size(), 8u);
                CHECK_FALSE(arr[4].has_value());
                CHECK_NULLABLE_VARIANT_EQ(arr[3], std::uint64_t(7));
                CHECK_NULLABLE_VARIANT_EQ(arr[5], std::uint64_t(42));
                CHECK_NULLABLE_VARIANT_EQ(arr[7], std::uint64_t(9));
                CHECK_EQ(arr.null_count(), 4);

                CHECK_THROWS_AS(arr[5] = make_nullable<float64_t>(1.0), std::invalid_argument);
                REQUIRE_EQ(arr.size(), 8u);
                CHECK_NULLABLE_VARIANT_EQ(arr[5], std::uint64_t(42));
                CHECK_FALSE(arr[4].has_value());
                CHECK_NULLABLE_VARIANT_EQ(arr[3], std::uint64_t(7));
                CHECK_EQ(arr.null_count(), 4);
            }
        }

        TEST_CASE("dynamic value conversion")
        {
            SUBCASE("creates null, string, and binary arrays")
            {
                const array null_array = array_make_from_element(array::value_type{nullable<null_type>{}});
                const array string = array_make_from_element(make_nullable(std::string{"text"}));
                const array binary = array_make_from_element(
                    make_nullable(std::vector<byte_t>{byte_t{1}, byte_t{2}})
                );

                CHECK_EQ(null_array.data_type(), data_type::NA);
                CHECK_FALSE(null_array[0].has_value());
                CHECK_EQ(string.data_type(), data_type::STRING);
                CHECK_EQ(string.size(), 1u);
                CHECK_EQ(binary.data_type(), data_type::BINARY);
                CHECK_EQ(binary.size(), 1u);
            }

            SUBCASE("creates timestamp and decimal arrays")
            {
                // Timestamp values carry a date::time_zone*, obtained via
                // date::locate_zone, which requires the IANA timezone database at
                // runtime. The emscripten environment has none (test_timestamp_array.cpp
                // is excluded from the wasm build for the same reason,
                // test/CMakeLists.txt), so timestamp coverage is native-only.
#if !defined(__EMSCRIPTEN__)
                const auto timestamp_value = timestamp_second{
                    date::locate_zone("UTC"),
                    date::sys_time<std::chrono::seconds>{std::chrono::seconds{1}}
                };
                const array timestamp = array_make_from_element(
                    array::value_type{nullable<timestamp_second>{timestamp_value}}
                );
                CHECK_EQ(timestamp.data_type(), data_type::TIMESTAMP_SECONDS);
                CHECK_EQ(timestamp.size(), 1u);
#endif
                const auto decimal_value = decimal<std::int32_t>{123, 2};
                const array decimal_array = array_make_from_element(make_nullable(decimal_value));

                CHECK_EQ(decimal_array.data_type(), data_type::DECIMAL32);
                CHECK_EQ(decimal_array.size(), 1u);
            }

            SUBCASE("rejects nested values that refer to no data")
            {
                CHECK_THROWS_AS(array_make_from_element(make_nullable(map_value{})), std::invalid_argument);
                CHECK_THROWS_AS(array_make_from_element(make_nullable(list_value{})), std::invalid_argument);
            }
        }

        TEST_CASE("push_back on string array")
        {
            // variable_size_binary path: no native push_back, insert fallback.
            array arr(sparrow::string_array{std::vector<std::string>{"a", "b"}});
            arr.push_back(make_nullable(std::string("c")));
            CHECK(arr == array(sparrow::string_array{std::vector<std::string>{"a", "b", "c"}}));
        }

        TEST_CASE("resize on string array")
        {
            array arr(sparrow::string_array{std::vector<std::string>{"a", "b"}});
            arr.resize(4, make_nullable(std::string("z")));
            CHECK(arr == array(sparrow::string_array{std::vector<std::string>{"a", "b", "z", "z"}}));
            arr.resize(1);
            CHECK(arr == array(sparrow::string_array{std::vector<std::string>{"a"}}));
        }

        TEST_CASE("pop_back on string array")
        {
            array arr(sparrow::string_array{std::vector<std::string>{"a", "b", "c"}});
            arr.pop_back();
            CHECK(arr == array(sparrow::string_array{std::vector<std::string>{"a", "b"}}));
        }

        TEST_CASE("const_iterator dereference guards")
        {
            SUBCASE("dereferencing a default-constructed (null) iterator throws invalid_argument")
            {
                array::const_iterator it{};
                CHECK_THROWS_AS(*it, sparrow::contract_assertion_error);
            }

            SUBCASE("dereferencing end() throws out_of_range")
            {
                array ar(test::make_int_array({10, 20, 30}));
                CHECK_THROWS_AS(*ar.cend(), sparrow::contract_assertion_error);
            }

            SUBCASE("dereferencing end() of an empty array throws out_of_range")
            {
                array ar(test::make_int_array({}));
                // begin() == end() for an empty array; dereferencing it is still out-of-range
                CHECK_THROWS_AS(*ar.cbegin(), sparrow::contract_assertion_error);
            }

            SUBCASE("dereferencing a valid iterator does not throw")
            {
                array ar(test::make_int_array({42}));
                CHECK_NOTHROW(*ar.cbegin());
            }
        }

        TEST_CASE_TEMPLATE_DEFINE("name", AR, name_id)
        {
            constexpr size_t size = 10;
            using T = typename AR::inner_value_type;

            array spar = test::make_array<T>(size);
            CHECK_EQ(spar.name(), "test");
        }
        TEST_CASE_TEMPLATE_APPLY(name_id, testing_types);

        TEST_CASE_TEMPLATE_DEFINE("set_name", AR, set_name_id)
        {
            constexpr size_t size = 10;
            using T = typename AR::inner_value_type;

            array spar = test::make_array<T>(size);
            CHECK_EQ(spar.name(), "test");
            spar.set_name(std::nullopt);
            CHECK_EQ(spar.name(), std::nullopt);
            spar.set_name("new_name");
            CHECK_EQ(spar.name(), "new_name");
        }
        TEST_CASE_TEMPLATE_APPLY(set_name_id, testing_types);

        TEST_CASE_TEMPLATE_DEFINE("metadata", AR, metadata_id)
        {
            constexpr size_t size = 10;
            using T = typename AR::inner_value_type;

            array spar = test::make_array<T>(size);
            test_metadata(metadata_sample, *(spar.metadata()));
            spar.set_metadata<std::vector<metadata_pair>>(std::nullopt);
            CHECK_FALSE(spar.metadata().has_value());
            spar.set_metadata(metadata_sample_opt);
            test_metadata(metadata_sample, *(spar.metadata()));
        }
        TEST_CASE_TEMPLATE_APPLY(metadata_id, testing_types);

        TEST_CASE_TEMPLATE_DEFINE("offset_and_null_count", AR, offset_null_count_id)
        {
            constexpr size_t size = 10;
            constexpr size_t offset = 3;
            using T = typename AR::inner_value_type;

            SUBCASE("initial offset is 0")
            {
                array ar = test::make_array<T>(size);
                CHECK_EQ(ar.offset(), 0);
                CHECK_EQ(ar.null_count(), 0);
            }

            SUBCASE("offset after slicing")
            {
                array ar = test::make_array<T>(size);
                auto sliced = ar.slice(offset, size);
                CHECK_EQ(sliced.offset(), offset);
                CHECK_EQ(sliced.size(), size - offset);
            }

            SUBCASE("offset with initial offset")
            {
                array ar = test::make_array<T>(size, offset);
                CHECK_EQ(ar.offset(), offset);
                CHECK_EQ(ar.size(), size - offset);
            }
        }
        TEST_CASE_TEMPLATE_APPLY(offset_null_count_id, testing_types);


        TEST_CASE("with a dictionary")
        {
            using array_type = dictionary_encoded_array<int32_t>;

            // the words in the dictionary
            const std::vector<std::string> words{"zero", "one", "two", "three"};

            auto make_dictionary = [&]() -> array_type
            {
                using keys_buffer_type = typename array_type::keys_buffer_type;

                // the value array
                string_array values{words};

                // detyped array
                array values_arr(std::move(values));

                // the keys **data**
                keys_buffer_type keys{0, 1, 2, 3, 0, 1, 2, 3, 0, 1};

                // where nulls are
                std::vector<std::size_t> where_null{0};

                // create the array
                return array_type(
                    std::move(keys),
                    std::move(values_arr),
                    std::move(where_null),
                    "name",
                    metadata_sample_opt
                );
            };

            array_type dict = make_dictionary();
            array dict_arr{std::move(dict)};
            REQUIRE_EQ(dict_arr.size(), 10);

            CHECK_EQ(dict_arr.name(), "name");
            test_metadata(metadata_sample, *(dict_arr.metadata()));
            CHECK_EQ(dict_arr.data_type(), data_type::INT32);
            CHECK(dict_arr.dictionary().has_value());
            std::optional<array> dict_array_from_array = dict_arr.dictionary();
            CHECK_EQ(dict_array_from_array->data_type(), data_type::STRING);
        }

        TEST_CASE("without a dictionary")
        {
            sparrow::primitive_array<int32_t> primitives{0, 1, 2, 3, 0, 1, 2, 3, 0, 1};

            sparrow::array arr{std::move(primitives)};

            CHECK_EQ(arr.data_type(), data_type::INT32);
            CHECK_FALSE(arr.dictionary().has_value());
        }

        TEST_CASE("children")
        {
            SUBCASE("array with no children")
            {
                // Primitive arrays have no children
                sparrow::primitive_array<int32_t> primitives{0, 1, 2, 3};
                sparrow::array arr{std::move(primitives)};

                auto children = arr.children();
                CHECK_EQ(std::ranges::distance(children), 0);
            }

            SUBCASE("array with children - struct array")
            {
                // Create child arrays
                primitive_array<std::int16_t> flat_arr1(
                    {{std::int16_t(0), std::int16_t(1), std::int16_t(2)}, true, "child1"}
                );
                primitive_array<float32_t> flat_arr2({{3.0f, 4.0f, 5.0f}, true, "child2"});

                // Convert to detyped arrays
                array arr1(std::move(flat_arr1));
                array arr2(std::move(flat_arr2));
                std::vector<array> child_arrays{std::move(arr1), std::move(arr2)};

                // Create struct array
                struct_array struct_arr(
                    child_arrays,
                    false,
                    "struct_name",
                    std::optional<std::vector<metadata_pair>>{}
                );
                array arr(std::move(struct_arr));

                // Get children
                auto children = arr.children();

                // Check number of children
                CHECK_EQ(std::ranges::distance(children), 2);

                // Verify children are accessible
                std::vector<array> child_vec;
                for (const auto& child : children)
                {
                    child_vec.push_back(child);
                }

                CHECK_EQ(child_vec.size(), 2);
                CHECK_EQ(child_vec[0].size(), 3);
                CHECK_EQ(child_vec[1].size(), 3);
                CHECK_EQ(child_vec[0].name(), "child1");
                CHECK_EQ(child_vec[1].name(), "child2");
            }
        }

        TEST_CASE("growth, type mismatches and nested assignments")
        {
            using value_type = array::value_type;
            const value_type text{nullable<std::string>(std::string("x"))};

            SUBCASE("null and run-end arrays grow with an untyped null")
            {
                array nulls(null_array(2));
                nulls.resize(5);
                CHECK_EQ(nulls.size(), 5u);
                nulls.push_back(value_type{});
                CHECK_EQ(nulls.size(), 6u);
                CHECK_THROWS_AS(nulls.push_back(text), std::invalid_argument);
                CHECK_THROWS_AS(nulls.resize(8, text), std::invalid_argument);
                nulls.resize(1);
                CHECK_EQ(nulls.size(), 1u);

                array ree(run_end_encoded_array(
                    array(primitive_array<std::int32_t>(std::vector<std::int32_t>{2})),
                    array(primitive_array<std::int32_t>(std::vector<nullable<std::int32_t>>{7}))
                ));
                ree.resize(4);
                ree.push_back(value_type{});
                REQUIRE_EQ(ree.size(), 5u);
                CHECK(std::as_const(ree)[1].has_value());
                for (std::size_t i = 2; i < 5; ++i)
                {
                    CHECK_FALSE(std::as_const(ree)[i].has_value());
                }
            }

            SUBCASE("type mismatch is a typed exception")
            {
                array ints(test::make_int_array({1, 2}));
                CHECK_THROWS_AS(ints[0] = text, std::invalid_argument);
                CHECK_THROWS_AS(ints.push_back(text), std::invalid_argument);
                CHECK(ints == array(test::make_int_array({1, 2})));
            }

            SUBCASE("dense union takes a list value")
            {
                const array lists(list_array(
                    array(primitive_array<std::int16_t>(std::vector<std::int16_t>{1, 2, 3})),
                    list_array::offset_from_sizes(std::vector<std::size_t>{2, 1}),
                    true
                ));
                array arr(dense_union_array(
                    std::vector<array>{array(primitive_array<std::int32_t>(std::vector<std::int32_t>{10, 20}))},
                    dense_union_array::type_id_buffer_type{std::vector<std::uint8_t>{0, 0}},
                    dense_union_array::offset_buffer_type{std::vector<std::uint32_t>{0, 1}}
                ));
                arr[0] = value_type(lists[0]);
                CHECK(std::as_const(arr)[0] == lists[0]);
                CHECK_NULLABLE_VARIANT_EQ(arr[1], std::int32_t(20));
            }

            SUBCASE("a null map is assignable across key types")
            {
                const auto offsets = []
                {
                    return map_array::offset_from_sizes(std::vector<std::size_t>{1, 1});
                };
                map_array ints(
                    array(primitive_array<std::int32_t>(std::vector<std::int32_t>{1, 2})),
                    array(primitive_array<std::int32_t>(std::vector<std::int32_t>{3, 4})),
                    offsets()
                );
                map_array strings(
                    array(string_array(std::vector<std::string>{"a", "b"})),
                    array(primitive_array<std::int32_t>(std::vector<std::int32_t>{5, 6})),
                    offsets()
                );
                strings[1] = nullval;
                REQUIRE_FALSE(std::as_const(strings)[1].has_value());
                CHECK_NOTHROW(ints[0] = strings[1]);
                CHECK_FALSE(std::as_const(ints)[0].has_value());
            }
        }

        TEST_CASE("the first null written through a typed layout is visible to const reads")
        {
            const auto check = [](auto layout)
            {
                auto& proxy = ::sparrow::detail::array_access::get_arrow_proxy(layout);
                layout[1] = nullval;
                CHECK_FALSE(std::as_const(layout)[1].has_value());
                CHECK(std::as_const(layout)[0].has_value());
                // The buffer is published in the Arrow structure, so exports see the null too.
                REQUIRE(std::as_const(proxy).array().buffers[0] != nullptr);
                const auto* validity = static_cast<const std::uint8_t*>(std::as_const(proxy).array().buffers[0]);
                CHECK_EQ(validity[0] & 0b11, 0b01);
            };

            check(primitive_array<std::int32_t>(std::vector<std::int32_t>{1, 2}));
            check(list_array(
                array(primitive_array<std::int32_t>(std::vector<std::int32_t>{1, 2})),
                list_array::offset_from_sizes(std::vector<std::size_t>{1, 1}),
                true
            ));
        }

        TEST_CASE("dense union takes a map value, and rejected values leave nested arrays intact")
        {
            using value_type = array::value_type;
            const auto make_map = [](std::int32_t key)
            {
                return array(map_array(
                    array(primitive_array<std::int32_t>(std::vector<std::int32_t>{key, key + 1})),
                    array(primitive_array<std::int32_t>(std::vector<std::int32_t>{3, 4})),
                    map_array::offset_from_sizes(std::vector<std::size_t>{2})
                ));
            };

            const array maps = make_map(1);
            array unions(dense_union_array(
                std::vector<array>{array(primitive_array<std::int32_t>(std::vector<std::int32_t>{10, 20}))},
                dense_union_array::type_id_buffer_type{std::vector<std::uint8_t>{0, 0}},
                dense_union_array::offset_buffer_type{std::vector<std::uint32_t>{0, 1}}
            ));
            unions[0] = value_type(maps[0]);
            CHECK(std::as_const(unions)[0] == maps[0]);
            CHECK_NULLABLE_VARIANT_EQ(unions[1], std::int32_t(20));

            const value_type text{nullable<std::string>(std::string("x"))};
            array target = make_map(7);
            CHECK_THROWS(target[0] = text);
            CHECK(target == make_map(7));

            const auto make_list = []
            {
                return array(list_array(
                    array(primitive_array<std::int16_t>(std::vector<std::int16_t>{1, 2, 3})),
                    list_array::offset_from_sizes(std::vector<std::size_t>{2, 1}),
                    true
                ));
            };
            array list = make_list();
            CHECK_THROWS(list[0] = text);
            CHECK(list == make_list());
        }

#if defined(__cpp_lib_format)
        TEST_CASE("rejected writes throw before changing the array")
        {
            const auto make_lists = [](bool fixed)
            {
                array flat(test::make_int_array({1, 2, 3, 4}));
                if (fixed)
                {
                    return array(fixed_sized_list_array(std::uint64_t{2}, std::move(flat), true));
                }
                return array(list_array(
                    std::move(flat),
                    list_array::offset_from_sizes(std::vector<std::size_t>{2, 2}),
                    true
                ));
            };
            const array doubles(primitive_array<double>(std::vector<double>{1.5, 2.5, 3.5}));
            for (const bool fixed : {false, true})
            {
                CAPTURE(fixed);
                array lists = make_lists(fixed);
                const array::value_type wrong_type(make_nullable(list_value(&doubles, 0, 2)));
                CHECK_THROWS_AS(lists[0] = wrong_type, std::invalid_argument);
                CHECK_THROWS_AS(lists.push_back(wrong_type), std::invalid_argument);
                CHECK_THROWS_AS(lists.resize(4, wrong_type), std::invalid_argument);
                CHECK(lists == make_lists(fixed));
            }
            array fixed_lists = make_lists(true);
            const array flat(test::make_int_array({1, 2, 3}));
            const array::value_type wrong_size(make_nullable(list_value(&flat, 0, 3)));
            CHECK_THROWS_AS(fixed_lists[0] = wrong_size, std::invalid_argument);
            CHECK_THROWS_AS(fixed_lists.push_back(wrong_size), std::invalid_argument);
            CHECK(fixed_lists == make_lists(true));

            array ints(test::make_int_array({1, 2, 3}));
            CHECK_THROWS_AS(ints[0] = array::value_type(make_nullable(float64_t(1e20))), std::invalid_argument);
            CHECK_THROWS_AS(ints.push_back(array::value_type(make_nullable(float64_t(-1e20)))), std::invalid_argument);
            CHECK(ints == array(test::make_int_array({1, 2, 3})));
            ints[0] = array::value_type(make_nullable(float64_t(7.9)));
            // The fill value is irrelevant unless the array grows.
            ints.resize(3, array::value_type(make_nullable(std::string("x"))));
            ints.resize(1, array::value_type(make_nullable(std::string("x"))));
            CHECK(ints == array(test::make_int_array({7})));
        }

        TEST_CASE("writing view elements")
        {
            const std::string a = "first long string, buffer zero";
            const std::string b = "second long string, buffer one";
            const auto check_values = [](const array& arr, const std::vector<std::string>& expected)
            {
                REQUIRE_EQ(arr.size(), expected.size());
                for (std::size_t i = 0; i < expected.size(); ++i)
                {
                    CAPTURE(i);
                    CHECK_NULLABLE_VARIANT_EQ(arr[i], std::string_view(expected[i]));
                }
            };

            SUBCASE("views sharing bytes")
            {
                // The values are `a`, `a` and `b`, the first two reading the same bytes.
                const auto make_shared = [&]
                {
                    const auto length = static_cast<std::int32_t>(a.size());
                    const std::array<std::int32_t, 12> fields{length, 0, 0, 0, length, 0, 0, 0, length, 0, 0, length};
                    u8_buffer<std::uint8_t> views(sizeof(fields));
                    std::memcpy(views.data(), fields.data(), sizeof(fields));
                    std::vector<u8_buffer<std::uint8_t>> data;
                    data.emplace_back(a.size() + b.size());
                    std::ranges::copy(a + b, data[0].data());
                    return array(
                        string_view_array(std::size_t(3), std::move(views), std::move(data), std::vector<std::size_t>{})
                    );
                };
                for (const std::size_t size : {std::size_t(5), std::size_t(20), a.size(), std::size_t(50)})
                {
                    CAPTURE(size);
                    array arr = make_shared();
                    const std::string written(size, 'x');
                    arr[0] = array::value_type(make_nullable(written));
                    check_values(arr, {written, a, b});
                }
            }

            SUBCASE("many writes")
            {
                array arr(string_view_array(std::vector<std::string>{a, b, "short"}, true));
                std::vector<std::string> expected{a, b, "short"};
                for (std::size_t i = 0; i < 2000; ++i)
                {
                    const std::size_t index = i % 3;
                    expected[index] = std::string(13 + i % 40, static_cast<char>('a' + i % 26));
                    arr[index] = array::value_type(make_nullable(expected[index]));
                }
                check_values(arr, expected);
                // Replaced values do not pile up.
                CHECK_LT(::sparrow::detail::array_access::get_arrow_proxy(arr).buffers()[2].size(), 1000);
            }
        }

        TEST_CASE("fixed size layouts append nulls")
        {
            const auto ints = []
            {
                return array(test::make_int_array({1, 2}));
            };
            const auto lists_of = [](array flat)
            {
                return array(fixed_sized_list_array(std::uint64_t{2}, std::move(flat), true));
            };
            const auto binary = []
            {
                return array(fixed_width_binary_array(
                    std::vector<std::vector<byte_t>>{{byte_t{1}, byte_t{2}}, {byte_t{3}, byte_t{4}}},
                    true
                ));
            };
            std::vector<array> members;
            members.push_back(ints());
            std::vector<array> arrays;
            arrays.push_back(lists_of(ints()));
            arrays.push_back(lists_of(array(string_array(std::vector<std::string>{"a", "b"}))));
            arrays.push_back(lists_of(array(struct_array(std::move(members), true))));
            arrays.push_back(lists_of(lists_of(array(test::make_int_array({1, 2, 3, 4})))));
            arrays.push_back(lists_of(binary()));
            arrays.push_back(binary());

            for (array& arr : arrays)
            {
                CAPTURE(arr.data_type());
                const array original = arr;
                arr.push_back(array::value_type{});
                arr.resize(original.size() + 3);
                CHECK_EQ(arr.size(), original.size() + 3);
                CHECK_EQ(arr.null_count(), 3);
                CHECK(arr.slice(0, original.size()) == original);
                arr.resize(original.size());
                CHECK(arr == original);
            }

            fixed_sized_list_array typed(std::uint64_t{2}, array(test::make_int_array({1, 2, 3, 4})), true);
            typed.insert(typed.cbegin() + 1, make_nullable(list_value{}, false), 1);
            const array inserted(std::move(typed));
            CHECK_EQ(inserted.size(), 3);
            CHECK_EQ(inserted.null_count(), 1);
            CHECK_FALSE(inserted[1].has_value());
            const array expected = lists_of(array(test::make_int_array({1, 2, 3, 4})));
            CHECK(inserted.slice(0, 1) == expected.slice(0, 1));
            CHECK(inserted.slice(2, 3) == expected.slice(1, 2));
        }

        TEST_CASE("boolean, null and fixed width binary mutations")
        {
            array bools(primitive_array<bool>(std::vector<bool>{true, true}));
            bools.push_back(array::value_type{});
            bools.resize(4);
            CHECK_EQ(bools.null_count(), 2);
            CHECK_FALSE(std::as_const(bools)[2].has_value());
            CHECK_FALSE(std::as_const(bools)[3].has_value());

            array nulls(null_array(3));
            nulls.pop_back();
            nulls.erase(nulls.cbegin());
            CHECK_EQ(nulls.size(), 1);

            const auto make_binary = []
            {
                return array(fixed_width_binary_array(
                    std::vector<std::vector<byte_t>>{{byte_t{1}, byte_t{2}}},
                    true
                ));
            };
            array binary = make_binary();
            const array::value_type wrong_size(make_nullable(std::vector<byte_t>{byte_t{9}}));
            CHECK_THROWS_AS(binary[0] = wrong_size, std::invalid_argument);
            CHECK_THROWS_AS(binary.push_back(wrong_size), std::invalid_argument);
            CHECK_THROWS_AS(binary.resize(3, wrong_size), std::invalid_argument);
            CHECK(binary == make_binary());
        }

        TEST_CASE("nested mutations")
        {
            const auto lists = []
            {
                return array(list_array(
                    array(test::make_int_array({1, 2})),
                    list_array::offset_from_sizes(std::vector<std::size_t>{1, 1}),
                    true
                ));
            };
            const auto structs = [](array member)
            {
                std::vector<array> members;
                members.push_back(std::move(member));
                return array(struct_array(std::move(members), true));
            };
            const auto maps = [](array items)
            {
                return array(map_array(
                    array(test::make_int_array({1, 2})),
                    std::move(items),
                    map_array::offset_from_sizes(std::vector<std::size_t>{1, 1}),
                    true
                ));
            };

            SUBCASE("values holding nested views can be appended")
            {
                for (array arr : {structs(lists()), maps(lists())})
                {
                    const array other = arr;
                    arr.push_back(array::value_type(other[1]));
                    arr.resize(4);
                    REQUIRE_EQ(arr.size(), 4);
                    CHECK(std::as_const(arr)[2] == other[1]);
                    CHECK_FALSE(std::as_const(arr)[3].has_value());
                    CHECK(arr.slice(0, 2) == other);
                }
            }

            SUBCASE("several rows inserted from the same array")
            {
                array arr = maps(lists());
                const array original = arr;
                arr.insert(arr.cend(), arr.cbegin(), arr.cend());
                REQUIRE_EQ(arr.size(), 4);
                CHECK(arr.slice(0, 2) == original);
                CHECK(arr.slice(2, 4) == original);
            }

            SUBCASE("nested types are checked")
            {
                const array doubles(primitive_array<double>(std::vector<double>{1.5, 2.5}));
                const array double_lists(list_array(
                    array(doubles),
                    list_array::offset_from_sizes(std::vector<std::size_t>{1, 1}),
                    true
                ));
                const std::vector<std::pair<array, array>> cases{
                    {structs(array(test::make_int_array({1, 2}))), structs(array(doubles))},
                    {structs(lists()), structs(array(double_lists))},
                    {maps(lists()), maps(array(double_lists))}
                };
                for (const auto& [original, other] : cases)
                {
                    array arr = original;
                    CHECK_THROWS_AS(arr.push_back(array::value_type(other[0])), std::invalid_argument);
                    CHECK_THROWS_AS(arr.resize(3, array::value_type(other[0])), std::invalid_argument);
                    CHECK(arr == original);
                }
            }

            SUBCASE("sliced arrays reject mutation without changing")
            {
                array arr = lists().slice(1, 2);
                const array original = arr;
                CHECK_THROWS_AS(arr.pop_back(), std::logic_error);
                CHECK_THROWS_AS(arr.push_back(array::value_type{}), std::logic_error);
                CHECK(arr == original);
            }

            SUBCASE("null arrays accept ranges of nulls")
            {
                array nulls(null_array(2));
                nulls.insert(nulls.cend(), nulls.cbegin(), nulls.cend());
                CHECK_EQ(nulls.size(), 4);
            }
        }

        TEST_CASE("an element reference formats like the element")
        {
            array ints(test::make_int_array({1, 2}));
            CHECK_EQ(std::format("{}", ints[1]), std::format("{}", std::as_const(ints)[1]));
            std::ostringstream os;
            os << ints[1];
            CHECK_EQ(os.str(), std::format("{}", std::as_const(ints)[1]));
        }
#endif
    }
}