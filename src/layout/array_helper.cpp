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
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or mplied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "sparrow/layout/array_helper.hpp"

#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "sparrow/array.hpp"
#include "sparrow/layout/array_registry.hpp"
#include "sparrow/list_array.hpp"
#include "sparrow/map_array.hpp"
#include "sparrow/timestamp_array.hpp"
#include "sparrow/variable_size_binary_array.hpp"

namespace sparrow
{
    namespace
    {

        // Returns the active alternative of value if it is T, nullptr otherwise (also when T is not
        // an alternative). Unlike a std::visit, this instantiates nothing per alternative.
        template <class T>
        const T* get_alternative(const array_traits::value_type& value)
        {
            using variant_type = array_traits::value_type::base_type;
            if constexpr (mpl::contains<mpl::rename<variant_type, mpl::typelist>, T>())
            {
                return std::get_if<T>(&static_cast<const variant_type&>(value));
            }
            else
            {
                return nullptr;
            }
        }

        template <class Value>
        array array_make_from_element_impl(Value&& value)
        {
            using value_type = std::remove_cvref_t<Value>;

            auto visitor = []<typename T>(T&& typed_value) -> array
            {
                using nullable_type = std::remove_cvref_t<T>;
                using source_value_type = std::remove_cvref_t<typename nullable_type::value_type>;
                const bool has_value = typed_value.has_value();
                auto make_stored_value = [&]() -> nullable<source_value_type>
                {
                    if constexpr (std::is_lvalue_reference_v<T>)
                    {
                        return nullable<source_value_type>(source_value_type(typed_value.get()), has_value);
                    }
                    else
                    {
                        return nullable<source_value_type>(std::forward<T>(typed_value));
                    }
                };

                if constexpr (std::same_as<source_value_type, null_type>)
                {
                    return array{null_array(1)};
                }
                else if constexpr (std::same_as<source_value_type, std::string>)
                {
                    std::vector<nullable<std::string>> values;
                    values.emplace_back(make_stored_value());
                    return array{string_array(std::move(values))};
                }
                else if constexpr (std::same_as<source_value_type, std::vector<byte_t>>)
                {
                    std::vector<nullable<source_value_type>> values;
                    values.emplace_back(make_stored_value());
                    return array{binary_array(std::move(values))};
                }
                else if constexpr (std::same_as<source_value_type, struct_value>)
                {
                    // A struct value owns its fields, so a one-element struct array can be built
                    // from it: one child array per field, holding that field's value.
                    if (!has_value)
                    {
                        return array{null_array(1)};
                    }
                    std::vector<array> children;
                    children.reserve(typed_value.get().size());
                    for (std::size_t i = 0; i < typed_value.get().size(); ++i)
                    {
                        children.push_back(array_make_from_element(typed_value.get()[i]));
                    }
                    return array{struct_array{std::move(children)}};
                }
                else if constexpr (std::same_as<source_value_type, list_value>)
                {
                    if (!has_value)
                    {
                        return array{null_array(1)};
                    }
                    auto values = typed_value.get().to_array();
                    const std::vector<std::size_t> sizes{values.size()};
                    return array{
                        list_array(std::move(values), list_array::offset_from_sizes(sizes), true)
                    };
                }
                else if constexpr (std::same_as<source_value_type, map_value>)
                {
                    if (!has_value)
                    {
                        return array{null_array(1)};
                    }
                    auto keys = typed_value.get().keys_to_array();
                    const std::vector<std::size_t> sizes{keys.size()};
                    return array{map_array(
                        std::move(keys),
                        typed_value.get().items_to_array(),
                        map_array::offset_from_sizes(sizes)
                    )};
                }
                else
                {
                    if constexpr (mpl::is_type_instance_of_v<source_value_type, timestamp>)
                    {
                        const auto* timezone = typed_value.get().get_time_zone();
                        std::vector<nullable<source_value_type>> values;
                        values.emplace_back(make_stored_value());
                        return array{timestamp_array<source_value_type>(timezone, std::move(values))};
                    }
                    else if constexpr (decimal_type<source_value_type>)
                    {
                        using integer_type = typename source_value_type::integer_type;
                        std::vector<integer_type> storage_values{typed_value.get().storage()};
                        std::vector<bool> validity{has_value};
                        constexpr std::size_t precision = sizeof(integer_type) == 4
                                                               ? 9
                                                               : sizeof(integer_type) == 8
                                                                     ? 18
                                                                     : sizeof(integer_type) == 16 ? 38 : 76;
                        return array(
                            decimal_array<source_value_type>(
                                std::move(storage_values),
                                std::move(validity),
                                precision,
                                typed_value.get().scale()
                            )
                        );
                    }
                    else
                    {
                        std::vector<nullable<source_value_type>> values;
                        values.emplace_back(make_stored_value());
                        return array(primitive_array_impl<source_value_type>(std::move(values)));
                    }
                }
            };

            return std::visit(visitor, std::forward<Value>(value));
        }

        template <class ARRAY>
        constexpr bool supports_element_insert_v = is_nullable_v<typename ARRAY::value_type>
                                                   && requires(
                                                       ARRAY& array,
                                                       typename ARRAY::const_iterator pos,
                                                       const typename ARRAY::value_type& typed_value,
                                                       std::size_t count
                                                   ) { array.insert(pos, typed_value, count); };

        // A layout supports assigning one element in place when its mutable operator[] yields a
        // nullable reference that can take the array value type, as mutable_array_base does.
        //
        // decimal_array is excluded: its element assignment scales the value with
        // `static_cast<storage_type>(size_t)`, which MSVC cannot compile for int128_t / int256_t.
        // Writing one element in place would instantiate that code even though it never runs, so
        // decimal children take the rebuild fallback instead.
        template <class T>
        struct is_decimal_array : std::false_type
        {
        };

        template <class T>
        struct is_decimal_array<decimal_array<T>> : std::true_type
        {
        };

        template <class ARRAY>
        constexpr bool is_map_array_v = std::same_as<std::remove_cvref_t<ARRAY>, map_array>;

        // A layout supports assigning one element in place when its mutable operator[] yields a
        // nullable reference (as mutable_array_base does) and writing through it is compilable.
        template <class ARRAY>
        constexpr bool
            supports_element_assign_v = is_nullable_v<typename ARRAY::value_type>
                                        && not is_decimal_array<ARRAY>::value
                                        && not is_map_array_v<ARRAY>
                                        && requires(ARRAY& a, std::size_t i) {
                                               { a[i] };
                                               requires is_nullable_v<std::remove_cvref_t<decltype(a[i])>>;
                                           };
    }

    array make_array_view(const array_wrapper& source)
    {
        return array{source.get_arrow_proxy().view()};
    }

    std::vector<array_traits::value_type> snapshot_array(const array& source)
    {
        std::vector<array_traits::value_type> result;
        result.reserve(source.size());
        for (const auto& value : source)
        {
            result.push_back(value);
        }
        return result;
    }

    std::vector<array_traits::value_type> snapshot_array(const array_wrapper& source)
    {
        const std::size_t size = array_size(source);
        std::vector<array_traits::value_type> result;
        result.reserve(size);
        for (std::size_t i = 0; i < size; ++i)
        {
            result.push_back(array_element(source, i));
        }
        return result;
    }

    namespace
    {
        bool is_empty_nested_value(const array_traits::value_type& value)
        {
            const auto& variant = static_cast<const array_traits::value_type::base_type&>(value);
            const auto* list = std::get_if<nullable<list_value>>(&variant);
            const auto* map = std::get_if<nullable<map_value>>(&variant);
            return (list != nullptr && list->has_value() && list->get().size() == 0)
                   || (map != nullptr && map->has_value() && map->get().size() == 0);
        }
    }

    void append_values(array& destination, const std::vector<array_traits::value_type>& values)
    {
        for (const auto& value : values)
        {
            // An empty list or map value may refer to no data, e.g. the default fields of a null struct.
            if (is_empty_nested_value(value))
            {
                insert_element(destination, destination.size(), value);
                continue;
            }
            array source = array_make_from_element(value);
            if (source.data_type() == destination.data_type())
            {
                destination.insert(destination.cend(), source.cbegin(), source.cend());
            }
            else
            {
                // Untyped nulls and other layouts of the same value type; throws for the rest.
                insert_element(destination, destination.size(), value);
            }
        }
    }

    void append_values(array& destination, std::vector<array_traits::value_type>&& values)
    {
        for (auto& value : values)
        {
            if (is_empty_nested_value(value))
            {
                insert_element(destination, destination.size(), value);
                continue;
            }
            array source = array_make_from_element(std::move(value));
            destination.insert(destination.cend(), source.cbegin(), source.cend());
        }
    }

    void insert_element(array& destination, std::size_t pos, const array_traits::value_type& value)
    {
        destination.visit(
            [&](const auto& destination_impl)
            {
                using destination_array_type = std::decay_t<decltype(destination_impl)>;
                // From the schema: parameterized types have no format derivable from their data type.
                const std::string destination_format{
                    detail::array_access::get_arrow_proxy(destination).format()
                };
                if constexpr (supports_element_insert_v<destination_array_type>)
                {
                    using element_type = typename destination_array_type::value_type;
                    const auto* typed_value = get_alternative<element_type>(value);
                    // An untyped null is a null of whatever type the destination holds.
                    const element_type null_element{};
                    if (typed_value == nullptr && std::holds_alternative<nullable<null_type>>(
                            static_cast<const array_traits::value_type::base_type&>(value)
                        ))
                    {
                        typed_value = &null_element;
                    }
                    if (typed_value == nullptr)
                    {
                        throw std::invalid_argument(
                            "insert_element: value type does not match the destination array value "
                            "type (destination format: "
                            + destination_format + ")"
                        );
                    }
                    if constexpr (requires { destination_impl.check_value_type(typed_value->get()); })
                    {
                        if (typed_value->has_value())
                        {
                            destination_impl.check_value_type(typed_value->get());
                        }
                    }
                    auto& mutable_destination = const_cast<destination_array_type&>(destination_impl);
                    auto insert_pos = std::next(mutable_destination.cbegin(), static_cast<std::ptrdiff_t>(pos));
                    mutable_destination.insert(insert_pos, *typed_value, 1);
                }
                else
                {
                    throw std::runtime_error(
                        "insert_element: destination array does not support insert(value, count) "
                        "(destination format: "
                        + destination_format + ")"
                    );
                }
            }
        );
    }

    // Compile-time guard: the in-place path must never instantiate decimal_array::assign, whose
    // scaling code does not compile with MSVC for int128_t / int256_t (see the comment next to
    // supports_element_assign_v). A struct with a decimal child then takes the rebuild fallback.
    static_assert(
        not supports_element_assign_v<decimal_array<decimal<int128_t>>>
            && not supports_element_assign_v<decimal_array<decimal<int256_t>>>,
        "decimal_array must not take the in-place element assignment path"
    );

    bool supports_element_assignment(const array& destination)
    {
        // array::visit is the const overload only, so it returns void: collect the answer instead
        // of returning it from the visitor.
        bool supported = false;
        destination.visit(
            [&supported](const auto& destination_impl)
            {
                using destination_array_type = std::decay_t<decltype(destination_impl)>;
                supported = supports_element_assign_v<destination_array_type>;
            }
        );
        return supported;
    }

    bool element_assignment_accepts(const array& destination, const array_traits::value_type& value)
    {
        using variant_type = typename array_traits::value_type::base_type;
        const auto& value_variant = static_cast<const variant_type&>(value);

        bool accepts = false;
        destination.visit(
            [&](const auto& destination_impl)
            {
                using destination_array_type = std::decay_t<decltype(destination_impl)>;
                if constexpr (supports_element_assign_v<destination_array_type>)
                {
                    using expected_type = typename destination_array_type::value_type;
                    if constexpr (mpl::contains<mpl::rename<variant_type, mpl::typelist>, expected_type>())
                    {
                        accepts = std::holds_alternative<expected_type>(value_variant);
                        if constexpr (std::same_as<destination_array_type, struct_array>)
                        {
                            const auto* expected = std::get_if<expected_type>(&value_variant);
                            // A default struct value has no fields: its set_value fills them.
                            if (expected == nullptr || !expected->has_value() || expected->get().size() == 0)
                            {
                                return;
                            }
                            const auto& children = detail::array_access::get_arrow_proxy(destination).children();
                            accepts = expected->get().size() == children.size();
                            for (std::size_t i = 0; accepts && i < children.size(); ++i)
                            {
                                const auto child = array_factory(children[i].view());
                                accepts = element_assignment_accepts(make_array_view(*child), expected->get()[i]);
                            }
                        }
                        if constexpr (requires(const expected_type& expected) {
                                          destination_impl.check_value_type(expected.get());
                                      })
                        {
                            // Reject a wrong element type or size before any field is written.
                            const auto* expected = std::get_if<expected_type>(&value_variant);
                            if (expected != nullptr && expected->has_value())
                            {
                                destination_impl.check_value_type(expected->get());
                            }
                        }
                    }
                }
            }
        );
        return accepts;
    }

    void set_element(array& destination, std::size_t pos, const array_traits::value_type& value)
    {
        destination.visit(
            [&](const auto& destination_impl)
            {
                using destination_array_type = std::decay_t<decltype(destination_impl)>;
                const std::string destination_format{
                    data_type_to_format(detail::get_data_type_from_array<destination_array_type>::get())
                };
                if constexpr (supports_element_assign_v<destination_array_type>)
                {
                    const auto* typed_value = get_alternative<typename destination_array_type::value_type>(value);
                    if (typed_value == nullptr)
                    {
                        throw std::invalid_argument(
                            "set_element: value type does not match the destination array value "
                            "type (destination format: "
                            + destination_format + ")"
                        );
                    }
                    SPARROW_ASSERT_TRUE(pos < destination_impl.size());
                    // The layout is owned by a mutable array: writing one element does
                    // not change its length, so it writes through the very buffers the
                    // array exposes (unlike insert, which may reallocate).
                    auto& mutable_destination = const_cast<destination_array_type&>(destination_impl);
                    mutable_destination[pos] = *typed_value;
                }
                else
                {
                    throw std::runtime_error(
                        "set_element: destination array does not support in-place element assignment "
                        "(destination format: "
                        + destination_format + ")"
                    );
                }
            }
        );
    }

    std::size_t array_size(const array_wrapper& ar)
    {
        return visit(
            [](const auto& impl)
            {
                return impl.size();
            },
            ar
        );
    }

    bool array_has_value(const array_wrapper& ar, std::size_t index)
    {
        return visit(
            [index](const auto& impl)
            {
                return impl[index].has_value();
            },
            ar
        );
    }

    array_traits::const_reference array_element(const array_wrapper& ar, std::size_t index)
    {
        using return_type = array_traits::const_reference;
        return visit(
            [index](const auto& impl) -> return_type
            {
                return return_type(impl[index]);
            },
            ar
        );
    }

    array_traits::inner_value_type array_default_element_value(const array_wrapper& ar)
    {
        using return_type = array_traits::inner_value_type;
        return visit(
            []<typename T>(const T& impl) -> return_type
            {
                using value_type = T::inner_value_type;
                return value_type();
            },
            ar
        );
    }

    array_traits::value_type array_default_value(const array_wrapper& ar)
    {
        const auto value = array_default_element_value(ar);
        return std::visit(
            []<typename T>(const T& element) -> array_traits::value_type
            {
                return nullable<T>(element);
            },
            value
        );
    }

    array array_make_from_element(const array_traits::value_type& value)
    {
        return array_make_from_element_impl(value);
    }

    array array_make_from_element(array_traits::value_type&& value)
    {
        return array_make_from_element_impl(std::move(value));
    }

    array array_empty_like(const array& source)
    {   
        return source.slice(0, 0);
    }
}
