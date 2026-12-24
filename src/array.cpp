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

#include "sparrow/array.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "sparrow/arrow_interface/arrow_array.hpp"
#include "sparrow/arrow_interface/arrow_array_schema_info_utils.hpp"
#include "sparrow/arrow_interface/arrow_array_schema_proxy.hpp"
#include "sparrow/arrow_interface/arrow_schema.hpp"
#include "sparrow/layout/array_factory.hpp"
#include "sparrow/layout/array_helper.hpp"
#include "sparrow/utils/contracts.hpp"

namespace sparrow
{
    namespace
    {
        // Compares the dynamic types of two array wrappers.
        //
        // typeid(a) == typeid(b) is a pointer comparison under libc++ since C++11: with
        // -fvisibility=hidden, the library and its client each keep their own type_info for the
        // same type, so the comparison is false even when both objects are identical layouts.
        // Comparing the mangled names is equivalent for identity and independent of the image.
        bool same_dynamic_type(const array_wrapper& lhs, const array_wrapper& rhs)
        {
            return std::strcmp(typeid(lhs).name(), typeid(rhs).name()) == 0;
        }

        // Whether one array is a view (or a slice view) of the other. Views share the children table
        // and the buffer addresses of the array they were made from, whoever owns the C structures.
        bool shares_memory(const arrow_proxy& lhs, const arrow_proxy& rhs)
        {
            if (lhs.array().children != nullptr && lhs.array().children == rhs.array().children)
            {
                return true;
            }
            return std::ranges::any_of(
                lhs.buffers(),
                [&rhs](const auto& lhs_buffer)
                {
                    return lhs_buffer.data() != nullptr
                           && std::ranges::any_of(
                               rhs.buffers(),
                               [&lhs_buffer](const auto& rhs_buffer)
                               {
                                   return lhs_buffer.data() == rhs_buffer.data();
                               }
                           );
                }
            );
        }

        template <class Array, class Iterator>
        void insert_repeated(
            Array& destination,
            std::size_t index,
            Iterator first,
            Iterator last,
            std::size_t count
        )
        {
            const auto inserted_size = static_cast<std::ptrdiff_t>(std::distance(first, last));
            auto current_index = static_cast<std::ptrdiff_t>(index);
            for (std::size_t copy = 0; copy < count; ++copy)
            {
                destination.insert(
                    std::next(destination.cbegin(), current_index),
                    first,
                    last
                );
                current_index += inserted_size;
            }
        }
    }

    array::array(ArrowArray&& array, ArrowSchema&& schema)
        : p_array(array_factory(arrow_proxy(std::move(array), std::move(schema))))
    {
    }

    array::array(ArrowArray&& array, ArrowSchema* schema)
        : p_array(array_factory(arrow_proxy(std::move(array), schema)))
    {
    }

    array::array(ArrowArray* array, ArrowSchema* schema)
        : p_array(array_factory(arrow_proxy(array, schema)))
    {
    }

    array::array(arrow_proxy&& ap)
        : p_array(array_factory(std::move(ap)))
    {
    }

    enum data_type array::data_type() const
    {
        return p_array->data_type();
    }

    std::optional<array> array::dictionary() const
    {
        const std::unique_ptr<arrow_proxy>& dict = get_arrow_proxy().dictionary();
        if (dict)
        {
            arrow_proxy& ap = *dict;
            return array{&(ap.array()), &(ap.schema())};
        }
        else
        {
            return std::nullopt;
        }
    }

    std::optional<std::string_view> array::name() const
    {
        return get_arrow_proxy().name();
    }

    void array::set_name(std::optional<std::string_view> name)
    {
        get_arrow_proxy().set_name(name);
    }

    std::optional<key_value_view> array::metadata() const
    {
        return get_arrow_proxy().metadata();
    }

    bool array::empty() const
    {
        return size() == size_type(0);
    }

    array::size_type array::size() const
    {
        return array_size(*p_array);
    }

    array::size_type array::offset() const
    {
        return static_cast<size_type>(get_arrow_proxy().offset());
    }

    std::int64_t array::null_count() const
    {
        return get_arrow_proxy().null_count();
    }

    array::const_reference array::at(size_type index) const
    {
        if (index >= size())
        {
            throw std::out_of_range("array::at: index out of range");
        }
        return array_element(*p_array, index);
    }

    array::const_reference array::operator[](size_type index) const
    {
        return array_element(*p_array, index);
    }

    array::reference array::operator[](size_type index)
    {
        SPARROW_ASSERT_TRUE(index < size());
        return reference(*this, index);
    }

    array::reference::operator array::const_reference() const
    {
        return std::as_const(*p_array)[m_index];
    }

    array::reference::operator array::value_type() const
    {
        return value_type(std::as_const(*p_array)[m_index]);
    }

    bool array::reference::has_value() const
    {
        return array_has_value(*p_array->p_array, m_index);
    }

    array::reference& array::reference::operator=(const value_type& value)
    {
        p_array->set_value(m_index, value);
        return *this;
    }

    array::reference& array::reference::operator=(const reference& rhs)
    {
        if (p_array != rhs.p_array || m_index != rhs.m_index)
        {
            operator=(static_cast<value_type>(rhs));
        }
        return *this;
    }

    array::reference& array::reference::operator=(reference&& rhs)
    {
        return operator=(static_cast<const reference&>(rhs));
    }

    array::const_reference array::front() const
    {
        SPARROW_ASSERT_TRUE(!empty());
        return (*this)[0];
    }

    array::const_reference array::back() const
    {
        SPARROW_ASSERT_TRUE(!empty());
        return (*this)[size() - 1];
    }

    array array::view() const
    {
        return {get_arrow_proxy().view()};
    }

    bool array::is_view() const
    {
        return get_arrow_proxy().is_view();
    }

    bool array::is_dictionary() const
    {
        return p_array->is_dictionary();
    }

    array array::slice(size_type start, size_type end) const
    {
        SPARROW_ASSERT_TRUE(start <= end);
        return {get_arrow_proxy().slice(start, end)};
    }

    array array::slice_view(size_type start, size_type end) const
    {
        SPARROW_ASSERT_TRUE(start <= end);
        return {get_arrow_proxy().slice_view(start, end)};
    }

    void array::slice_inplace(size_type start, size_type end)
    {
        SPARROW_ASSERT_TRUE(start <= end);
        get_arrow_proxy().slice_inplace(start, end);
    }

    array::iterator array::insert(const_iterator pos, const_iterator first, const_iterator last)
    {
        return insert(pos, first, last, 1);
    }

    array::iterator
    array::insert(const_iterator pos, const_iterator first, const_iterator last, size_type count)
    {
        SPARROW_ASSERT_TRUE(pos.p_object == this);
        SPARROW_ASSERT_TRUE(first.p_object != nullptr);
        SPARROW_ASSERT_TRUE(first.p_object == last.p_object);

        const array& source = *first.p_object;
        const size_type pos_index = pos.m_index;
        const size_type first_index = first.m_index;
        const size_type last_index = last.m_index;

        SPARROW_ASSERT_TRUE(source.data_type() == this->data_type());
        SPARROW_ASSERT_TRUE(pos_index <= size());
        SPARROW_ASSERT_TRUE(first_index <= last_index);
        SPARROW_ASSERT_TRUE(last_index <= source.size());

        if (count == 0 || first_index == last_index)
        {
            return cbegin() + static_cast<iterator::difference_type>(pos_index);
        }

        // The insertion may free the memory the source refers to: read from a copy of the source when
        // it is a view of this array. When it is this very array, flat values are snapshotted below,
        // but nested elements are views into their array and need the copy too.
        const arrow_proxy& source_proxy = source.get_arrow_proxy();
        const bool needs_copy = &source_proxy == &get_arrow_proxy()
                                    ? !source_proxy.children().empty()
                                          || (source_proxy.dictionary()
                                              && !source_proxy.dictionary()->children().empty())
                                    : shares_memory(source_proxy, get_arrow_proxy());
        if (needs_copy)
        {
            const array copy(source);
            const auto begin = copy.cbegin();
            return insert(
                pos,
                begin + static_cast<iterator::difference_type>(first_index),
                begin + static_cast<iterator::difference_type>(last_index),
                count
            );
        }

        const auto& destination_wrapper = *p_array;
        const auto& source_wrapper = *source.p_array;
        SPARROW_ASSERT_TRUE(same_dynamic_type(destination_wrapper, source_wrapper));
        visit(
            [this, &source, pos_index, first_index, last_index, count](const auto& array_impl)
            {
                using array_type = std::remove_cvref_t<decltype(array_impl)>;
                array_type& destination = unwrap_array<array_type>(*p_array);
                const array_type& source_array = unwrap_array<array_type>(*source.p_array);

                if constexpr (requires {
                                  destination.insert(
                                      destination.cbegin(),
                                      source_array.cbegin(),
                                      source_array.cbegin()
                                  );
                              })
                {
                    const auto source_first = std::next(
                        source_array.cbegin(),
                        static_cast<std::ptrdiff_t>(first_index)
                    );
                    const auto source_last = std::next(
                        source_array.cbegin(),
                        static_cast<std::ptrdiff_t>(last_index)
                    );
                    if (&destination == &source_array)
                    {
                        using snapshot_type = std::conditional_t<
                            std::same_as<typename array_type::value_type, array_traits::const_reference>,
                            array_traits::value_type,
                            typename array_type::value_type>;
                        const std::vector<snapshot_type> values(source_first, source_last);
                        insert_repeated(destination, pos_index, values.cbegin(), values.cend(), count);
                    }
                    else
                    {
                        const auto values = std::ranges::subrange(source_first, source_last)
                                            | std::views::transform(
                                                [](const auto& element) -> typename array_type::value_type
                                                {
                                                    return typename array_type::value_type(element);
                                                }
                                            );
                        insert_repeated(destination, pos_index, values.begin(), values.end(), count);
                    }
                }
                else if constexpr (std::same_as<array_type, null_array>)
                {
                    destination.resize(destination.size() + (last_index - first_index) * count);
                }
                else
                {
                    SPARROW_ASSERT_TRUE(false);
                }
            }
        );

        return cbegin() + static_cast<iterator::difference_type>(pos_index);
    }

    array::iterator array::erase(const_iterator pos)
    {
        SPARROW_ASSERT_TRUE(pos.p_object == this);
        SPARROW_ASSERT_TRUE(pos.m_index < size());
        return erase(pos, pos + 1);
    }

    array::iterator array::erase(const_iterator first, const_iterator last)
    {
        SPARROW_ASSERT_TRUE(first.p_object == this && last.p_object == this);

        const size_type first_index = first.m_index;
        const size_type last_index = last.m_index;

        SPARROW_ASSERT_TRUE(first_index <= last_index);
        SPARROW_ASSERT_TRUE(last_index <= size());

        const auto count = last_index - first_index;
        if (count == 0)
        {
            return cbegin() + static_cast<iterator::difference_type>(first_index);
        }

        visit(
            [this, first_index, count](const auto& array_impl)
            {
                using array_type = std::remove_cvref_t<decltype(array_impl)>;
                array_type& wrapped_array = unwrap_array<array_type>(*p_array);

                if constexpr (requires { wrapped_array.erase(wrapped_array.cbegin(), wrapped_array.cbegin()); })
                {
                    auto erase_first = std::next(wrapped_array.cbegin(), static_cast<std::ptrdiff_t>(first_index));
                    auto erase_last = std::next(erase_first, static_cast<std::ptrdiff_t>(count));
                    wrapped_array.erase(erase_first, erase_last);
                }
                else if constexpr (std::same_as<array_type, null_array>)
                {
                    wrapped_array.resize(wrapped_array.size() - count);
                }
                else
                {
                    SPARROW_ASSERT_TRUE(false);
                }
            }
        );

        return cbegin() + static_cast<iterator::difference_type>(first_index);
    }

    namespace
    {
        template <typename To, typename From>
        concept same_or_arithmetic = std::same_as<To, From>
                                     || (std::is_arithmetic_v<To> && std::is_arithmetic_v<From>);

        template <typename To, typename From>
        concept convertible_nullable = requires(const From& from) { To(from); }
                                      && same_or_arithmetic<
                                          std::remove_cvref_t<decltype(nullable_get(std::declval<const From&>()))>,
                                          std::remove_cvref_t<decltype(nullable_get(std::declval<To&>()))>>;

        // A separate template: inside convert_to_typed's generic lambda, expressions depending only
        // on the target type would be instantiated even for branches that are not taken.
        template <typename To>
        void check_integer_range(double value)
        {
            // Converting an out of range floating point value is undefined behavior.
            const auto truncated = std::trunc(value);
            if (!(truncated >= static_cast<double>(std::numeric_limits<To>::min())
                  && truncated < static_cast<double>(std::numeric_limits<To>::max()) + 1.0))
            {
                throw std::invalid_argument("array: value is out of the element type range");
            }
        }

        template <typename typed_value>
        typed_value convert_to_typed(const array::value_type& value)
        {
            return std::visit(
                [](const auto& alt) -> typed_value
                {
                    using alt_type = std::remove_cvref_t<decltype(alt)>;
                    if constexpr (std::same_as<alt_type, nullable<null_type>>)
                    {
                        // nullval first: nullable<bool> also converts from alt, as a valid false.
                        if constexpr (requires { typed_value(nullval); })
                        {
                            return typed_value(nullval);
                        }
                        else
                        {
                            return typed_value(alt);
                        }
                    }
                    else if constexpr (convertible_nullable<typed_value, alt_type>)
                    {
                        using from = std::remove_cvref_t<decltype(nullable_get(alt))>;
                        using to = std::remove_cvref_t<decltype(nullable_get(std::declval<typed_value&>()))>;
                        if constexpr (std::is_arithmetic_v<from> && !std::integral<from> && std::integral<to>
                                      && !std::same_as<to, bool>)
                        {
                            if (!alt.has_value())
                            {
                                return typed_value(nullval);
                            }
                            check_integer_range<to>(static_cast<double>(alt.get()));
                        }
                        return typed_value(alt);
                    }
                    else
                    {
                        throw std::invalid_argument("array: value type does not match the array element type");
                    }
                },
    #if SPARROW_GCC_11_2_WORKAROUND
                static_cast<const array::value_type::base_type&>(value)
    #else
                value
    #endif
            );
        }
    }

    namespace
    {
        // Some layouts restrict values beyond their C++ type: check before anything is modified.
        template <typename Array, typename typed_value>
        void check_typed_value(const Array& destination, const typed_value& value)
        {
            if constexpr (requires { destination.check_value_type(value.get()); })
            {
                if (value.has_value())
                {
                    destination.check_value_type(value.get());
                }
            }
        }

        void check_null_value(const array::value_type& value)
        {
            if (value.has_value())
            {
                throw std::invalid_argument("array: a null array can only hold null values");
            }
        }
    }

    void array::set_value(size_type index, const value_type& value)
    {
        SPARROW_ASSERT_TRUE(index < size());
        auto& proxy = get_arrow_proxy();
        if (!proxy.is_created_with_sparrow() || proxy.is_array_const() || proxy.is_schema_const())
        {
            throw arrow_proxy_exception("array::operator[]: cannot write to immutable or external Arrow structures");
        }
        const bool has_validity = has_bitmap(proxy.data_type());
        const auto old_null_count = has_validity ? proxy.null_count() : 0;
        const bool was_valid = has_validity && old_null_count >= 0 && proxy.bitmap()->test(index);
        visit(
            [this, index, &value, has_validity](const auto& array_impl)
            {
                using array_type = std::remove_cvref_t<decltype(array_impl)>;
                auto& destination = unwrap_array<array_type>(*p_array);
                using typed_value = typename array_type::value_type;

                if constexpr (std::same_as<array_type, run_end_encoded_array>)
                {
                    // Reject incompatible payloads before the encoded setter erases the old run.
                    const auto current = std::as_const(destination)[index];
                    const auto& variant = static_cast<const value_type::base_type&>(value);
                    std::visit(
                        [&](const auto& current_value)
                        {
                            using scalar_type = std::remove_cvref_t<
                                typename std::decay_t<decltype(current_value)>::value_type>;
                            using element_type = nullable<impl::materialized_t<scalar_type>>;
                            if (std::holds_alternative<element_type>(variant))
                            {
                                destination[index] = value;
                            }
                            else if (std::holds_alternative<nullable<null_type>>(variant))
                            {
                                destination[index] = value_type(element_type{});
                            }
                            else
                            {
                                throw std::invalid_argument("array::operator[]: incompatible run-end value type");
                            }
                        },
                        static_cast<const const_reference::base_type&>(current)
                    );
                }
                else if constexpr (requires { destination.set_value(index, value); })
                {
                    destination.set_value(index, value);
                }
                else if constexpr (requires { destination[index].get() = value; })
                {
                    // References taking the whole variant (dictionary, union) handle nulls themselves,
                    // including dictionary compaction; the nullable wrapper would only flip a flag.
                    destination[index].get() = value;
                }
                else
                {
                    if constexpr (requires { destination[index] = nullval; })
                    {
                        if (has_validity && !value.has_value())
                        {
                            destination[index] = nullval;
                            return;
                        }
                    }
                    if constexpr (requires {
                                      requires std::same_as<
                                          typename array_type::inner_reference,
                                          typename array_type::inner_const_reference>;
                                      requires requires(typename typed_value::value_type inner) {
                                          destination.assign(inner, index);
                                      };
                                  })
                    {
                        // View layouts hand out read-only references, so `destination[index] = value`
                        // would only rebind a temporary: write through assign() and mark the slot valid.
                        using variant_type = value_type::base_type;
                        if (const auto* exact = std::get_if<typed_value>(&static_cast<const variant_type&>(value)))
                        {
                            destination.assign(exact->value(), index);
                        }
                        else
                        {
                            destination.assign(convert_to_typed<typed_value>(value).value(), index);
                        }
                        *sparrow::next(destination.bitmap_begin(), index) = true;
                    }
                    else if constexpr (requires { destination[index] = value; })
                    {
                        destination[index] = value;
                    }
                    else if constexpr (requires { destination[index] = std::declval<const typed_value&>(); })
                    {
                        // Exact alternatives can be assigned without copying their payload.
                        const typed_value* exact = nullptr;
                        using variant_type = value_type::base_type;
                        if constexpr (mpl::contains<mpl::rename<variant_type, mpl::typelist>, typed_value>())
                        {
                            exact = std::get_if<typed_value>(&static_cast<const variant_type&>(value));
                        }
                        if (exact != nullptr)
                        {
                            check_typed_value(destination, *exact);
                            destination[index] = *exact;
                        }
                        else
                        {
                            auto typed = convert_to_typed<typed_value>(value);
                            check_typed_value(destination, typed);
                            destination[index] = std::move(typed);
                        }
                    }
                    else
                    {
                        throw std::runtime_error("array::operator[]: layout does not support element assignment");
                    }
                }
            }
        );
        if (has_validity)
        {
            if (old_null_count < 0)
            {
                proxy.slice_inplace(0, proxy.length());
            }
            else
            {
                const auto null_count = old_null_count + static_cast<std::int64_t>(was_valid)
                                        - static_cast<std::int64_t>(proxy.bitmap()->test(index));
                // Refresh a possibly newly allocated validity buffer without scanning the array.
                proxy.update_buffers();
                proxy.create_bitmap_view(static_cast<std::size_t>(null_count));
                proxy.set_null_count(null_count);
            }
        }
    }

    void array::push_back(const value_type& value)
    {
        visit(
            [this, &value](const auto& array_impl)
            {
                using array_type = std::remove_cvref_t<decltype(array_impl)>;
                auto& wrapped_array = unwrap_array<array_type>(*p_array);
                using typed_value = typename array_type::value_type;

                if constexpr (requires { wrapped_array.push_back(value); })
                {
                    wrapped_array.push_back(value);
                }
                else if constexpr (requires { wrapped_array.push_back(std::declval<const typed_value&>()); })
                {
                    const auto typed = convert_to_typed<typed_value>(value);
                    check_typed_value(wrapped_array, typed);
                    wrapped_array.push_back(typed);
                }
                else if constexpr (std::same_as<array_type, null_array>)
                {
                    check_null_value(value);
                    wrapped_array.resize(wrapped_array.size() + 1);
                }
                else
                {
                    throw std::runtime_error("array::push_back: layout does not support appending");
                }
            }
        );
    }

    void array::pop_back()
    {
        SPARROW_ASSERT_TRUE(!empty());
        erase(std::prev(cend()));
    }

    void array::resize(size_type new_length)
    {
        resize(new_length, value_type{});
    }

    void array::resize(size_type new_length, const value_type& value)
    {
        // The fill value is only used when growing: don't let its type matter otherwise.
        const value_type unused;
        const value_type& fill = new_length > size() ? value : unused;
        visit(
            [this, new_length, &fill](const auto& array_impl)
            {
                using array_type = std::remove_cvref_t<decltype(array_impl)>;
                auto& wrapped_array = unwrap_array<array_type>(*p_array);
                using typed_value = typename array_type::value_type;

                if constexpr (requires { wrapped_array.resize(new_length, fill); })
                {
                    wrapped_array.resize(new_length, fill);
                }
                else if constexpr (requires {
                                       wrapped_array.resize(new_length, std::declval<const typed_value&>());
                                   })
                {
                    const auto typed = convert_to_typed<typed_value>(fill);
                    check_typed_value(wrapped_array, typed);
                    wrapped_array.resize(new_length, typed);
                }
                else if constexpr (std::same_as<array_type, null_array>)
                {
                    check_null_value(fill);
                    wrapped_array.resize(new_length);
                }
                else
                {
                    throw std::runtime_error("array::resize: layout does not support resizing");
                }
            }
        );
    }

    arrow_proxy& array::get_arrow_proxy()
    {
        return p_array->get_arrow_proxy();
    }

    const arrow_proxy& array::get_arrow_proxy() const
    {
        return p_array->get_arrow_proxy();
    }

    array::iterator array::begin() const
    {
        return cbegin();
    }

    array::iterator array::end() const
    {
        return cend();
    }

    array::const_iterator array::cbegin() const
    {
        return {this, 0};
    }

    array::const_iterator array::cend() const
    {
        return {this, size()};
    }

    bool operator==(const array& lhs, const array& rhs)
    {
        return lhs.visit(
            [&rhs](const auto& typed_lhs) -> bool
            {
                return rhs.visit(
                    [&typed_lhs](const auto& typed_rhs) -> bool
                    {
                        if constexpr (!std::same_as<decltype(typed_lhs), decltype(typed_rhs)>)
                        {
                            return false;
                        }
                        else
                        {
                            return typed_lhs == typed_rhs;
                        }
                    }
                );
            }
        );
    }
}
#if defined(__cpp_lib_format)
auto std::formatter<sparrow::array>::format(const sparrow::array& ar, std::format_context& ctx) const -> iterator
{
    return ar.visit(
        [&ctx](const auto& layout)
        {
            return std::format_to(ctx.out(), "{}", layout);
        }
    );
}
#endif
