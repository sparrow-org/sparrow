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

#pragma once

#include <cstddef>
#include <version>

#include "sparrow/layout/nested_value_types.hpp"
#include "sparrow/types/data_traits.hpp"

namespace sparrow
{
    template <class DERIVED>
    class union_array_crtp_base;

    /**
     * @brief Mutable reference to one element of a union array.
     *
     * Reads expose the value stored in the child array selected by the element's type ID; assigning
     * replaces the element, creating a child array when the value's type is new.
     *
     * The proxy tracks an array position; borrowed child values and iterators are invalidated
     * by rebuilds. Reads through the proxy resolve the current child and type ID.
     *
     * @tparam DERIVED The concrete union array type.
     */
    template <class DERIVED>
    class union_reference
    {
    public:

        using array_type = union_array_crtp_base<DERIVED>;
        using self_type = union_reference;
        using value_type = array_traits::value_type;
        using const_reference = array_traits::const_reference;

        /// Constructs a reference to the element at the given index.
        union_reference(array_type* array, std::size_t index)
            : p_array(array)
            , m_index(index)
        {
        }

        union_reference(const union_reference&) = default;
        union_reference(union_reference&&) noexcept = default;

        /**
         * @brief Replaces the referenced element with \p value.
         *
         * @throws std::logic_error if the array has a non-zero Arrow offset.
         */
        self_type& operator=(const const_reference& value)
        {
            p_array->set_value(m_index, value_type(value));
            return *this;
        }

        /// Replaces the referenced element with \p value.
        self_type& operator=(const value_type& value)
        {
            p_array->set_value(m_index, value);
            return *this;
        }

        /// Replaces the referenced element with \p value.
        template <class T, mpl::boolean_like B>
            requires std::constructible_from<value_type, nullable<T, B>>
        self_type& operator=(const nullable<T, B>& value)
        {
            return operator=(value_type(value));
        }

        /// Replaces the referenced element with the element referenced by \p rhs.
        self_type& operator=(const self_type& rhs)
        {
            if (p_array != rhs.p_array || m_index != rhs.m_index)
            {
                operator=(rhs.materialize());
            }
            return *this;
        }

        /// Replaces the referenced element with the element referenced by \p rhs.
        self_type& operator=(self_type&& rhs)
        {
            return operator=(static_cast<const self_type&>(rhs));
        }

        /// Returns a borrowed reference to the current child value, not an owning copy.
        operator const_reference() const
        {
            return materialize();
        }

        [[nodiscard]] bool has_value() const
        {
            return materialize().has_value();
        }

        explicit operator bool() const
        {
            return has_value();
        }

        [[nodiscard]] bool operator==(const self_type& rhs) const
        {
            return materialize() == rhs.materialize();
        }

    private:

        [[nodiscard]] const_reference materialize() const
        {
            return static_cast<const array_type&>(*p_array)[m_index];
        }

        array_type* p_array = nullptr;
        std::size_t m_index = 0;
    };
}

#if defined(__cpp_lib_format)

template <class DERIVED>
struct std::formatter<sparrow::union_reference<DERIVED>>
    : std::formatter<sparrow::array_traits::const_reference>
{
    auto format(const sparrow::union_reference<DERIVED>& reference, std::format_context& ctx) const
        -> decltype(ctx.out())
    {
        return std::formatter<sparrow::array_traits::const_reference>::format(
            static_cast<sparrow::array_traits::const_reference>(reference),
            ctx
        );
    }
};

#endif
