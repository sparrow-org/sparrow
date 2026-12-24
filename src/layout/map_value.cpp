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

#include "sparrow/layout/map_value.hpp"

#include "sparrow/array_api.hpp"

#include <variant>

#include <stdexcept>

#include "sparrow/layout/array_registry.hpp"
#include "sparrow/layout/nested_value_types.hpp"

namespace sparrow
{
    map_value::map_value(
        const array_wrapper* flat_keys,
        const array_wrapper* flat_items,
        size_type index_begin,
        size_type index_end,
        bool keys_sorted
    )
        : p_flat_keys(flat_keys)
        , p_flat_items(flat_items)
        , m_index_begin(index_begin)
        , m_index_end(index_end)
        , m_keys_sorted(keys_sorted)
    {
    }

    bool map_value::empty() const noexcept
    {
        return m_index_begin == m_index_end;
    }

    auto map_value::size() const noexcept -> size_type
    {
        return m_index_end - m_index_begin;
    }

    auto map_value::at(const key_type& key) const -> const_mapped_reference
    {
        return (*this)[key];
    }

    auto map_value::operator[](const key_type& key) const -> const_mapped_reference
    {
        size_type index = find_index(key);
        if (index == m_index_end)
        {
            throw std::out_of_range("key not found in map");
        }
        return array_element(*p_flat_items, index);
    }

    bool map_value::contains(const key_type& key) const
    {
        return find_index(key) != m_index_end;
    }

    auto map_value::find(const key_type& key) const -> const_iterator
    {
        return cbegin() + find_index(key) - m_index_begin;
    }

    auto map_value::begin() const -> const_iterator
    {
        return cbegin();
    }

    auto map_value::cbegin() const -> const_iterator
    {
        return const_iterator(functor_type(this), 0);
    }

    auto map_value::end() const -> const_iterator
    {
        return cend();
    }

    auto map_value::cend() const -> const_iterator
    {
        return const_iterator(functor_type(this), size());
    }

    auto map_value::rbegin() const -> const_reverser_iterator
    {
        return crbegin();
    }

    auto map_value::crbegin() const -> const_reverser_iterator
    {
        return const_reverser_iterator(cend());
    }

    auto map_value::rend() const -> const_reverser_iterator
    {
        return crend();
    }

    auto map_value::crend() const -> const_reverser_iterator
    {
        return const_reverser_iterator(cbegin());
    }

    auto map_value::value(size_type i) const -> const_reference
    {
        return std::make_pair(
            array_element(*p_flat_keys, i + m_index_begin),
            array_element(*p_flat_items, i + m_index_begin)
        );
    }

    bool operator==(const map_value& lhs, const map_value& rhs)
    {
        return std::ranges::equal(lhs, rhs);
    }

    namespace
    {
        // Returns the index of the first element of ar in [index_begin, index_end) equal to key, or
        // index_end. Keys that cannot be compared with the elements never match, and neither do
        // variant-valued key arrays (rejected by the map_array constructor): no loop is instantiated
        // for them.
        template <class K, class A>
        std::size_t find_index_impl(const K& key, const A& ar, std::size_t index_begin, std::size_t index_end)
        {
            using U = std::decay_t<decltype(ar[index_begin])>;
            if constexpr (
                !mpl::is_type_instance_of_v<typename A::value_type, nullable_variant>
                && mpl::weakly_equality_comparable_with<K, U>
            )
            {
                for (std::size_t i = index_begin; i != index_end; ++i)
                {
                    if (ar[i] == key)
                    {
                        return i;
                    }
                }
            }
            return index_end;
        }
    }

    auto map_value::find_index(const key_type& key) const noexcept -> size_type
    {
        using key_variant_type = key_type::base_type;
        const auto& key_variant = static_cast<const key_variant_type&>(key);
        // One visit of the keys array, then the active key alternative is selected by index: a
        // nested std::visit would instantiate a dispatch for every (key type, array type) pair.
        return visit(
            [&key_variant, this]<class Ar>(const Ar& ar) -> size_type
            {
                return [&]<std::size_t... I>(std::index_sequence<I...>) -> size_type
                {
                    size_type result = m_index_end;
                    static_cast<void>(
                        ((key_variant.index() == I
                          && ((result = find_index_impl(std::get<I>(key_variant), ar, m_index_begin, m_index_end)),
                              true))
                         || ...)
                    );
                    return result;
                }(std::make_index_sequence<std::variant_size_v<key_variant_type>>{});
            },
            *p_flat_keys
        );
    }
}


namespace sparrow
{
    array map_value::keys_to_array() const
    {
        if (p_flat_keys == nullptr)
        {
            throw std::invalid_argument("map_value::keys_to_array: the value refers to no data");
        }
        return array{p_flat_keys->get_arrow_proxy().view()}.slice(m_index_begin, m_index_end);
    }

    array map_value::items_to_array() const
    {
        if (p_flat_items == nullptr)
        {
            throw std::invalid_argument("map_value::items_to_array: the value refers to no data");
        }
        return array{p_flat_items->get_arrow_proxy().view()}.slice(m_index_begin, m_index_end);
    }
}

#if defined(__cpp_lib_format)

auto std::formatter<sparrow::map_value>::format(const sparrow::map_value& map_value, std::format_context& ctx) const
    -> decltype(ctx.out())
{
    std::format_to(ctx.out(), "<");
    if (!map_value.empty())
    {
        for (auto iter = map_value.cbegin(); iter != map_value.cend(); ++iter)
        {
            std::format_to(ctx.out(), "{}: {}, ", iter->first, iter->second);
        }
    }
    return std::format_to(ctx.out(), ">");
}

namespace sparrow
{
    std::ostream& operator<<(std::ostream& os, const map_value& value)
    {
        os << std::format("{}", value);
        return os;
    }
}

#endif
