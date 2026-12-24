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

#include "sparrow/record_batch.hpp"

#include "sparrow/debug/copy_tracker.hpp"
#include "sparrow/utils/contracts.hpp"

namespace sparrow
{
    namespace copy_tracker
    {
        template <>
        SPARROW_API std::string key<record_batch>()
        {
            return "record_batch";
        }
    }

    // Both alternatives convert to a reference to the array.
    array* record_batch::get_array_ptr(array_storage_type& storage)
    {
        return std::visit(
            [](array& column)
            {
                return &column;
            },
            storage
        );
    }

    const array* record_batch::get_array_ptr(const array_storage_type& storage)
    {
        return std::visit(
            [](const array& column)
            {
                return &column;
            },
            storage
        );
    }

    record_batch::record_batch(initializer_type init)
    {
        m_name_list.reserve(init.size());
        m_array_list.reserve(init.size());

        for (auto& [name, array] : init)
        {
            m_name_list.push_back(std::move(name));
            m_array_list.push_back(std::move(array));
        }

        update_array_map_cache();
    }

    template <class MAKE_COLUMN>
    void
    record_batch::import_columns(const ArrowArray& arr, const ArrowSchema& sch, bool owns_columns, MAKE_COLUMN make_column)
    {
        SPARROW_ASSERT_TRUE(arr.n_children == sch.n_children);
        const auto column_count = static_cast<size_type>(sch.n_children);
        const auto start = static_cast<size_type>(arr.offset);
        const auto end = start + static_cast<size_type>(arr.length);
        m_name_list.reserve(column_count);
        m_array_list.reserve(column_count);
        for (size_type i = 0; i < column_count; ++i)
        {
            array column = make_column(i);
            // An unnamed column is rejected by check_consistency, like an empty name.
            m_name_list.emplace_back(column.name().value_or(""));
            if (start != 0 || column.size() != end)
            {
                SPARROW_ASSERT_TRUE(end <= column.size());
                if (owns_columns)
                {
                    column.slice_inplace(start, end);
                }
                else
                {
                    column = column.slice_view(start, end);
                }
            }
            m_array_list.emplace_back(std::move(column));
        }
    }

    template <class AS>
    void record_batch::init(ArrowArray&& arr, AS* sch)
    {
        partial_init_from_schema(*sch);
        import_columns(
            arr,
            *sch,
            true,
            [&](size_type i)
            {
                return array(move_array(*(arr.children[i])), sch->children[i]);
            }
        );
        arr.release(&arr);
        update_array_map_cache();
    }

    template <class AA, class AS>
    void record_batch::init(AA* arr, AS* sch)
    {
        partial_init_from_schema(*sch);
        import_columns(
            *arr,
            *sch,
            false,
            [&](size_type i)
            {
                return array(arr->children[i], sch->children[i]);
            }
        );
        update_array_map_cache();
    }

    record_batch::record_batch(ArrowArray&& arr, ArrowSchema&& sch)
    {
        partial_init_from_schema(sch);
        import_columns(
            arr,
            sch,
            true,
            [&](size_type i)
            {
                return array(move_array(*(arr.children[i])), move_schema(*(sch.children[i])));
            }
        );
        arr.release(&arr);
        sch.release(&sch);
        update_array_map_cache();
    }

    record_batch::record_batch(ArrowArray&& arr, ArrowSchema* sch)
    {
        init(std::move(arr), sch);
    }

    record_batch::record_batch(ArrowArray&& arr, const ArrowSchema* sch)
    {
        init(std::move(arr), sch);
    }

    record_batch::record_batch(ArrowArray* arr, ArrowSchema* sch)
    {
        init(arr, sch);
    }

    record_batch::record_batch(const ArrowArray* arr, const ArrowSchema* sch)
    {
        init(arr, sch);
    }

    record_batch::record_batch(struct_array&& arr)
    {
        SPARROW_ASSERT_TRUE(owns_arrow_array(arr));
        SPARROW_ASSERT_TRUE(owns_arrow_schema(arr));

        auto [struct_arr, struct_sch] = extract_arrow_structures(std::move(arr));
        partial_init_from_schema(struct_sch);
        import_columns(
            struct_arr,
            struct_sch,
            true,
            [&](size_type i)
            {
                return array(move_array(*(struct_arr.children[i])), move_schema(*(struct_sch.children[i])));
            }
        );
        update_array_map_cache();
        struct_arr.release(&struct_arr);
        struct_sch.release(&struct_sch);
    }

    record_batch::record_batch(const record_batch& rhs)
        : m_name(rhs.m_name)
        , m_metadata(rhs.m_metadata)
        , m_name_list(rhs.m_name_list)
        , m_array_list(rhs.m_array_list)
        , m_array_map(rhs.m_array_map)
    {
        copy_tracker::increase(copy_tracker::key<record_batch>());
    }

    record_batch& record_batch::operator=(const record_batch& rhs)
    {
        // Copy then move: the copied members are listed once, in the copy constructor, and a
        // throwing copy leaves *this unchanged.
        *this = record_batch(rhs);
        return *this;
    }

    auto record_batch::nb_columns() const -> size_type
    {
        return m_array_list.size();
    }

    auto record_batch::nb_rows() const -> size_type
    {
        return m_array_list.empty() ? size_type(0) : get_array_ptr(m_array_list.front())->size();
    }

    bool record_batch::contains_column(const name_type& name) const
    {
        return m_array_map.contains(name);
    }

    auto record_batch::get_column_name(size_type index) const -> const name_type&
    {
        SPARROW_ASSERT_TRUE(index < nb_columns());
        return m_name_list[index];
    }

    auto record_batch::column_index(const name_type& name) const -> size_type
    {
        const auto iter = m_array_map.find(name);
        if (iter == m_array_map.end())
        {
            throw std::out_of_range("Column's name not found in record batch");
        }
        return iter->second;
    }

    const array& record_batch::get_column(const name_type& name) const
    {
        return get_column(column_index(name));
    }

    array& record_batch::get_column(const name_type& name)
    {
        return get_column(column_index(name));
    }

    array& record_batch::get_column(size_type index)
    {
        SPARROW_ASSERT_TRUE(index < nb_columns());
        return *get_array_ptr(m_array_list[index]);
    }

    const array& record_batch::get_column(size_type index) const
    {
        SPARROW_ASSERT_TRUE(index < nb_columns());
        return *get_array_ptr(m_array_list[index]);
    }

    auto record_batch::name() const -> const std::optional<name_type>&
    {
        return m_name;
    }

    auto record_batch::names() const -> name_range
    {
        return std::ranges::ref_view(m_name_list);
    }

    struct_array record_batch::extract_struct_array()
    {
        std::vector<array> owned_arrays;
        owned_arrays.reserve(m_array_list.size());

        for (std::size_t i = 0; i < m_name_list.size(); ++i)
        {
            array* arr_ptr = get_array_ptr(m_array_list[i]);

            // Check if this is an owned array or a reference
            if (std::holds_alternative<array>(m_array_list[i]))
            {
                // Move owned array
                owned_arrays.push_back(std::move(std::get<array>(m_array_list[i])));
            }
            else
            {
                // Copy referenced array (cannot move from a reference)
                owned_arrays.push_back(*arr_ptr);
            }
            owned_arrays.back().set_name(m_name_list[i]);
        }

        m_array_map.clear();
        m_array_list.clear();
        m_name_list.clear();

        return struct_array(std::move(owned_arrays), false, m_name, std::move(m_metadata));
    }

    void record_batch::append_column(name_type name, array_storage_type column)
    {
        if (name.empty() || (!m_array_list.empty() && get_array_ptr(column)->size() != nb_rows()))
        {
            throw std::invalid_argument("Invalid column name or length");
        }
        const auto [it, inserted] = m_array_map.try_emplace(name, nb_columns());
        if (!inserted)
        {
            throw std::invalid_argument("Duplicate column name");
        }
        try
        {
            m_name_list.push_back(std::move(name));
            m_array_list.push_back(std::move(column));
        }
        catch (...)
        {
            if (m_name_list.size() > m_array_list.size())
            {
                m_name_list.pop_back();
            }
            m_array_map.erase(it);
            throw;
        }
    }

    void record_batch::add_column(name_type name, array column)
    {
        append_column(std::move(name), std::move(column));
    }

    void record_batch::add_column(array column)
    {
        auto opt_col_name = column.name();
        SPARROW_ASSERT_TRUE(opt_col_name.has_value());
        std::string name(opt_col_name.value());
        add_column(std::move(name), std::move(column));
    }

    void record_batch::add_column_reference(name_type name, array& column)
    {
        append_column(std::move(name), std::ref(column));
    }

    void record_batch::add_column_reference(array& column)
    {
        auto opt_col_name = column.name();
        SPARROW_ASSERT_TRUE(opt_col_name.has_value());
        std::string name(opt_col_name.value());
        add_column_reference(std::move(name), column);
    }

    void record_batch::partial_init_from_schema(const ArrowSchema& sch)
    {
        if (sch.name)
        {
            m_name = std::string(sch.name);
        }

        if (sch.metadata)
        {
            auto rg = key_value_view(sch.metadata);
            m_metadata = metadata_type(rg.begin(), rg.end());
        }
    }

    void record_batch::update_array_map_cache()
    {
        check_consistency();
        m_array_map.reserve(m_name_list.size());
        for (size_type i = 0; i < m_name_list.size(); ++i)
        {
            // Imported batches may repeat a name: the last column wins, as before.
            m_array_map.insert_or_assign(m_name_list[i], i);
        }
    }

    void record_batch::check_consistency() const
    {
        SPARROW_ASSERT(
            m_name_list.size() == m_array_list.size(),
            "The size of the names and of the array list must be the same"
        );

        auto iter = std::find(m_name_list.begin(), m_name_list.end(), "");
        SPARROW_ASSERT(iter == m_name_list.end(), "A column can not have an empty name");

        if (!m_array_list.empty())
        {
            const size_type size = get_array_ptr(m_array_list[0])->size();
            for (size_type i = 1u; i < m_array_list.size(); ++i)
            {
                const size_type current_size = get_array_ptr(m_array_list[i])->size();
                const bool same_size = current_size == size;

                if (!same_size)
                {
                    const std::string error = "The size of the array at index " + std::to_string(i) + " is "
                                              + std::to_string(current_size)
                                              + ", but the size of the first array is " + std::to_string(size);
                    SPARROW_ASSERT(same_size, error.c_str());
                }
            }
        }
    }

    bool operator==(const record_batch& lhs, const record_batch& rhs)
    {
        return std::ranges::equal(lhs.names(), rhs.names()) && std::ranges::equal(lhs.columns(), rhs.columns());
    }

    std::pair<ArrowArray, ArrowSchema> extract_arrow_structures(sparrow::record_batch&& rb)
    {
        struct_array sa = rb.extract_struct_array();
        arrow_proxy& proxy = detail::array_access::get_arrow_proxy(sa);
        return std::make_pair(proxy.extract_array(), proxy.extract_schema());
    }
}
