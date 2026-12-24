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

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <iterator>
#include <limits>
#include <ranges>
#include <stdexcept>
#include <unordered_map>

#include "sparrow/arrow_interface/arrow_array.hpp"
#include "sparrow/arrow_interface/arrow_array_schema_proxy.hpp"
#include "sparrow/arrow_interface/arrow_schema.hpp"
#include "sparrow/buffer/dynamic_bitset.hpp"
#include "sparrow/debug/copy_tracker.hpp"
#include "sparrow/layout/array_access.hpp"
#include "sparrow/layout/array_bitmap_base.hpp"
#include "sparrow/layout/layout_utils.hpp"
#include "sparrow/types/data_traits.hpp"
#include "sparrow/u8_buffer.hpp"
#include "sparrow/utils/extension.hpp"
#include "sparrow/utils/functor_index_iterator.hpp"
#include "sparrow/utils/iterator.hpp"
#include "sparrow/utils/mp_utils.hpp"
#include "sparrow/utils/nullable.hpp"
#include "sparrow/utils/ranges.hpp"
#include "sparrow/utils/repeat_container.hpp"
#include "sparrow/utils/sequence_view.hpp"

namespace sparrow
{
    template <std::ranges::sized_range T, class CR, typename Ext = empty_extension>
    class variable_size_binary_view_array_impl;

    namespace copy_tracker
    {
        template <typename T>
            requires mpl::is_type_instance_of_v<T, variable_size_binary_view_array_impl>
        std::string key()
        {
            return "variable_size_binary_view_array";
        }
    }

    /**
     * A variable-size string view layout implementation.
     * Related Apache Arrow specification:
     * https://arrow.apache.org/docs/dev/format/Columnar.html#variable-size-binary-view-layout
     * @see binary_view_array
     * @see variable_size_binary_view_array_impl
     */
    using string_view_array = variable_size_binary_view_array_impl<
        arrow_traits<std::string>::value_type,
        arrow_traits<std::string>::const_reference>;

    /**
     * A variable-size binary view layout implementation.
     * Related Apache Arrow specification:
     * https://arrow.apache.org/docs/dev/format/Columnar.html#variable-size-binary-view-layout
     * @see string_view_array
     * @see variable_size_binary_view_array_impl
     */
    using binary_view_array = variable_size_binary_view_array_impl<
        arrow_traits<std::vector<byte_t>>::value_type,
        arrow_traits<std::vector<byte_t>>::const_reference>;

    namespace detail
    {
        template <>
        struct get_data_type_from_array<sparrow::string_view_array>
        {
            [[nodiscard]] static constexpr sparrow::data_type get()
            {
                return sparrow::data_type::STRING_VIEW;
            }
        };

        template <>
        struct get_data_type_from_array<sparrow::binary_view_array>
        {
            [[nodiscard]] static constexpr sparrow::data_type get()
            {
                return sparrow::data_type::BINARY_VIEW;
            }
        };
    }

    template <std::ranges::sized_range T, class CR, typename Ext>
    struct array_inner_types<variable_size_binary_view_array_impl<T, CR, Ext>> : array_inner_types_base
    {
        using array_type = variable_size_binary_view_array_impl<T, CR, Ext>;
        using inner_value_type = T;
        using inner_reference = CR;
        using inner_const_reference = inner_reference;

        using value_iterator = functor_index_iterator<detail::layout_value_functor<array_type, inner_reference>>;
        using const_value_iterator = functor_index_iterator<
            detail::layout_value_functor<const array_type, inner_const_reference>>;
        using iterator_tag = std::random_access_iterator_tag;
    };

    template <class T>
    struct is_variable_size_binary_view_array_impl : std::false_type
    {
    };

    template <std::ranges::sized_range T, class CR, typename Ext>
    struct is_variable_size_binary_view_array_impl<variable_size_binary_view_array_impl<T, CR, Ext>>
        : std::true_type
    {
    };

    /**
     * Checks whether T is a variable_size_binary_view_array_impl type.
     */
    template <class T>
    constexpr bool is_variable_size_binary_view_array = is_variable_size_binary_view_array_impl<T>::value;

    /**
     * @brief Variable-size binary view array implementation for efficient string/binary data storage.
     *
     * This class implements an Arrow-compatible array for storing variable-length binary data
     * (strings or byte sequences) using the Binary View layout. This layout is optimized for
     * performance by storing short values inline and using references to external buffers for
     * longer values, reducing memory fragmentation and improving cache locality.
     *
     * The Binary View layout stores a 16-byte view structure for each element:
     * - Length (4 bytes): Size of the data in bytes
     * - Prefix (4 bytes): First 4 bytes of the data (for comparison)
     * - Buffer Index (4 bytes): Index of buffer containing full data (for long strings)
     * - Offset (4 bytes): Offset within the buffer (for long strings)
     *
     * For strings ≤ 12 bytes, the data is stored inline in the view structure.
     * For strings > 12 bytes, the data is stored in separate variadic buffers.
     *
     * Related Apache Arrow specification:
     * https://arrow.apache.org/docs/dev/format/Columnar.html#variable-size-binary-view-layout
     *
     * @tparam T The value type
     * @tparam CR const reference type
     *
     * @pre T must be a sized range
     * @post Maintains Arrow Binary View or String View format compatibility
     * @post Supports efficient random access with O(1) element retrieval
     * @post Optimizes memory usage for mixed short/long string workloads
     *
     * @example
     * ```cpp
     * // String view array
     * std::vector<std::string> data = {"short", "a very long string that exceeds 12 bytes"};
     * string_view_array arr(data);
     *
     * // Binary view array
     * std::vector<std::vector<std::byte>> binary_data = {...};
     * binary_view_array bin_arr(binary_data);
     * ```
     */
    template <std::ranges::sized_range T, class CR, typename Ext>
    class variable_size_binary_view_array_impl final
        : public mutable_array_bitmap_base<variable_size_binary_view_array_impl<T, CR, Ext>>,
          public Ext
    {
    public:

        using self_type = variable_size_binary_view_array_impl<T, CR, Ext>;
        using base_type = mutable_array_bitmap_base<self_type>;

        using inner_types = array_inner_types<self_type>;
        using inner_value_type = typename inner_types::inner_value_type;
        using inner_reference = typename inner_types::inner_reference;
        using inner_const_reference = typename inner_types::inner_const_reference;

        using bitmap_type = typename base_type::bitmap_type;
        using bitmap_reference = typename base_type::bitmap_reference;
        using bitmap_const_reference = typename base_type::bitmap_const_reference;
        using bitmap_iterator = typename base_type::bitmap_iterator;
        using const_bitmap_iterator = typename base_type::const_bitmap_iterator;
        using bitmap_range = typename base_type::bitmap_range;
        using const_bitmap_range = typename base_type::const_bitmap_range;

        using value_type = nullable<inner_value_type>;
        using reference = nullable<inner_reference, bitmap_reference>;
        using const_reference = nullable<inner_const_reference, bitmap_const_reference>;

        using size_type = typename base_type::size_type;
        using difference_type = typename base_type::difference_type;
        using iterator_tag = typename base_type::iterator_tag;

        using value_iterator = typename base_type::value_iterator;
        using const_value_iterator = typename base_type::const_value_iterator;

        using iterator = typename base_type::iterator;
        using const_iterator = typename base_type::const_iterator;

        /**
         * @brief Constructs variable-size binary view array from Arrow proxy.
         *
         * @param proxy Arrow proxy containing binary/string view array data and schema
         *
         * @pre proxy must contain valid Arrow Binary View or String View array and schema
         * @pre proxy format must be "vu" (string view) or "vz" (binary view)
         * @pre proxy must have the required buffer layout for view arrays
         * @post Array is initialized with data from proxy
         * @post View structures are accessible for efficient element retrieval
         */
        explicit variable_size_binary_view_array_impl(arrow_proxy);

        variable_size_binary_view_array_impl(const self_type&);
        self_type& operator=(const self_type&) = default;

        /**
         * @brief Generic constructor for creating variable-size binary view array.
         *
         * Creates a variable-size binary view array from various input types.
         * Arguments are forwarded to compatible create_proxy() functions.
         *
         * @tparam Args Parameter pack for constructor arguments
         * @param args Constructor arguments (data ranges, validity, metadata, etc.)
         *
         * @pre Arguments must match one of the create_proxy() overload signatures
         * @pre Input data must be convertible to T (string_view or span<const byte>)
         * @post Array is created with optimized Binary View layout
         * @post Short strings (≤12 bytes) are stored inline, long strings in buffers
         */
        template <class... Args>
            requires(mpl::excludes_copy_and_move_ctor_v<variable_size_binary_view_array_impl<T, CR>, Args...>)
        explicit variable_size_binary_view_array_impl(Args&&... args)
            : variable_size_binary_view_array_impl(create_proxy(std::forward<Args>(args)...))
        {
        }

    private:

        /**
         * @brief Buffer collection for Binary View layout.
         *
         * Encapsulates the three main buffers used in the Binary View format:
         * - length_buffer: 16-byte view structures for each element
         * - long_string_storage: Concatenated storage for strings > 12 bytes
         * - buffer_sizes: Size information for variadic buffers
         */
        struct buffers_collection
        {
            buffer<uint8_t> length_buffer;        ///< View structures (16 bytes per element)
            buffer<uint8_t> long_string_storage;  ///< Storage for long strings/binary data
            u8_buffer<int64_t> buffer_sizes;      ///< Buffer size metadata
        };

        /**
         * @brief Returns the Arrow format string for this array type.
         *
         * @return "vu" for string_view_array, "vz" for binary_view_array
         */
        [[nodiscard]] static constexpr std::string_view get_arrow_format()
        {
            return std::is_same_v<T, arrow_traits<std::string>::value_type> ? std::string_view("vu")
                                                                            : std::string_view("vz");
        }

        /**
         * @brief Helper function to create ArrowSchema with common parameters.
         *
         * @tparam METADATA_RANGE Type of metadata container
         * @param name Optional name for the array
         * @param metadata Optional metadata for the array
         * @param flags Optional Arrow flags
         * @return ArrowSchema configured for binary/string view array
         */
        template <input_metadata_container METADATA_RANGE>
        [[nodiscard]] static ArrowSchema create_arrow_schema(
            std::optional<std::string_view> name,
            std::optional<METADATA_RANGE> metadata,
            std::optional<std::unordered_set<sparrow::ArrowFlag>> flags
        )
        {
            constexpr repeat_view<bool> children_ownership(true, 0);
            return make_arrow_schema(
                get_arrow_format(),
                std::move(name),
                std::move(metadata),
                flags,
                nullptr,  // children
                children_ownership,
                nullptr,  // dictionary
                true
            );
        }

        /**
         * @brief Creates optimized buffer layout from input range.
         *
         * Analyzes the input data and creates the appropriate buffer structure for
         * the Binary View layout. Short strings (≤12 bytes) are stored inline in
         * the view buffer, while longer strings are stored in separate buffers.
         *
         * @tparam R Type of input range
         * @param range Range of string/binary values to process
         * @return Optimized buffer structure for Binary View layout
         *
         * @pre R must be an input range with values convertible to T
         * @pre All values in range must be valid and accessible
         * @post Returns buffers with optimized layout for the given data
         * @post Short values (≤12 bytes) are inlined in length_buffer
         * @post Long values (>12 bytes) are stored in long_string_storage
         * @post buffer_sizes contains metadata for variadic buffer management
         */
        template <std::ranges::input_range R>
            requires std::convertible_to<std::ranges::range_value_t<R>, T>
        static buffers_collection create_buffers(R&& range);

        /**
         * @brief Creates Arrow proxy from range with validity bitmap.
         *
         * @tparam R Type of input range containing values
         * @tparam VB Type of validity bitmap input
         * @tparam METADATA_RANGE Type of metadata container
         * @param range Range of values convertible to T
         * @param bitmap_input Validity bitmap specification
         * @param name Optional name for the array
         * @param metadata Optional metadata for the array
         * @return Arrow proxy containing the binary view array data and schema
         *
         * @pre R must be input range with values convertible to T
         * @pre bitmap_input size must match range.size()
         * @post Returns valid Arrow proxy with Binary View or String View format
         * @post Format is "vu" for string_view, "vz" for span<const byte>
         * @post Array supports null values with NULLABLE flag
         * @post Optimized buffer layout is created based on string lengths
         */
        template <
            std::ranges::input_range R,
            validity_bitmap_input VB = validity_bitmap,
            input_metadata_container METADATA_RANGE = std::vector<metadata_pair>>
            requires std::convertible_to<std::ranges::range_value_t<R>, T>
        [[nodiscard]] static arrow_proxy create_proxy(
            R&& range,
            VB&& bitmap_input = validity_bitmap{validity_bitmap::default_allocator()},
            std::optional<std::string_view> name = std::nullopt,
            std::optional<METADATA_RANGE> metadata = std::nullopt
        );

        /**
         * @brief Creates Arrow proxy from range of nullable values.
         *
         * @tparam NULLABLE_RANGE Type of input range containing nullable values
         * @tparam METADATA_RANGE Type of metadata container
         * @param nullable_range Range of nullable<T> values
         * @param name Optional name for the array
         * @param metadata Optional metadata for the array
         * @return Arrow proxy containing the binary view array data and schema
         *
         * @pre NULLABLE_RANGE must be input range of nullable<T> values
         * @pre All non-null values must be valid and accessible
         * @post Returns valid Arrow proxy with Binary View or String View format
         * @post Validity bitmap reflects has_value() status of nullable elements
         * @post Array supports null values (nullable = true)
         * @post Optimized buffer layout based on actual (non-null) string lengths
         */
        template <std::ranges::input_range NULLABLE_RANGE, input_metadata_container METADATA_RANGE = std::vector<metadata_pair>>
            requires std::convertible_to<std::ranges::range_value_t<NULLABLE_RANGE>, nullable<T>>
        [[nodiscard]] static arrow_proxy create_proxy(
            NULLABLE_RANGE&& nullable_range,
            std::optional<std::string_view> name = std::nullopt,
            std::optional<METADATA_RANGE> metadata = std::nullopt
        );

        /**
         * @brief Creates Arrow proxy from range with nullable flag.
         *
         * @tparam R Type of input range containing values
         * @tparam METADATA_RANGE Type of metadata container
         * @param range Range of values convertible to T
         * @param nullable Whether the array should support null values
         * @param name Optional name for the array
         * @param metadata Optional metadata for the array
         * @return Arrow proxy containing the binary view array data and schema
         *
         * @pre R must be input range with values convertible to T
         * @pre All values in range must be valid and accessible
         * @post If nullable is true, array supports null values (though none initially set)
         * @post If nullable is false, array does not support null values
         */
        template <std::ranges::input_range R, input_metadata_container METADATA_RANGE = std::vector<metadata_pair>>
            requires std::convertible_to<std::ranges::range_value_t<R>, T>
        [[nodiscard]] static arrow_proxy create_proxy(
            R&& range,
            bool = true,
            std::optional<std::string_view> name = std::nullopt,
            std::optional<METADATA_RANGE> metadata = std::nullopt
        );

        /**
         * @brief Creates Arrow proxy from pre-existing buffer view and value buffers.
         *
         * @tparam VALUE_BUFFERS_RANGE Type of range containing value buffers
         * @tparam METADATA_RANGE Type of metadata container
         * @param element_count Number of elements in the array
         * @param buffer_view Buffer view containing the view structures
         * @param value_buffers Range of u8_buffer containing the value data
         * @param name Optional name for the array
         * @param metadata Optional metadata for the array
         * @return Arrow proxy containing the binary view array data and schema
         *
         * @pre element_count must match the number of view structures in buffer_view
         * @pre buffer_view must contain valid 16-byte view structures
         * @pre value_buffers must contain the data referenced by the view structures
         * @pre Buffer indices in view structures must be valid for the provided buffers
         * @post Returns valid Arrow proxy with Binary View or String View format
         * @post Array uses the provided buffers directly without copying
         */
        template <
            std::ranges::input_range VALUE_BUFFERS_RANGE,
            validity_bitmap_input VB,
            input_metadata_container METADATA_RANGE = std::vector<metadata_pair>>
            requires std::convertible_to<std::ranges::range_value_t<VALUE_BUFFERS_RANGE>, u8_buffer<uint8_t>>
        [[nodiscard]] static arrow_proxy create_proxy(
            size_t element_count,
            u8_buffer<uint8_t>&& buffer_view,
            VALUE_BUFFERS_RANGE&& value_buffers,
            VB&& validity_input,
            std::optional<std::string_view> name = std::nullopt,
            std::optional<METADATA_RANGE> metadata = std::nullopt
        );

        /**
         * @brief Gets mutable reference to element at specified index.
         *
         * @param i Index of the element to access
         * @return Mutable reference to the string/binary view
         *
         * @pre i must be < size()
         * @post Returns valid view referencing the element data
         * @post For short strings, view points to inline data
         * @post For long strings, view points to data in variadic buffer
         */
        [[nodiscard]] constexpr inner_reference value_ref(size_type i);

        /**
         * @brief Gets const reference to element at specified index.
         *
         * @param i Index of the element to access
         * @return Const reference to the string/binary view
         *
         * @pre i must be < size()
         * @post Returns valid const view referencing the element data
         * @post For strings ≤12 bytes, view points to inline data in view buffer
         * @post For strings >12 bytes, view points to data in variadic buffer
         * @post Returned view is valid for the lifetime of the array
         *
         * @note Internal assertion: SPARROW_ASSERT_TRUE(i < this->size())
         */
        [[nodiscard]] constexpr inner_const_reference value(size_type i) const;

        /**
         * @brief Assigns new value to element at specified index.
         *
         * @tparam U Type of value to assign (must be convertible to T)
         * @param rhs Value to assign
         * @param index Index of element to modify
         *
         * @pre U must be convertible to T
         * @pre index must be < size()
         * @post Element at index contains data from rhs
         * @post For view arrays, assignment may require buffer reorganization
         * @post String/binary data may be moved between inline and external storage
         *
         * @warning This operation can be expensive for binary view arrays due to
         *          potential reorganization of storage layout when switching between
         *          inline (≤12 bytes) and external (>12 bytes) storage.
         *
         * @note Internal assertion: SPARROW_ASSERT_TRUE(index < size())
         */
        template <std::ranges::sized_range U>
            requires mpl::convertible_ranges<U, T>
        constexpr void assign(U&& rhs, size_type index);

        /**
         * Joins the variadic data buffers into a single one, the only layout the mutation methods
         * handle. Bytes shared by several views stay shared. Views pointing outside their buffer,
         * as null slots may, are cleared.
         *
         * @return The replaced buffers, to be kept alive while the values to write are still read.
         */
        [[nodiscard]] std::vector<buffer<std::uint8_t>> consolidate_data_buffers();

        /// Whether a value lies inside a data buffer. Negative view fields wrap to huge values.
        [[nodiscard]] static constexpr bool
        is_in_buffer(std::size_t offset, std::size_t length, std::size_t buffer_size)
        {
            return length <= buffer_size && offset <= buffer_size - length;
        }

        /// Data offset of a long value and the view holding it.
        using long_view = std::pair<std::size_t, std::uint8_t*>;

        /**
         * Lists the long views outside [skip_first, skip_last) by increasing data offset.
         * Views pointing outside the data buffer, as null slots may, are cleared.
         *
         * @pre There is a single variadic data buffer.
         */
        [[nodiscard]] static std::vector<long_view>
        sorted_long_views(std::vector<buffer<std::uint8_t>>& buffers, size_type skip_first, size_type skip_last);

        /**
         * Packs the bytes of \p views at \p destination, once per byte even when views share them,
         * and updates the view offsets. \p destination may be \p source.
         *
         * @return The number of bytes written.
         */
        static std::size_t
        pack_long_values(const std::vector<long_view>& views, const std::uint8_t* source, std::uint8_t* destination);

        // Modifiers

        /**
         * @brief Resizes the array to specified length, filling with given value.
         *
         * @tparam U Type of value to fill with (must be convertible to T)
         * @param new_length New size for the array
         * @param value Value to use for new elements (if growing)
         *
         * @pre U must be convertible to T
         * @post Array size equals new_length
         * @post If shrinking, trailing elements are removed and buffers compacted
         * @post If growing, new elements are set to value
         * @post View structures and variadic buffers are reorganized as needed
         *
         * @warning This operation is expensive for binary view arrays due to
         *          potential complete reorganization of the storage layout.
         */
        template <std::ranges::sized_range U>
            requires mpl::convertible_ranges<U, T>
        void resize_values(size_type new_length, U value);

        /**
         * @brief Inserts copies of a value at specified position.
         *
         * @tparam U Type of value to insert (must be convertible to T)
         * @param pos Iterator position where to insert
         * @param value Value to insert
         * @param count Number of copies to insert
         * @return Iterator pointing to first inserted element
         *
         * @pre pos must be valid iterator within [value_cbegin(), value_cend()]
         * @pre U must be convertible to T
         * @post count copies of value are inserted at pos
         * @post Array size increases by count
         * @post View structures and variadic buffers are reorganized as needed
         *
         * @warning This operation is expensive for binary view arrays due to
         *          potential reorganization of the entire storage layout.
         */
        template <std::ranges::sized_range U>
            requires mpl::convertible_ranges<U, T>
        value_iterator insert_value(const_value_iterator pos, U value, size_type count);

        /**
         * @brief Inserts range of values at specified position.
         *
         * @tparam InputIt Iterator type for values (must yield T elements)
         * @param pos Position where to insert
         * @param first Beginning of range to insert
         * @param last End of range to insert
         * @return Iterator pointing to first inserted element
         *
         * @pre InputIt must yield elements of type T
         * @pre pos must be valid value iterator
         * @pre [first, last) must be valid range
         * @post Elements from [first, last) are inserted at pos
         * @post Array size increases by distance(first, last)
         * @post View structures and variadic buffers are reorganized as needed
         *
         * @warning This operation is expensive for binary view arrays due to
         *          potential reorganization of the entire storage layout.
         */
        template <mpl::iterator_of_type<T> InputIt>
        value_iterator insert_values(const_value_iterator pos, InputIt first, InputIt last);

        /**
         * @brief Erases specified number of values starting at position.
         *
         * @param pos Position where to start erasing
         * @param count Number of values to erase
         * @return Iterator pointing to element after last erased
         *
         * @pre pos must be valid value iterator
         * @pre pos + count must not exceed value_cend()
         * @post count values are removed starting at pos
         * @post Array size decreases by count
         * @post View structures and variadic buffers are compacted as needed
         *
         * @warning This operation is expensive for binary view arrays due to
         *          potential reorganization of the entire storage layout.
         */
        value_iterator erase_values(const_value_iterator pos, size_type count);

        /**
         * @brief Gets iterator to beginning of value range.
         *
         * @return Iterator pointing to the first element
         *
         * @post Returns valid iterator to array beginning
         */
        [[nodiscard]] constexpr value_iterator value_begin();

        /**
         * @brief Gets iterator to end of value range.
         *
         * @return Iterator pointing past the last element
         *
         * @post Returns valid iterator to array end
         */
        [[nodiscard]] constexpr value_iterator value_end();

        /**
         * @brief Gets const iterator to beginning of value range.
         *
         * @return Const iterator pointing to the first element
         *
         * @post Returns valid const iterator to array beginning
         */
        [[nodiscard]] constexpr const_value_iterator value_cbegin() const;

        /**
         * @brief Gets const iterator to end of value range.
         *
         * @return Const iterator pointing past the last element
         *
         * @post Returns valid const iterator to array end
         */
        [[nodiscard]] constexpr const_value_iterator value_cend() const;

        static constexpr size_type LENGTH_BUFFER_INDEX = 1;            ///< Index of length/view buffer
        static constexpr std::size_t DATA_BUFFER_SIZE = 16;            ///< Size of each view structure
        static constexpr std::size_t SHORT_STRING_SIZE = 12;           ///< Threshold for inline storage
        static constexpr std::size_t PREFIX_SIZE = 4;                  ///< Size of prefix for long strings
        static constexpr std::ptrdiff_t PREFIX_OFFSET = 4;             ///< Offset to prefix in view structure
        static constexpr std::ptrdiff_t SHORT_STRING_OFFSET = 4;       ///< Offset to inline data
        static constexpr std::ptrdiff_t BUFFER_INDEX_OFFSET = 8;       ///< Offset to buffer index
        static constexpr std::ptrdiff_t BUFFER_OFFSET_OFFSET = 12;     ///< Offset to buffer offset
        static constexpr std::size_t FIRST_VAR_DATA_BUFFER_INDEX = 2;  ///< Index of first variadic buffer

        friend base_type;
        friend base_type::base_type;
        friend base_type::base_type::base_type;
        friend class detail::layout_value_functor<self_type, inner_reference>;
        friend class detail::layout_value_functor<const self_type, inner_const_reference>;
        // array::operator[] writes elements through the private assign().
        friend class array;
    };

    template <std::ranges::sized_range T, class CR, typename Ext>
    variable_size_binary_view_array_impl<T, CR, Ext>::variable_size_binary_view_array_impl(arrow_proxy proxy)
        : base_type(std::move(proxy))
    {
    }

    template <std::ranges::sized_range T, class CR, typename Ext>
    variable_size_binary_view_array_impl<T, CR, Ext>::variable_size_binary_view_array_impl(const self_type& rhs)
        : base_type(rhs)
    {
        copy_tracker::increase(copy_tracker::key<self_type>());
    }

    namespace
    {
        // Utility functions for safe unaligned access to int32 values
        inline std::int32_t read_int32_unaligned(const std::uint8_t* ptr)
        {
            std::int32_t value;
            std::memcpy(&value, ptr, sizeof(std::int32_t));
            return value;
        }

        inline void write_int32_unaligned(std::uint8_t* ptr, std::int32_t value)
        {
            std::memcpy(ptr, &value, sizeof(std::int32_t));
        }

        // Generic transformation function for type conversions
        template <typename To, typename From>
        inline constexpr To transform_to(const From& v)
        {
            return static_cast<To>(v);
        }

        // Helper function to update buffer offsets for long strings after a specific offset
        template <typename SizeType>
        inline void update_buffer_offsets_after(
            std::uint8_t* view_data,
            SizeType array_size,
            std::size_t data_buffer_size,
            std::size_t short_string_size,
            std::ptrdiff_t buffer_offset_offset,
            std::size_t threshold_offset,
            std::ptrdiff_t offset_adjustment,
            SizeType skip_index = static_cast<SizeType>(-1)
        )
        {
            for (SizeType i = 0; i < array_size; ++i)
            {
                if (i == skip_index)
                {
                    continue;
                }

                auto* view_ptr = view_data + (i * data_buffer_size);
                std::int32_t length;
                std::memcpy(&length, view_ptr, sizeof(std::int32_t));

                if (static_cast<std::size_t>(length) > short_string_size)
                {
                    std::int32_t current_offset;
                    std::memcpy(&current_offset, view_ptr + buffer_offset_offset, sizeof(std::int32_t));

                    if (static_cast<std::size_t>(current_offset) > threshold_offset)
                    {
                        current_offset += static_cast<std::int32_t>(offset_adjustment);
                        std::memcpy(view_ptr + buffer_offset_offset, &current_offset, sizeof(std::int32_t));
                    }
                }
            }
        }

        // Helper function to update buffer sizes metadata
        template <typename Buffer>
        inline void update_buffer_sizes_metadata(Buffer& buffer_sizes_buffer, std::int64_t new_size)
        {
            auto buffer_sizes_ptr = buffer_sizes_buffer.template data<std::int64_t>();
            *buffer_sizes_ptr = new_size;
        }
    }

    template <std::ranges::sized_range T, class CR, typename Ext>
    template <std::ranges::input_range R>
        requires std::convertible_to<std::ranges::range_value_t<R>, T>
    auto variable_size_binary_view_array_impl<T, CR, Ext>::create_buffers(R&& range) -> buffers_collection
    {
#ifdef __GNUC__
#    pragma GCC diagnostic push
#    pragma GCC diagnostic ignored "-Wcast-align"
#endif

        const auto size = range_size(range);
        buffer<uint8_t> length_buffer(size * DATA_BUFFER_SIZE, typename buffer<uint8_t>::default_allocator());

        std::size_t long_string_storage_size = 0;
        std::size_t i = 0;
        for (auto&& val : range)
        {
            auto val_casted = val
                              | std::ranges::views::transform(transform_to<std::uint8_t, typename T::value_type>);

            const auto length = val.size();
            auto length_ptr = length_buffer.data() + (i * DATA_BUFFER_SIZE);

            // write length
            write_int32_unaligned(length_ptr, static_cast<std::int32_t>(length));

            if (length <= SHORT_STRING_SIZE)
            {
                // write data itself
                sparrow::ranges::copy(val_casted, length_ptr + SHORT_STRING_OFFSET);
                std::fill(
                    length_ptr + SHORT_STRING_OFFSET + length,
                    length_ptr + DATA_BUFFER_SIZE,
                    std::uint8_t(0)
                );
            }
            else
            {
                // write the prefix of the data
                auto prefix_sub_range = val_casted | std::ranges::views::take(PREFIX_SIZE);
                sparrow::ranges::copy(prefix_sub_range, length_ptr + PREFIX_OFFSET);

                // write the buffer index
                write_int32_unaligned(length_ptr + BUFFER_INDEX_OFFSET, 0);

                // write the buffer offset
                write_int32_unaligned(
                    length_ptr + BUFFER_OFFSET_OFFSET,
                    static_cast<std::int32_t>(long_string_storage_size)
                );

                // count the size of the long string storage
                long_string_storage_size += length;
            }
            ++i;
        }

        // write the long string storage
        buffer<uint8_t> long_string_storage(long_string_storage_size, buffer<uint8_t>::default_allocator());
        std::size_t long_string_storage_offset = 0;
        for (auto&& val : range)
        {
            const auto length = val.size();
            if (length > SHORT_STRING_SIZE)
            {
                auto val_casted = val
                                  | std::ranges::views::transform(
                                      transform_to<std::uint8_t, typename T::value_type>
                                  );
                sparrow::ranges::copy(val_casted, long_string_storage.data() + long_string_storage_offset);
                long_string_storage_offset += length;
            }
        }

        // For binary or utf-8 view arrays, an extra buffer is appended which stores
        // the lengths of each variadic data buffer as int64_t.
        // This buffer is necessary since these buffer lengths are not trivially
        // extractable from other data in an array of binary or utf-8 view type.
        u8_buffer<int64_t> buffer_sizes(
            static_cast<std::size_t>(1),
            static_cast<int64_t>(long_string_storage_size)
        );

        return {std::move(length_buffer), std::move(long_string_storage), std::move(buffer_sizes)};

#ifdef __GNUC__
#    pragma GCC diagnostic pop
#endif
    }

    template <std::ranges::sized_range T, class CR, typename Ext>
    template <std::ranges::input_range R, validity_bitmap_input VB, input_metadata_container METADATA_RANGE>
        requires std::convertible_to<std::ranges::range_value_t<R>, T>
    arrow_proxy variable_size_binary_view_array_impl<T, CR, Ext>::create_proxy(
        R&& range,
        VB&& validity_input,
        std::optional<std::string_view> name,
        std::optional<METADATA_RANGE> metadata
    )
    {
        const auto size = range_size(range);
        validity_bitmap vbitmap = ensure_validity_bitmap(size, std::forward<VB>(validity_input));
        const auto null_count = vbitmap.null_count();

        static const std::optional<std::unordered_set<sparrow::ArrowFlag>> flags{{ArrowFlag::NULLABLE}};

        // create arrow schema
        ArrowSchema schema = create_arrow_schema(std::move(name), std::move(metadata), flags);

        // create buffers
        auto buffers_parts = create_buffers(std::forward<R>(range));

        std::vector<buffer<uint8_t>> buffers;
        buffers.reserve(4);
        buffers.emplace_back(std::move(vbitmap).extract_storage());
        buffers.emplace_back(std::move(buffers_parts.length_buffer));
        buffers.emplace_back(std::move(buffers_parts.long_string_storage));
        buffers.emplace_back(std::move(buffers_parts.buffer_sizes).extract_storage());

        constexpr repeat_view<bool> children_ownership(true, 0);

        // create arrow array
        ArrowArray arr = make_arrow_array(
            static_cast<std::int64_t>(size),  // length
            static_cast<int64_t>(null_count),
            0,  // offset
            std::move(buffers),
            nullptr,  // children
            children_ownership,
            nullptr,  // dictionary
            true
        );

        arrow_proxy proxy{std::move(arr), std::move(schema)};
        Ext::init(proxy);
        return proxy;
    }

    template <std::ranges::sized_range T, class CR, typename Ext>
    template <std::ranges::input_range NULLABLE_RANGE, input_metadata_container METADATA_RANGE>
        requires std::convertible_to<std::ranges::range_value_t<NULLABLE_RANGE>, nullable<T>>
    [[nodiscard]] arrow_proxy variable_size_binary_view_array_impl<T, CR, Ext>::create_proxy(
        NULLABLE_RANGE&& nullable_range,
        std::optional<std::string_view> name,
        std::optional<METADATA_RANGE> metadata
    )
    {
        auto values = nullable_range
                      | std::views::transform(
                          [](const auto& v)
                          {
                              return v.has_value() ? static_cast<T>(v.value()) : T{};
                          }
                      );

        auto is_non_null = nullable_range
                           | std::views::transform(
                               [](const auto& v)
                               {
                                   return v.has_value();
                               }
                           );

        return create_proxy(
            std::forward<decltype(values)>(values),
            std::forward<decltype(is_non_null)>(is_non_null),
            name,
            metadata
        );
    }

    template <std::ranges::sized_range T, class CR, typename Ext>
    template <std::ranges::input_range R, input_metadata_container METADATA_RANGE>
        requires std::convertible_to<std::ranges::range_value_t<R>, T>
    [[nodiscard]] arrow_proxy variable_size_binary_view_array_impl<T, CR, Ext>::create_proxy(
        R&& range,
        bool nullable,
        std::optional<std::string_view> name,
        std::optional<METADATA_RANGE> metadata
    )
    {
        if (nullable)
        {
            return create_proxy(
                std::forward<R>(range),
                validity_bitmap{validity_bitmap::default_allocator()},
                std::move(name),
                std::move(metadata)
            );
        }

        // create arrow schema
        ArrowSchema schema = create_arrow_schema(std::move(name), std::move(metadata), std::nullopt);

        // create buffers
        auto buffers_parts = create_buffers(std::forward<R>(range));

        std::vector<buffer<uint8_t>> buffers;
        buffers.reserve(4);
        buffers.emplace_back(nullptr, 0, buffer<uint8_t>::default_allocator());  // validity bitmap
        buffers.emplace_back(std::move(buffers_parts.length_buffer));
        buffers.emplace_back(std::move(buffers_parts.long_string_storage));
        buffers.emplace_back(std::move(buffers_parts.buffer_sizes).extract_storage());
        const auto size = range_size(range);

        constexpr repeat_view<bool> children_ownership(true, 0);

        // create arrow array
        ArrowArray arr = make_arrow_array(
            static_cast<std::int64_t>(size),  // length
            static_cast<int64_t>(0),
            0,  // offset
            std::move(buffers),
            nullptr,  // children
            children_ownership,
            nullptr,  // dictionary
            true
        );

        arrow_proxy proxy{std::move(arr), std::move(schema)};
        Ext::init(proxy);
        return proxy;
    }

    template <std::ranges::sized_range T, class CR, typename Ext>
    template <std::ranges::input_range VALUE_BUFFERS_RANGE, validity_bitmap_input VB, input_metadata_container METADATA_RANGE>
        requires std::convertible_to<std::ranges::range_value_t<VALUE_BUFFERS_RANGE>, u8_buffer<uint8_t>>
    arrow_proxy variable_size_binary_view_array_impl<T, CR, Ext>::create_proxy(
        size_t element_count,
        u8_buffer<uint8_t>&& buffer_view,
        VALUE_BUFFERS_RANGE&& value_buffers,
        VB&& validity_input,
        std::optional<std::string_view> name,
        std::optional<METADATA_RANGE> metadata
    )
    {
        const auto size = buffer_view.size() / DATA_BUFFER_SIZE;
        SPARROW_ASSERT_TRUE(size == element_count);

        static const std::optional<std::unordered_set<sparrow::ArrowFlag>> flags{{ArrowFlag::NULLABLE}};

        ArrowSchema schema = create_arrow_schema(std::move(name), std::move(metadata), flags);

        auto bitmap = ensure_validity_bitmap(size, std::forward<VB>(validity_input));
        std::vector<buffer<uint8_t>> buffers;
        buffers.reserve(2 + std::ranges::size(value_buffers));
        buffers.emplace_back(std::move(bitmap).extract_storage());
        buffers.emplace_back(std::move(buffer_view).extract_storage());

        // Extract sizes before moving buffers
        {
            u8_buffer<int64_t> buffer_sizes(std::ranges::size(value_buffers));
            size_t i = 0;
            for (auto&& buf : value_buffers)
            {
                buffer_sizes[i] = static_cast<int64_t>(buf.size());
                buffers.emplace_back(std::move(buf).extract_storage());
                ++i;
            }
            buffers.push_back(std::move(buffer_sizes).extract_storage());
        }

        constexpr repeat_view<bool> children_ownership(true, 0);

        ArrowArray arr = make_arrow_array(
            static_cast<std::int64_t>(size),                 // length
            static_cast<std::int64_t>(bitmap.null_count()),  // null_count
            0,                                               // offset
            std::move(buffers),
            nullptr,  // children
            children_ownership,
            nullptr,  // dictionary
            true
        );

        arrow_proxy proxy{std::move(arr), std::move(schema)};
        Ext::init(proxy);
        return proxy;
    }

    template <std::ranges::sized_range T, class CR, typename Ext>
    constexpr auto variable_size_binary_view_array_impl<T, CR, Ext>::value_ref(size_type i) -> inner_reference
    {
        return static_cast<const self_type*>(this)->value(i);
    }

    template <std::ranges::sized_range T, class CR, typename Ext>
    constexpr auto variable_size_binary_view_array_impl<T, CR, Ext>::value(size_type i) const
        -> inner_const_reference
    {
#ifdef __GNUC__
#    pragma GCC diagnostic push
#    pragma GCC diagnostic ignored "-Wcast-align"
#endif

        SPARROW_ASSERT_TRUE(i < this->size());
        using char_or_byte = typename inner_const_reference::value_type;

        auto data_ptr = this->get_arrow_proxy().buffers()[LENGTH_BUFFER_INDEX].template data<uint8_t>()
                        + ((this->get_arrow_proxy().offset() + i) * DATA_BUFFER_SIZE);
        const auto length = static_cast<std::size_t>(read_int32_unaligned(data_ptr));

        if (length <= SHORT_STRING_SIZE)
        {
            const auto ptr = reinterpret_cast<const char_or_byte*>(data_ptr);
            const auto ret = inner_const_reference(ptr + SHORT_STRING_OFFSET, length);
            return ret;
        }
        else
        {
            const auto buffer_index = static_cast<std::size_t>(
                read_int32_unaligned(data_ptr + BUFFER_INDEX_OFFSET)
            );
            const auto buffer_offset = static_cast<std::size_t>(
                read_int32_unaligned(data_ptr + BUFFER_OFFSET_OFFSET)
            );
            const auto buffer = this->get_arrow_proxy()
                                    .buffers()[buffer_index + FIRST_VAR_DATA_BUFFER_INDEX]
                                    .template data<const char_or_byte>();
            return inner_const_reference(buffer + buffer_offset, length);
        }

#ifdef __GNUC__
#    pragma GCC diagnostic pop
#endif
    }

    template <std::ranges::sized_range T, class CR, typename Ext>
    constexpr auto variable_size_binary_view_array_impl<T, CR, Ext>::value_begin() -> value_iterator
    {
        return value_iterator(detail::layout_value_functor<self_type, inner_reference>(), 0);
    }

    template <std::ranges::sized_range T, class CR, typename Ext>
    constexpr auto variable_size_binary_view_array_impl<T, CR, Ext>::value_end() -> value_iterator
    {
        return value_iterator(detail::layout_value_functor<self_type, inner_reference>(this), this->size());
    }

    template <std::ranges::sized_range T, class CR, typename Ext>
    constexpr auto variable_size_binary_view_array_impl<T, CR, Ext>::value_cbegin() const
        -> const_value_iterator
    {
        return const_value_iterator(detail::layout_value_functor<const self_type, inner_const_reference>(this), 0);
    }

    template <std::ranges::sized_range T, class CR, typename Ext>
    constexpr auto variable_size_binary_view_array_impl<T, CR, Ext>::value_cend() const -> const_value_iterator
    {
        return const_value_iterator(
            detail::layout_value_functor<const self_type, inner_const_reference>(this),
            this->size()
        );
    }

    template <std::ranges::sized_range T, class CR, typename Ext>
    std::vector<buffer<std::uint8_t>>
    variable_size_binary_view_array_impl<T, CR, Ext>::consolidate_data_buffers()
    {
        auto& proxy = this->get_arrow_proxy();
        // Validity, views, one data buffer and the data buffer sizes.
        static constexpr std::size_t buffer_count = 4;
        if (proxy.n_buffers() == buffer_count)
        {
            return {};
        }

        auto& buffers = proxy.get_array_private_data()->buffers();
        const std::size_t data_count = buffers.size() - (buffer_count - 1);
        const std::size_t view_count = buffers[LENGTH_BUFFER_INDEX].size() / DATA_BUFFER_SIZE;

        // Where each data buffer starts in the joined one.
        std::vector<std::size_t> starts(data_count);
        std::size_t total = 0;
        for (std::size_t i = 0; i < data_count; ++i)
        {
            starts[i] = total;
            total += buffers[FIRST_VAR_DATA_BUFFER_INDEX + i].size();
        }
        if (total > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
        {
            throw std::length_error("view array: the values do not fit in a single data buffer");
        }

        // Everything that may throw comes before the views are rewritten.
        u8_buffer<std::uint8_t> merged(total);
        u8_buffer<std::int64_t> sizes(1);
        sizes[0] = static_cast<std::int64_t>(total);
        std::vector<buffer<std::uint8_t>> retired;
        retired.reserve(data_count + 1);
        buffers.reserve(buffer_count);

        for (std::size_t i = 0; i < data_count; ++i)
        {
            std::ranges::copy(buffers[FIRST_VAR_DATA_BUFFER_INDEX + i], merged.data() + starts[i]);
        }

        for (std::size_t i = 0; i < view_count; ++i)
        {
            auto* view_ptr = buffers[LENGTH_BUFFER_INDEX].data() + i * DATA_BUFFER_SIZE;
            const auto length = static_cast<std::size_t>(read_int32_unaligned(view_ptr));
            if (length <= SHORT_STRING_SIZE)
            {
                continue;
            }
            const auto buffer_index = static_cast<std::size_t>(
                read_int32_unaligned(view_ptr + BUFFER_INDEX_OFFSET)
            );
            const auto offset = static_cast<std::size_t>(read_int32_unaligned(view_ptr + BUFFER_OFFSET_OFFSET));
            if (buffer_index >= data_count
                || !is_in_buffer(offset, length, buffers[FIRST_VAR_DATA_BUFFER_INDEX + buffer_index].size()))
            {
                std::fill_n(view_ptr, DATA_BUFFER_SIZE, std::uint8_t{0});
                continue;
            }
            write_int32_unaligned(view_ptr + BUFFER_INDEX_OFFSET, std::int32_t{0});
            write_int32_unaligned(
                view_ptr + BUFFER_OFFSET_OFFSET,
                static_cast<std::int32_t>(starts[buffer_index] + offset)
            );
        }

        std::ranges::move(buffers | std::views::drop(FIRST_VAR_DATA_BUFFER_INDEX), std::back_inserter(retired));
        buffers.resize(FIRST_VAR_DATA_BUFFER_INDEX);
        buffers.push_back(std::move(merged).extract_storage());
        buffers.push_back(std::move(sizes).extract_storage());
        proxy.set_n_buffers(buffer_count);
        return retired;
    }

    template <std::ranges::sized_range T, class CR, typename Ext>
    auto variable_size_binary_view_array_impl<T, CR, Ext>::sorted_long_views(
        std::vector<buffer<std::uint8_t>>& buffers,
        size_type skip_first,
        size_type skip_last
    ) -> std::vector<long_view>
    {
        auto& view_buffer = buffers[LENGTH_BUFFER_INDEX];
        const std::size_t data_size = buffers[FIRST_VAR_DATA_BUFFER_INDEX].size();
        const size_type view_count = view_buffer.size() / DATA_BUFFER_SIZE;
        std::vector<long_view> views;
        views.reserve(view_count - (skip_last - skip_first));
        for (size_type i = 0; i < view_count; ++i)
        {
            if (i >= skip_first && i < skip_last)
            {
                continue;
            }
            auto* view_ptr = view_buffer.data() + i * DATA_BUFFER_SIZE;
            const auto length = static_cast<std::size_t>(read_int32_unaligned(view_ptr));
            if (length <= SHORT_STRING_SIZE)
            {
                continue;
            }
            const auto offset = static_cast<std::size_t>(read_int32_unaligned(view_ptr + BUFFER_OFFSET_OFFSET));
            if (read_int32_unaligned(view_ptr + BUFFER_INDEX_OFFSET) == 0
                && is_in_buffer(offset, length, data_size))
            {
                views.emplace_back(offset, view_ptr);
            }
            else
            {
                std::fill_n(view_ptr, DATA_BUFFER_SIZE, std::uint8_t{0});
            }
        }
        std::ranges::sort(views, {}, &long_view::first);
        return views;
    }

    template <std::ranges::sized_range T, class CR, typename Ext>
    std::size_t variable_size_binary_view_array_impl<T, CR, Ext>::pack_long_values(
        const std::vector<long_view>& views,
        const std::uint8_t* source,
        std::uint8_t* destination
    )
    {
        std::size_t read_end = 0;  // Source bytes before this one are packed or unused.
        std::size_t write_offset = 0;
        for (const auto& [offset, view_ptr] : views)
        {
            const std::size_t end = offset + static_cast<std::size_t>(read_int32_unaligned(view_ptr));
            const std::size_t start = std::max(offset, read_end);
            // Bytes shared with the previous views are the last ones written.
            const std::size_t new_offset = write_offset - (start - offset);
            if (end > start)
            {
                std::memmove(destination + write_offset, source + start, end - start);
                write_offset += end - start;
                read_end = end;
            }
            write_int32_unaligned(view_ptr + BUFFER_OFFSET_OFFSET, static_cast<std::int32_t>(new_offset));
        }
        return write_offset;
    }

    template <std::ranges::sized_range T, class CR, typename Ext>
    template <std::ranges::sized_range U>
        requires mpl::convertible_ranges<U, T>
    constexpr void variable_size_binary_view_array_impl<T, CR, Ext>::assign(U&& rhs, size_type index)
    {
        SPARROW_ASSERT_TRUE(index < this->size());
        const auto new_length = static_cast<std::size_t>(std::ranges::size(rhs));
        [[maybe_unused]] const auto retired_buffers = consolidate_data_buffers();

        auto& length_buffer = this->get_arrow_proxy().get_array_private_data()->buffers()[LENGTH_BUFFER_INDEX];
        const auto physical_index = this->get_arrow_proxy().offset() + index;
        // Offsets of every view in the buffer move together, including those outside the slice.
        const auto view_count = length_buffer.size() / DATA_BUFFER_SIZE;
        auto view_ptr = length_buffer.data() + (physical_index * DATA_BUFFER_SIZE);
        const auto current_length = static_cast<std::size_t>(read_int32_unaligned(view_ptr));

        // Update the length in the view structure
        write_int32_unaligned(view_ptr, static_cast<std::int32_t>(new_length));

        if (new_length <= SHORT_STRING_SIZE)
        {
            auto data_ptr = view_ptr + SHORT_STRING_OFFSET;
            std::ranges::copy(rhs, reinterpret_cast<typename T::value_type*>(data_ptr));

            // Clear any remaining bytes in the inline storage
            if (new_length < SHORT_STRING_SIZE)
            {
                std::fill_n(
                    reinterpret_cast<typename T::value_type*>(data_ptr) + new_length,
                    SHORT_STRING_SIZE - new_length,
                    typename T::value_type{}
                );
            }
        }
        else
        {
            // Handle assignment of long strings (> 12 bytes)
            // This requires managing the variadic buffers and potentially reorganizing the layout

            auto& buffers = this->get_arrow_proxy().get_array_private_data()->buffers();
            auto& var_data_buffer = buffers[FIRST_VAR_DATA_BUFFER_INDEX];
            auto& buffer_sizes_buffer = buffers[buffers.size() - 1];  // Last buffer contains sizes

            const bool was_long_string = current_length > SHORT_STRING_SIZE;
            std::size_t current_buffer_offset = 0;

            if (was_long_string)
            {
                current_buffer_offset = static_cast<std::size_t>(
                    read_int32_unaligned(view_ptr + BUFFER_OFFSET_OFFSET)
                );
            }

            auto transformed_data = rhs
                                    | std::ranges::views::transform(
                                        transform_to<typename T::value_type, typename T::value_type>
                                    );

            // Check for memory reuse optimization: if the new value is identical to existing data
            bool can_reuse_memory = false;
            if (was_long_string && new_length == current_length)
            {
                const auto* existing_data = var_data_buffer.data() + current_buffer_offset;
                can_reuse_memory = std::ranges::equal(
                    transformed_data,
                    std::span<const typename T::value_type>(
                        reinterpret_cast<const typename T::value_type*>(existing_data),
                        new_length
                    )
                );
            }

            if (can_reuse_memory)
            {
                // Data is identical - just update the view structure prefix and we're done
                auto prefix_range = rhs | std::ranges::views::take(PREFIX_SIZE);
                auto prefix_transformed = prefix_range
                                          | std::ranges::views::transform(
                                              transform_to<std::uint8_t, typename T::value_type>
                                          );
                std::ranges::copy(prefix_transformed, view_ptr + PREFIX_OFFSET);
                return;  // Early exit - no buffer management needed
            }

            // Calculate space requirements and buffer management strategy
            const auto length_diff = static_cast<std::ptrdiff_t>(new_length)
                                     - static_cast<std::ptrdiff_t>(current_length);
            const bool can_fit_in_place = was_long_string && length_diff <= 0;

            std::size_t final_offset = 0;

            if (can_fit_in_place)
            {
                // We can reuse the existing space (new data is same size or smaller)
                final_offset = current_buffer_offset;

                // If the new data is smaller, we need to compact the buffer
                if (length_diff < 0)
                {
                    const auto bytes_to_compact = static_cast<std::size_t>(-length_diff);
                    const auto move_start = current_buffer_offset + current_length;
                    const auto move_end = var_data_buffer.size();
                    const auto bytes_to_move = move_end - move_start;

                    if (bytes_to_move > 0)
                    {
                        std::move(
                            var_data_buffer.data() + move_start,
                            var_data_buffer.data() + move_end,
                            var_data_buffer.data() + move_start - bytes_to_compact
                        );
                    }

                    var_data_buffer.resize(var_data_buffer.size() - bytes_to_compact);

                    // Update buffer offsets for all elements that come after this one
                    update_buffer_offsets_after(
                        length_buffer.data(),
                        view_count,
                        DATA_BUFFER_SIZE,
                        SHORT_STRING_SIZE,
                        BUFFER_OFFSET_OFFSET,
                        move_start - 1,  // offsets are compared with `>`: include the one at move_start
                        -static_cast<std::ptrdiff_t>(bytes_to_compact),
                        physical_index
                    );

                    // Update buffer sizes metadata
                    update_buffer_sizes_metadata(
                        buffer_sizes_buffer,
                        static_cast<std::int64_t>(var_data_buffer.size())
                    );
                }
            }
            else
            {
                // Need to expand buffer or assign to new location
                const auto expansion_needed = was_long_string ? length_diff
                                                              : static_cast<std::ptrdiff_t>(new_length);
                const auto new_var_buffer_size = var_data_buffer.size() + expansion_needed;

                if (was_long_string && length_diff > 0)
                {
                    // Expand in-place: move data after current element to make space
                    final_offset = current_buffer_offset;
                    const auto expansion_bytes = static_cast<std::size_t>(length_diff);
                    const auto move_start = current_buffer_offset + current_length;
                    const auto bytes_to_move = var_data_buffer.size() - move_start;

                    // Resize buffer first
                    var_data_buffer.resize(new_var_buffer_size);

                    if (bytes_to_move > 0)
                    {
                        // Move data to make space for expansion
                        std::move_backward(
                            var_data_buffer.data() + move_start,
                            var_data_buffer.data() + move_start + bytes_to_move,
                            var_data_buffer.data() + move_start + bytes_to_move + expansion_bytes
                        );
                    }

                    // Update buffer offsets for all elements that come after this one
                    update_buffer_offsets_after(
                        length_buffer.data(),
                        view_count,
                        DATA_BUFFER_SIZE,
                        SHORT_STRING_SIZE,
                        BUFFER_OFFSET_OFFSET,
                        move_start - 1,  // threshold is just before move_start
                        static_cast<std::ptrdiff_t>(expansion_bytes),
                        physical_index
                    );
                }
                else
                {
                    // Append to end of buffer (new long string)
                    final_offset = var_data_buffer.size();
                    var_data_buffer.resize(new_var_buffer_size);
                }

                // Update buffer sizes metadata
                update_buffer_sizes_metadata(buffer_sizes_buffer, static_cast<std::int64_t>(new_var_buffer_size));
            }

            std::ranges::copy(
                rhs | std::ranges::views::transform(transform_to<std::uint8_t, typename T::value_type>),
                var_data_buffer.data() + final_offset
            );

            // Update view structure for long string format
            // Write prefix (first 4 bytes)
            auto prefix_range = rhs | std::ranges::views::take(PREFIX_SIZE);
            auto prefix_transformed = prefix_range
                                      | std::ranges::views::transform(
                                          transform_to<std::uint8_t, typename T::value_type>
                                      );
            std::ranges::copy(prefix_transformed, view_ptr + PREFIX_OFFSET);

            // The view stores the index among the variadic data buffers (read back as
            // buffers()[index + FIRST_VAR_DATA_BUFFER_INDEX]), so the first one is 0.
            write_int32_unaligned(view_ptr + BUFFER_INDEX_OFFSET, std::int32_t{0});

            write_int32_unaligned(view_ptr + BUFFER_OFFSET_OFFSET, static_cast<std::int32_t>(final_offset));
        }
    }

    template <std::ranges::sized_range T, class CR, typename Ext>
    template <std::ranges::sized_range U>
        requires mpl::convertible_ranges<U, T>
    void variable_size_binary_view_array_impl<T, CR, Ext>::resize_values(size_type new_length, U value)
    {
        const size_t current_size = this->size();

        if (new_length == current_size)
        {
            return;
        }

        if (new_length < current_size)
        {
            erase_values(sparrow::next(value_cbegin(), new_length), current_size - new_length);
        }
        else
        {
            insert_value(value_cend(), value, new_length - current_size);
        }
    }

    template <std::ranges::sized_range T, class CR, typename Ext>
    template <std::ranges::sized_range U>
        requires mpl::convertible_ranges<U, T>
    auto
    variable_size_binary_view_array_impl<T, CR, Ext>::insert_value(const_value_iterator pos, U value, size_type count)
        -> value_iterator
    {
        const auto repeat_view = sparrow::repeat_view{value, count};
        return insert_values(pos, std::ranges::begin(repeat_view), std::ranges::end(repeat_view));
    }

    template <std::ranges::sized_range T, class CR, typename Ext>
    template <mpl::iterator_of_type<T> InputIt>
    auto variable_size_binary_view_array_impl<T, CR, Ext>::insert_values(
        const_value_iterator pos,
        InputIt first,
        InputIt last
    ) -> value_iterator
    {
        SPARROW_ASSERT_TRUE(first <= last);
        const size_type count = static_cast<size_type>(std::distance(first, last));
        if (count == 0)
        {
            const auto insert_index = std::distance(value_cbegin(), pos);
            return value_begin() + insert_index;
        }

        const auto logical_index = static_cast<size_t>(std::distance(value_cbegin(), pos));
        auto& proxy = this->get_arrow_proxy();
        [[maybe_unused]] const auto retired_buffers = consolidate_data_buffers();
        auto& buffers = proxy.get_array_private_data()->buffers();
        const auto insert_index = proxy.offset() + logical_index;
        const size_type current_size = buffers[LENGTH_BUFFER_INDEX].size() / DATA_BUFFER_SIZE;
        const auto new_size = current_size + count;

        // Calculate total additional variadic storage needed
        std::size_t additional_var_storage = 0;
        std::vector<std::size_t> value_lengths;
        value_lengths.reserve(count);

        for (auto it = first; it != last; ++it)
        {
            const auto length = static_cast<std::size_t>(std::ranges::size(*it));
            value_lengths.push_back(length);
            if (length > SHORT_STRING_SIZE)
            {
                additional_var_storage += length;
            }
        }

        const auto new_view_buffer_size = new_size * DATA_BUFFER_SIZE;
        buffers[LENGTH_BUFFER_INDEX].resize(new_view_buffer_size);

        if (additional_var_storage > 0)
        {
            const auto current_var_size = buffers[FIRST_VAR_DATA_BUFFER_INDEX].size();
            buffers[FIRST_VAR_DATA_BUFFER_INDEX].resize(current_var_size + additional_var_storage);
        }

        auto& buffer_sizes = buffers[buffers.size() - 1];
        update_buffer_sizes_metadata(
            buffer_sizes,
            static_cast<std::int64_t>(buffers[FIRST_VAR_DATA_BUFFER_INDEX].size())
        );

        // Shift existing view structures after insertion point
        auto* view_data = buffers[LENGTH_BUFFER_INDEX].data();
        if (insert_index < current_size)
        {
            const auto bytes_to_move = (current_size - insert_index) * DATA_BUFFER_SIZE;
            const auto src_offset = insert_index * DATA_BUFFER_SIZE;
            const auto dst_offset = (insert_index + count) * DATA_BUFFER_SIZE;

            std::memmove(view_data + dst_offset, view_data + src_offset, bytes_to_move);
        }

        // Insert new view structures
        std::size_t var_offset = buffers[FIRST_VAR_DATA_BUFFER_INDEX].size() - additional_var_storage;
        size_type value_idx = 0;

        for (auto it = first; it != last; ++it, ++value_idx)
        {
            const auto view_index = insert_index + value_idx;
            auto* view_ptr = view_data + (view_index * DATA_BUFFER_SIZE);
            const auto value_length = value_lengths[value_idx];

            const auto& current_value = *it;

            // Write length
            const std::int32_t value_length_int32 = static_cast<std::int32_t>(value_length);
            std::memcpy(view_ptr, &value_length_int32, sizeof(std::int32_t));

            if (value_length <= SHORT_STRING_SIZE)
            {
                // Store inline - convert and copy elements manually
                std::ranges::transform(
                    current_value,
                    view_ptr + SHORT_STRING_OFFSET,
                    transform_to<std::uint8_t, typename T::value_type>
                );

                std::fill(
                    view_ptr + SHORT_STRING_OFFSET + value_length,
                    view_ptr + DATA_BUFFER_SIZE,
                    std::uint8_t(0)
                );
            }
            else
            {
                // Store prefix - copy first PREFIX_SIZE elements manually
                std::ranges::transform(
                    current_value | std::views::take(PREFIX_SIZE),
                    view_ptr + PREFIX_OFFSET,
                    transform_to<std::uint8_t, typename T::value_type>
                );

                // Set buffer index
                const std::int32_t buffer_index_zero = 0;
                std::memcpy(view_ptr + BUFFER_INDEX_OFFSET, &buffer_index_zero, sizeof(std::int32_t));

                // Set buffer offset
                const std::int32_t var_offset_int32 = static_cast<std::int32_t>(var_offset);
                std::memcpy(view_ptr + BUFFER_OFFSET_OFFSET, &var_offset_int32, sizeof(std::int32_t));

                // Copy data to variadic buffer - convert and copy manually
                std::ranges::transform(
                    current_value,
                    buffers[FIRST_VAR_DATA_BUFFER_INDEX].data() + var_offset,
                    transform_to<std::uint8_t, typename T::value_type>
                );

                var_offset += value_length;
            }
        }

        // Update buffers
        proxy.update_buffers();

        return value_begin() + static_cast<difference_type>(logical_index);
    }

    template <std::ranges::sized_range T, class CR, typename Ext>
    auto
    variable_size_binary_view_array_impl<T, CR, Ext>::erase_values(const_value_iterator pos, size_type count)
        -> value_iterator
    {
        const size_t logical_index = static_cast<size_t>(std::distance(value_cbegin(), pos));

        // Validate bounds and handle zero count
        if (logical_index + count > this->size())
        {
            count = this->size() - logical_index;
        }

        if (count == 0)
        {
            return value_begin() + static_cast<difference_type>(logical_index);
        }

        auto& proxy = this->get_arrow_proxy();
        [[maybe_unused]] const auto retired_buffers = consolidate_data_buffers();
        auto& buffers = proxy.get_array_private_data()->buffers();
        auto* view_data = buffers[LENGTH_BUFFER_INDEX].data();
        const size_t erase_index = proxy.offset() + logical_index;
        const size_t current_size = buffers[LENGTH_BUFFER_INDEX].size() / DATA_BUFFER_SIZE;
        const auto new_size = current_size - count;

        // Calculate how much variadic storage will be freed
        std::size_t freed_var_storage = 0;

        // Calculate freed storage from elements being erased
        for (size_type i = erase_index; i < erase_index + count; ++i)
        {
            auto* view_ptr = view_data + (i * DATA_BUFFER_SIZE);
            std::int32_t length;
            std::memcpy(&length, view_ptr, sizeof(std::int32_t));
            if (static_cast<std::size_t>(length) > SHORT_STRING_SIZE)
            {
                freed_var_storage += static_cast<std::size_t>(length);
            }
        }

        // Handle empty array case
        if (new_size == 0)
        {
            // Resize all buffers to empty
            if (buffers[0].size() > 0)
            {
                buffers[0].clear();
            }
            buffers[LENGTH_BUFFER_INDEX].clear();
            buffers[FIRST_VAR_DATA_BUFFER_INDEX].clear();

            auto& buffer_sizes = buffers[buffers.size() - 1];
            update_buffer_sizes_metadata(buffer_sizes, 0);

            proxy.update_buffers();
            return value_begin();
        }

        // Compact variadic buffer if needed
        if (freed_var_storage > 0)
        {
            auto& var_buffer = buffers[FIRST_VAR_DATA_BUFFER_INDEX];
            const auto live = sorted_long_views(buffers, erase_index, erase_index + count);
            var_buffer.resize(pack_long_values(live, var_buffer.data(), var_buffer.data()));

            // Update buffer sizes metadata
            auto& buffer_sizes = buffers[buffers.size() - 1];
            update_buffer_sizes_metadata(buffer_sizes, static_cast<std::int64_t>(var_buffer.size()));
        }

        // Compact view buffer - move elements after erase range
        if (erase_index + count < current_size)
        {
            const auto src_offset = (erase_index + count) * DATA_BUFFER_SIZE;
            const auto dst_offset = erase_index * DATA_BUFFER_SIZE;
            const auto bytes_to_move = (current_size - erase_index - count) * DATA_BUFFER_SIZE;

            std::memmove(view_data + dst_offset, view_data + src_offset, bytes_to_move);
        }

        // Resize view buffer
        buffers[LENGTH_BUFFER_INDEX].resize(new_size * DATA_BUFFER_SIZE);

        // Update buffers
        proxy.update_buffers();

        // Return iterator to element after last erased, or end if we erased to the end
        return logical_index + count < this->size() ? sparrow::next(value_begin(), logical_index) : value_end();
    }

}
