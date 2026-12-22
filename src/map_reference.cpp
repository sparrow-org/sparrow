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

#include "sparrow/map_reference.hpp"

#include "sparrow/map_array.hpp"

namespace sparrow
{
    map_reference::map_reference(array_type* array, size_type index)
        : p_array(array)
        , m_index(index)
        , m_value(static_cast<const array_type&>(*array).value(index))
    {
    }

    map_reference& map_reference::operator=(const map_value& value)
    {
        p_array->set_value(m_index, value);
        m_value = static_cast<const array_type&>(*p_array).value(m_index);
        return *this;
    }

    map_reference& map_reference::operator=(const map_reference& rhs)
    {
        // A null source has no entries to copy (its key type may not even match): the nullable
        // wrapper around this reference only has to record the null.
        if ((p_array != rhs.p_array || m_index != rhs.m_index)
            && static_cast<const array_type&>(*rhs.p_array)[rhs.m_index].has_value())
        {
            operator=(rhs.m_value);
        }
        return *this;
    }
}
