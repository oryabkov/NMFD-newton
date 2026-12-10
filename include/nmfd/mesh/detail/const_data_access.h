// Copyright © 2016-2021 Ryabkov Oleg Igorevich, Evstigneev Nikolay Mikhaylovitch

// This file is part of SimpleCFD.

// SimpleCFD is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, version 2 only of the License.

// SimpleCFD is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.

// You should have received a copy of the GNU General Public License
// along with SimpleCFD.  If not, see <http://www.gnu.org/licenses/>.

#ifndef __NMFD_MESH_DEVICE_MESH_CONST_DATA_ACCESS_H__
#define __NMFD_MESH_DEVICE_MESH_CONST_DATA_ACCESS_H__

#include "scfd/utils/device_tag.h"
#include "nmfd/mesh/cubature_reference.h"

/// cubature order for generic (shape function based) mesh geometric quantities calc (volumes, face areas)
#ifndef NMFD_DEVICE_MESH_CUBATURE_ORDER
#define NMFD_DEVICE_MESH_CUBATURE_ORDER 3
#endif

namespace nmfd
{
namespace mesh
{
namespace detail
{

template <class T, class Memory, int Dim, class Ord>
__DEVICE_TAG__ const device_mesh<T, Memory, Dim, Ord> &get_mesh()
{
    //TODO some kind of error
}

template <class T, int Dim>
__DEVICE_TAG__ const gmsh_mesh_elem_reference<T, Dim> &get_elem_ref()
{
    //TODO some kind of error
}

template <class T, int Dim>
__DEVICE_TAG__ const cubature_reference<NMFD_DEVICE_MESH_CUBATURE_ORDER, T, Dim> &get_cub_ref()
{
    //TODO some kind of error
}

} /// namespace detail
} /// namespace mesh
} /// namespace nmfd

#endif
