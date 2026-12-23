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

#ifndef __NMFD_MESH_GMSH_MESH_ELEM_REFERENCE_H__
#define __NMFD_MESH_GMSH_MESH_ELEM_REFERENCE_H__

//TODO mesh/device_tag.h is temporal

#include <limits>

#include <scfd/utils/device_tag.h>
#include <scfd/static_vec/vec.h>
#include <scfd/static_mat/mat.h>

//NOTE all element types, vertexes and faces enumerations, local coordinate systes are synced with gmsh system
//for more visit http://gmsh.info/doc/texinfo/gmsh.html :
/*

1D:
1    2-node line. 
2D:
2    3-node triangle. 
3    4-node quadrangle. 
3D:
4    4-node tetrahedron. 
5    8-node hexahedron. 
6    6-node prism. 
7    5-node pyramid. 

1D:
8    3-node second order line (2 nodes associated with the vertices and 1 with the edge). 
2D:
9    6-node second order triangle (3 nodes associated with the vertices and 3 with the edges). 
10    9-node second order quadrangle (4 nodes associated with the vertices, 4 with the edges and 1 with the face). 
3D:
11    10-node second order tetrahedron (4 nodes associated with the vertices and 6 with the edges). 
12    27-node second order hexahedron (8 nodes associated with the vertices, 12 with the edges, 6 with the faces and 1 with the volume). 
13    18-node second order prism (6 nodes associated with the vertices, 9 with the edges and 3 with the quadrangular faces). 
14    14-node second order pyramid (5 nodes associated with the vertices, 8 with the edges and 1 with the quadrangular face). 
15    1-node point. 
16    8-node second order quadrangle (4 nodes associated with the vertices and 4 with the edges). 
17    20-node second order hexahedron (8 nodes associated with the vertices and 12 with the edges). 
18    15-node second order prism (6 nodes associated with the vertices and 9 with the edges). 
19    13-node second order pyramid (5 nodes associated with the vertices and 8 with the edges). 
20    9-node third order incomplete triangle (3 nodes associated with the vertices, 6 with the edges) 
21    10-node third order triangle (3 nodes associated with the vertices, 6 with the edges, 1 with the face) 
22    12-node fourth order incomplete triangle (3 nodes associated with the vertices, 9 with the edges) 
23    15-node fourth order triangle (3 nodes associated with the vertices, 9 with the edges, 3 with the face) 
24    15-node fifth order incomplete triangle (3 nodes associated with the vertices, 12 with the edges) 
25    21-node fifth order complete triangle (3 nodes associated with the vertices, 12 with the edges, 6 with the face) 
26    4-node third order edge (2 nodes associated with the vertices, 2 internal to the edge) 
27    5-node fourth order edge (2 nodes associated with the vertices, 3 internal to the edge) 
28    6-node fifth order edge (2 nodes associated with the vertices, 4 internal to the edge) 
29    20-node third order tetrahedron (4 nodes associated with the vertices, 12 with the edges, 4 with the faces) 
30    35-node fourth order tetrahedron (4 nodes associated with the vertices, 18 with the edges, 12 with the faces, 1 in the volume) 
31    56-node fifth order tetrahedron (4 nodes associated with the vertices, 24 with the edges, 24 with the faces, 4 in the volume) 
92    64-node third order hexahedron (8 nodes associated with the vertices, 24 with the edges, 24 with the faces, 8 in the volume) 
93    125-node fourth order hexahedron (8 nodes associated with the vertices, 36 with the edges, 54 with the faces, 27 in the volume) 

*/

namespace nmfd
{
namespace mesh
{

/**
* Think that Dim abstraction is not needed (on level of mesh all elements are 3d)
* Ordinal is also not needed (not much elements, int is more then enoght)
*/

//High order (curved) element types are mapped to their primary (linear) counterparts
//which share reference geometry (corners, faces enumeration) and cubature tables.
//Defined as a free function so that it is also usable from contexts without an element
//reference instance (i.e. cubature_reference accessors).
//TODO other high order types (10, 12, 13, 14, 16, 17, 18, 19, ...)
__DEVICE_TAG__ inline int get_gmsh_primary_elem_type( int elem_type )
{
    switch ( elem_type )
    {
    case 8:
        return 1;
    case 9:
        return 2;
    case 10:
        return 3;
    case 11:
        return 4;
    case 12:
        return 5;
    default:
        return elem_type;
    }
}

//NOTE constructor below unconditionally initializes data for all supported element types
//(currently 1..7, 9, 11), so template parameters must cover them
//(ElemTypesNum >= 12, MaxVertsNum >= 10, FaceMaxVertsNum >= 6).
//Quad family second order types (10, 16) and other high order types are still TODO.

template <class T, int Dim, int ElemTypesNum = 12, int MaxFacesNum = 6, int MaxVertsNum = 10, int FaceMaxVertsNum = 6>
struct gmsh_mesh_elem_reference
{
    static const int dim = Dim;

    //NOTE pretending vec_t has the same dimension as solver/mesh dims for now
    using vec = scfd::static_vec::vec<T, Dim>;

    static const int max_verts_n      = MaxVertsNum;
    static const int face_max_verts_n = FaceMaxVertsNum;
    /// max primary (corner) vertex count over the supported face types: line2/line3: 2,
    /// tri3/tri6: 3, quad4/quad8: 4 (TODO quad9 center point - out of scope for now)
    static const int face_max_prim_verts_n = 4;

    int faces_n[ElemTypesNum];
    int verts_n[ElemTypesNum];
    int prim_verts_n[ElemTypesNum];
    vec verts[ElemTypesNum][MaxVertsNum];
    vec prim_verts[ElemTypesNum][MaxVertsNum];
    int face_elem_type[ElemTypesNum][MaxFacesNum];
    int face_verts_n[ElemTypesNum][MaxFacesNum];
    int face_prim_verts_n[ElemTypesNum][MaxFacesNum];
    int face_verts[ElemTypesNum][MaxFacesNum][FaceMaxVertsNum];
    int face_prim_verts[ElemTypesNum][MaxFacesNum][FaceMaxVertsNum];

    __DEVICE_TAG__ int get_faces_n( int elem_type ) const
    {
        return faces_n[elem_type];
        //TODO elem_type error
    }
    __DEVICE_TAG__ int get_verts_n( int elem_type ) const
    {
        return verts_n[elem_type];
        //TODO elem_type error
    }
    __DEVICE_TAG__ int get_prim_verts_n( int elem_type ) const
    {
        return prim_verts_n[elem_type];
        //TODO elem_type error
    }
    __DEVICE_TAG__ const vec &get_vert( int elem_type, int vert_i ) const
    {
        return verts[elem_type][vert_i];
        //TODO elem_type/vert_i error
    }
    __DEVICE_TAG__ void get_vert( int elem_type, int vert_i, vec &res ) const
    {
        res = verts[elem_type][vert_i];
        //TODO elem_type/vert_i error
    }
    __DEVICE_TAG__ T get_vert( int elem_type, int vert_i, int j ) const
    {
        return verts[elem_type][vert_i][j];
        //TODO elem_type/vert_i/j error
    }
    __DEVICE_TAG__ const vec &get_prim_vert( int elem_type, int vert_i ) const
    {
        return prim_verts[elem_type][vert_i];
        //TODO elem_type/vert_i error
    }
    __DEVICE_TAG__ void get_prim_vert( int elem_type, int vert_i, vec &res ) const
    {
        res = prim_verts[elem_type][vert_i];
        //TODO elem_type/vert_i error
    }
    __DEVICE_TAG__ T get_prim_vert( int elem_type, int vert_i, int j ) const
    {
        return prim_verts[elem_type][vert_i][j];
        //TODO elem_type/vert_i/j error
    }
    __DEVICE_TAG__ int get_face_elem_type( int elem_type, int face_i ) const
    {
        return face_elem_type[elem_type][face_i];
    }
    __DEVICE_TAG__ int get_face_verts_n( int elem_type, int face_i ) const
    {
        return face_verts_n[elem_type][face_i];
        //TODO elem_type/face_i error
    }
    __DEVICE_TAG__ int get_face_prim_verts_n( int elem_type, int face_i ) const
    {
        return face_prim_verts_n[elem_type][face_i];
        //TODO elem_type/face_i error
    }
    __DEVICE_TAG__ int get_face_vert_i( int elem_type, int face_i, int face_vert_i ) const
    {
        return face_verts[elem_type][face_i][face_vert_i];
    }
    __DEVICE_TAG__ const vec &get_face_vert( int elem_type, int face_i, int vert_i ) const
    {
        return verts[elem_type][face_verts[elem_type][face_i][vert_i]];
    }
    __DEVICE_TAG__ void get_face_vert( int elem_type, int face_i, int vert_i, vec &res ) const
    {
        res = verts[elem_type][face_verts[elem_type][face_i][vert_i]];
    }
    __DEVICE_TAG__ T get_face_vert( int elem_type, int face_i, int vert_i, int j ) const
    {
        return verts[elem_type][face_verts[elem_type][face_i][vert_i]][j];
    }
    __DEVICE_TAG__ void get_face_verts( int elem_type, int face_i, vec vertexes[FaceMaxVertsNum] ) const
    {
        //to make unroll possible
        //TODO excplicit unroll??
        for ( int i = 0; i < FaceMaxVertsNum; ++i )
        {
            if ( i == get_face_verts_n( elem_type, face_i ) )
                break;
            vertexes[i] = get_face_vert( elem_type, face_i, i );
        }
    }
    __DEVICE_TAG__ int get_face_prim_vert_i( int elem_type, int face_i, int face_vert_i ) const
    {
        return face_prim_verts[elem_type][face_i][face_vert_i];
    }
    __DEVICE_TAG__ const vec &get_face_prim_vert( int elem_type, int face_i, int vert_i ) const
    {
        return prim_verts[elem_type][face_verts[elem_type][face_i][vert_i]];
    }
    __DEVICE_TAG__ void get_face_prim_vert( int elem_type, int face_i, int vert_i, vec &res ) const
    {
        res = prim_verts[elem_type][face_prim_verts[elem_type][face_i][vert_i]];
    }
    __DEVICE_TAG__ T get_face_prim_vert( int elem_type, int face_i, int vert_i, int j ) const
    {
        return prim_verts[elem_type][face_prim_verts[elem_type][face_i][vert_i]][j];
    }
    __DEVICE_TAG__ void get_face_prim_verts( int elem_type, int face_i, vec vertexes[FaceMaxVertsNum] ) const
    {
        //to make unroll possible
        //TODO excplicit unroll??
        for ( int i = 0; i < FaceMaxVertsNum; ++i )
        {
            if ( i == get_face_prim_verts_n( elem_type, face_i ) )
                break;
            vertexes[i] = get_face_prim_vert( elem_type, face_i, i );
        }
    }

    __DEVICE_TAG__ void
    get_face_verts_phys( int elem_type, const vec *elem_vertexes, int face_i, vec vertexes[FaceMaxVertsNum] ) const
    {
        //to make unroll possible
        //TODO excplicit unroll??
        for ( int i = 0; i < FaceMaxVertsNum; ++i )
        {
            if ( i == get_face_verts_n( elem_type, face_i ) )
                break;
            ref_to_phys( elem_type, elem_vertexes, get_face_vert( elem_type, face_i, i ), vertexes[i] );
        }
    }
    //see free function nmfd::mesh::get_gmsh_primary_elem_type comment
    __DEVICE_TAG__ int get_primary_elem_type( int elem_type ) const
    {
        return nmfd::mesh::get_gmsh_primary_elem_type( elem_type );
    }
    __DEVICE_TAG__ bool is_3d( int elem_type ) const
    {
        //NOTE only volume element types; face/line types (1, 2, 3, 8, 9, 10...) are not 3d
        if ( ( elem_type == 4 ) || ( elem_type == 5 ) || ( elem_type == 6 ) || ( elem_type == 7 ) ||
             ( elem_type == 11 ) || ( elem_type == 12 ) )
            return true;
        return false; //TODO other 3d high order volume types (13 prism15, 14 pyra13, 15 hexa27) when supported
    }
    __DEVICE_TAG__ bool is_2d( int elem_type ) const
    {
        //NOTE types with 2d reference element (tri/quad families) embedded in higher dim space
        if ( ( elem_type == 2 ) || ( elem_type == 3 ) || ( elem_type == 9 ) || ( elem_type == 10 ) )
            return true;
        return false; //TODO quad family check whether correct when implemented
    }
    //P2 (second order) nodal shape functions for tri6 (type 9) and tet10 (type 11) implemented
    //via barycentric coordinates on the reference simplex: for space_dim == 3 (tet)
    //lambda_0 = 1 - u - v - w, lambda_i = ref[i - 1] (i = 1..3);
    //for space_dim == 2 (tri, planar, 3rd ref component is ignored)
    //lambda_0 = 1 - u - v, lambda_i = ref[i - 1] (i = 1..2).
    //NOTE unlike other cases below there is no explicit source reference for this (vendored gmsh
    //has no explicit TRI_6/TET_10 case in BasisFactory) - implementation was AI generated, human verified.
    //Key correctness points, each easily verifiable by hand: N_i is a 2nd order polynomial of
    //reference coordinates; N_i == 1 at its own reference node and N_i == 0 at every other node
    //(Kronecker delta property); partition of unity sum_i N_i == 1.
    //All of them are checked in test/mesh/test_gmsh_mesh_elem_reference.cpp.
    __DEVICE_TAG__ static T p2_lambda( int k, const vec &ref, int space_dim )
    {
        if ( k == 0 )
        {
            T res = T( 1.f ) - ref[0];
            for ( int j = 1; j < space_dim; ++j )
                res -= ref[j];
            return res;
        }
        return ref[k - 1];
    }
    __DEVICE_TAG__ static T p2_lambda_der( int k, int j, int space_dim )
    {
        if ( j >= space_dim )
            return T( 0.f );
        if ( k == 0 )
            return T( -1.f );
        return ( k - 1 == j ? T( 1.f ) : T( 0.f ) );
    }
    //Mid-side node numbering follows gmsh edge tables:
    //type 11 - nodes 4..9 on MTetrahedron edges_tetra {{0,1},{1,2},{2,0},{3,0},{3,2},{3,1}},
    //type 9 - nodes 3..5 on MTriangle edges_tri {{0,1},{1,2},{2,0}}.
    __DEVICE_TAG__ static void p2_edge_prim_verts( int elem_type, int edge_i, int &a, int &b )
    {
        if ( elem_type == 11 )
        {
            switch ( edge_i )
            {
            case 0: a = 0; b = 1; break;
            case 1: a = 1; b = 2; break;
            case 2: a = 2; b = 0; break;
            case 3: a = 3; b = 0; break;
            case 4: a = 3; b = 2; break;
            default: a = 3; b = 1; break;
            }
        }
        else /// elem_type == 9
        {
            a = edge_i;
            b = ( edge_i + 1 ) % 3;
        }
    }
    //TODO for now seems that it has too many if's clauses so it's better not use it frequently; for now it's used only in preface
    //unfortunatly i did not figure out how to make all this static (there is no template methods specialization inside template classes)
    //NOTE for plananr elements 3rd component in reference coordinates is simply ignored
    __DEVICE_TAG__ T shape_func( int elem_type, int vert_i, const vec &ref ) const
    {
        if ( elem_type == 2 )
        {
            if ( vert_i == 0 )
                return ( T( 1.f ) - ref[0] - ref[1] );
            else if ( vert_i == 1 )
                return ref[0];
            else if ( vert_i == 2 )
                return ref[1]; //TODO else ERROR
        }
        else if ( elem_type == 3 )
        {
            //from course http://www.colorado.edu/engineering/CAS/courses.d/AFEM.d/AFEM.Ch11.d/AFEM.Ch11.pdf
            return ( T( 1.f ) + verts[elem_type][vert_i][0] * ref[0] ) *
                   ( T( 1.f ) + verts[elem_type][vert_i][1] * ref[1] ) / T( 4.f );
        }
        else if ( elem_type == 1 )
        {
            // LINE2: nodes at xi = -1, +1
            if ( vert_i == 0 )
                return ( T( 1.f ) - ref[0] ) / T( 2.f );
            else if ( vert_i == 1 )
                return ( T( 1.f ) + ref[0] ) / T( 2.f ); //TODO else ERROR
        }
        else if ( elem_type == 8 )
        {
            // LINE3: nodes at xi = -1, +1, middle at 0
            if ( vert_i == 0 )
                return ref[0] * ( ref[0] - T( 1.f ) ) / T( 2.f );
            else if ( vert_i == 1 )
                return ref[0] * ( ref[0] + T( 1.f ) ) / T( 2.f );
            else if ( vert_i == 2 )
                return T( 1.f ) - ref[0] * ref[0]; //TODO else ERROR
        }
        else if ( elem_type == 4 )
        {
            if ( vert_i == 0 )
                return ( T( 1.f ) - ref[0] - ref[1] - ref[2] );
            else if ( vert_i == 1 )
                return ref[0];
            else if ( vert_i == 2 )
                return ref[1];
            else if ( vert_i == 3 )
                return ref[2]; //TODO else ERROR
        }
        else if ( elem_type == 5 )
        {
            //from course http://www.colorado.edu/engineering/CAS/courses.d/AFEM.d/AFEM.Ch11.d/AFEM.Ch11.pdf
            return ( T( 1.f ) + verts[elem_type][vert_i][0] * ref[0] ) *
                   ( T( 1.f ) + verts[elem_type][vert_i][1] * ref[1] ) *
                   ( T( 1.f ) + verts[elem_type][vert_i][2] * ref[2] ) / T( 8.f );
        }
        else if ( elem_type == 6 )
        {
            T tri_res, lin_res;
            if ( ( vert_i == 0 ) || ( vert_i == 3 ) )
                tri_res = ( T( 1.f ) - ref[0] - ref[1] );
            else if ( ( vert_i == 1 ) || ( vert_i == 4 ) )
                tri_res = ref[0];
            else if ( ( vert_i == 2 ) || ( vert_i == 5 ) )
                tri_res = ref[1];
            //TODO error else
            lin_res = ( T( 1.f ) + verts[elem_type][vert_i][2] * ref[2] ) / T( 2.f );
            return lin_res * tri_res;
        }
        else if ( ( elem_type == 9 ) || ( elem_type == 11 ) )
        {
            int space_dim      = ( elem_type == 11 ? 3 : 2 );
            int prim_verts_num = ( elem_type == 11 ? 4 : 3 );
            if ( vert_i < prim_verts_num )
            {
                T l = p2_lambda( vert_i, ref, space_dim );
                return l * ( T( 2.f ) * l - T( 1.f ) );
            }
            int a, b;
            p2_edge_prim_verts( elem_type, vert_i - prim_verts_num, a, b );
            return T( 4.f ) * p2_lambda( a, ref, space_dim ) * p2_lambda( b, ref, space_dim );
        }
        else
        {
            //TODO others
        }
    }
    __DEVICE_TAG__ T shape_func_der( int elem_type, int vert_i, const vec &ref, int j ) const
    {
        if ( elem_type == 2 )
        {
            if ( j == 2 )
                return T( 0.f );
            if ( vert_i == 0 )
                return T( -1.f );
            else
                return ( vert_i - 1 == j ? T( 1.f ) : T( 0.f ) );
            //TODO check whether vert_i < 3, otherwise ERROR (use assert, because it's logic_error)
        }
        else if ( elem_type == 3 )
        {
            if ( j == 2 )
                return T( 0.f );
            //from course http://www.colorado.edu/engineering/CAS/courses.d/AFEM.d/AFEM.Ch11.d/AFEM.Ch11.pdf
            T res( verts[elem_type][vert_i][j] );
            for ( int jj = 0; jj < 2; ++jj )
                if ( jj != j )
                    res *= ( T( 1.f ) + verts[elem_type][vert_i][jj] * ref[jj] );
            return res / T( 4.f );
        }
        else if ( elem_type == 1 )
        {
            // LINE2: dN/dxi = -1/2, +1/2
            if ( j != 0 )
                return T( 0.f );
            return ( vert_i == 0 ? T( -0.5 ) : T( 0.5 ) ); //TODO else ERROR
        }
        else if ( elem_type == 8 )
        {
            // LINE3: dN/dxi at xi = -1, +1, middle
            if ( j != 0 )
                return T( 0.f );
            if ( vert_i == 0 )
                return ref[0] - T( 0.5 );
            else if ( vert_i == 1 )
                return ref[0] + T( 0.5 );
            else if ( vert_i == 2 )
                return T( -2.f ) * ref[0]; //TODO else ERROR
        }
        else if ( elem_type == 4 )
        {
            if ( vert_i == 0 )
                return T( -1.f );
            else
                return ( vert_i - 1 == j ? T( 1.f ) : T( 0.f ) );
            //TODO check whether vert_i < 4, otherwise ERROR (use assert, because it's logic_error)
        }
        else if ( elem_type == 5 )
        {
            //from course http://www.colorado.edu/engineering/CAS/courses.d/AFEM.d/AFEM.Ch11.d/AFEM.Ch11.pdf
            T res( verts[elem_type][vert_i][j] );
            for ( int jj = 0; jj < 3; ++jj )
                if ( jj != j )
                    res *= ( T( 1.f ) + verts[elem_type][vert_i][jj] * ref[jj] );
            return res / T( 8.f );
        }
        else if ( elem_type == 6 )
        {
            if ( j == 2 )
            {
                T tri_res;
                if ( ( vert_i == 0 ) || ( vert_i == 3 ) )
                    tri_res = ( T( 1.f ) - ref[0] - ref[1] );
                else if ( ( vert_i == 1 ) || ( vert_i == 4 ) )
                    tri_res = ref[0];
                else if ( ( vert_i == 2 ) || ( vert_i == 5 ) )
                    tri_res = ref[1];
                //TODO error else
                return tri_res * verts[elem_type][vert_i][2] / T( 2.f );
            }
            T lin_res;
            lin_res = ( T( 1.f ) + verts[elem_type][vert_i][2] * ref[2] ) / T( 2.f );
            if ( vert_i % 3 == 0 )
                return lin_res * T( -1.f );
            else
                return lin_res * ( vert_i % 3 - 1 == j ? T( 1.f ) : T( 0.f ) );
        }
        else if ( ( elem_type == 9 ) || ( elem_type == 11 ) )
        {
            int space_dim      = ( elem_type == 11 ? 3 : 2 );
            int prim_verts_num = ( elem_type == 11 ? 4 : 3 );
            if ( vert_i < prim_verts_num )
                return ( T( 4.f ) * p2_lambda( vert_i, ref, space_dim ) - T( 1.f ) ) *
                       p2_lambda_der( vert_i, j, space_dim );
            int a, b;
            p2_edge_prim_verts( elem_type, vert_i - prim_verts_num, a, b );
            return T( 4.f ) * ( p2_lambda_der( a, j, space_dim ) * p2_lambda( b, ref, space_dim ) +
                                p2_lambda( a, ref, space_dim ) * p2_lambda_der( b, j, space_dim ) );
        }
        else
        {
            //TODO others
        }
    }
    //TODO we use pointer to vec   here which is unaccaptable for __device__ code
    //for element types embedded one or more dimensions lower this is not Jacobian determinant,
    //but the measure (surface metric for 2d types, tangent norm for 1d types) used in integrals
    __DEVICE_TAG__ T ref_to_phys_jacob_det( int elem_type, const vec *vertexes, const vec &ref ) const
    {
        if ( is_3d( elem_type ) )
        {
            //NOTE det() returns SIGNED determinant (no fabs) - sign parity with affine path matters
            scfd::static_mat::mat<T, 3, 3> J;
            for ( int i = 0; i < 3; ++i )
                for ( int j = 0; j < 3; ++j )
                {
                    J( i, j ) = T( 0.f );
                    for ( int vert_i = 0; vert_i < get_verts_n( elem_type ); ++vert_i )
                    {
                        //TODO check order of i and j
                        J( i, j ) += vertexes[vert_i][i] * shape_func_der( elem_type, vert_i, ref, j );
                    }
                }
            return scfd::static_mat::det( J );
        }
        else if ( is_2d( elem_type ) )
        {
            vec r_u = elem_tangent( elem_type, vertexes, ref, 0 );
            vec r_v = elem_tangent( elem_type, vertexes, ref, 1 );
            T E = scalar_prod( r_u, r_u ), G = scalar_prod( r_v, r_v ), F = scalar_prod( r_u, r_v );
            return sqrt( E * G - F * F );
        }
        else
        {
            //1d types (line family): length measure - tangent norm
            vec r_u = elem_tangent( elem_type, vertexes, ref, 0 );
            return sqrt( scalar_prod( r_u, r_u ) );
        }
    }
    /// j-th component (j = 0..Dim-1) of the tangent of the elem map r(ref) at the ref point
    /// (valid for any elem type - the tangent lives in the ambient Dim-dimensional space)
    __DEVICE_TAG__ vec elem_tangent( int elem_type, const vec *vertexes, const vec &ref, int j ) const
    {
        vec res;
        for ( int i = 0; i < Dim; ++i )
        {
            res[i] = T( 0.f );
            for ( int vert_i = 0; vert_i < get_verts_n( elem_type ); ++vert_i )
                res[i] += vertexes[vert_i][i] * shape_func_der( elem_type, vert_i, ref, j );
        }
        return res;
    }
    /// normal in physical coordinates to the elem map of an element embedded one dimension lower
    /// than Dim (face/line); orientation follows the vertexes order (no elem center check here)
    __DEVICE_TAG__ vec embedded_elem_norm( int elem_type, const vec *vertexes, const vec &ref ) const
    {
        vec   res;
        vec   t_u = elem_tangent( elem_type, vertexes, ref, 0 );
        if constexpr ( Dim == 3 )
        {
            vec t_v = elem_tangent( elem_type, vertexes, ref, 1 );
            res     = vector_prod( t_u, t_v );
        }
        else
        {
            res[0] = t_u[1];
            res[1] = -t_u[0];
        }
        return res;
    }
    /// Single-int code relating two orderings of the SAME face PRIMARY (corner) node set:
    /// the code encodes the position of set1[0] in set2 plus the direction of the cyclic
    /// shift that carries set1 onto set2 - apply_face_nodes_perm(face_type, set1, code, res)
    /// reproduces set2 (invariant pinned by the tests). Bitwise coordinate equality (the two
    /// lists must come from the same upload source). Arrays hold the primary vertices only,
    /// sized face_max_prim_verts_n by the caller; n = get_prim_verts_n(face_type).
    /// Code sign semantics: the sign distinguishes the 2 factor classes wrt cyclic shifts in
    /// Dn - rotations (orientation-preserving, normal kept) get the non-negative codes
    /// (forward: perm = i2, positive case including the identity perm = 0), reflections
    /// (normal negate) the negative ones (perm = i2 - n). Valid for any Dn; coincidence with
    /// permutation parity is D3-specific only (a 4-cycle of quad corners is an odd
    /// permutation but orientation-preserving).
    /// No bitwise-equal node for set1[0] in set2 (or neither neighbour of it matches
    /// set1[1]): perm = numeric_limits<int>::max() (TODO error - no throw).
    __DEVICE_TAG__ void calc_face_nodes_perm( int face_type, const vec set1[face_max_prim_verts_n], const vec set2[face_max_prim_verts_n], int &perm ) const
    {
        int n = get_prim_verts_n( face_type );
        int i2 = -1;
        for ( int i = 0; i < n; ++i )
            if ( set2[i] == set1[0] )
            {
                i2 = i;
                break;
            }
        if ( i2 < 0 )
        {
            perm = std::numeric_limits<int>::max(); //TODO node set mismatch: set2 has no bitwise-equal node for set1[0]
            return;
        }
        if ( set2[( i2 + 1 ) % n] == set1[1] )
            perm = i2;
        else if ( set2[( i2 + n - 1 ) % n] == set1[1] )
            perm = i2 - n;
        else
            perm = std::numeric_limits<int>::max(); //TODO node set mismatch: no neighbour of set2[i2] matches set1[1]
    }
    /// Apply the single-int code produced by calc_face_nodes_perm to a FULL face node set
    /// (sized face_max_verts_n by the caller): corners by the cyclic shift of the code,
    /// mid-side nodes by the same orientation rule (tri6: slot n_prim + q holds the midpoint
    /// of the edge prim q -> prim q+1). Invariant: apply(face_type, set1, code, res)
    /// reproduces set2 for the code calc_face_nodes_perm produced from their primary parts.
    /// Dispatch by face_type: linear faces (line2/tri3/quad4 - all nodes are primary) and
    /// line3 (2 primaries + invariant edge midpoint); tri6 (type 9). TODO quad8 (4 corners
    /// + 4 mids) and quad9 (+ center) would follow the same procedure - out of scope for now.
    __DEVICE_TAG__ void apply_face_nodes_perm( int face_type, const vec set[face_max_verts_n], int perm, vec result[face_max_verts_n] ) const
    {
        int n_prim = get_prim_verts_n( face_type );
        int i2     = ( perm >= 0 ? perm : perm + n_prim );
        int dir    = ( perm >= 0 ? 1 : -1 );

        for ( int k = 0; k < n_prim; ++k )
        {
            int slot = ( ( i2 + dir * k ) % n_prim + n_prim ) % n_prim;
            result[slot] = set[k];
        }

        if ( face_type == 9 )
        {
            for ( int j = 0; j < 3; ++j )
            {
                int q    = ( dir > 0 ? i2 + j : i2 - j - 1 );
                int slot = n_prim + ( ( q % 3 + 3 ) % 3 );
                result[slot] = set[n_prim + j];
            }
        }
        else if ( face_type == 8 )
        {
            /// single edge midpoint - orientation-invariant, keeps its slot
            result[2] = set[2];
        }
    }
    //TODO see shape_func comment and ref_to_phys_jacob_det comment
    //NOTE for plananr elements 3rd component in reference coordinates is simply ignored
    __DEVICE_TAG__ void ref_to_phys( int elem_type, const vec *vertexes, const vec &ref, vec &res ) const
    {
        if ( elem_type == 2 )
        {
            for ( int j = 0; j < 3; ++j )
            {
                res[j] = vertexes[0][j] * shape_func( elem_type, 0, ref ) +
                         vertexes[1][j] * shape_func( elem_type, 1, ref ) +
                         vertexes[2][j] * shape_func( elem_type, 2, ref );
            }
        }
        else if ( elem_type == 3 )
        {
            for ( int j = 0; j < 3; ++j )
            {
                res[j] = vertexes[0][j] * shape_func( elem_type, 0, ref ) +
                         vertexes[1][j] * shape_func( elem_type, 1, ref ) +
                         vertexes[2][j] * shape_func( elem_type, 2, ref ) +
                         vertexes[3][j] * shape_func( elem_type, 3, ref );
            }
        }
        else if ( elem_type == 4 )
        {
            for ( int j = 0; j < 3; ++j )
            {
                res[j] = vertexes[0][j] * shape_func( elem_type, 0, ref ) +
                         vertexes[1][j] * shape_func( elem_type, 1, ref ) +
                         vertexes[2][j] * shape_func( elem_type, 2, ref ) +
                         vertexes[3][j] * shape_func( elem_type, 3, ref );
            }
        }
        else if ( elem_type == 5 )
        {
            for ( int j = 0; j < 3; ++j )
            {
                res[j] = vertexes[0][j] * shape_func( elem_type, 0, ref ) +
                         vertexes[1][j] * shape_func( elem_type, 1, ref ) +
                         vertexes[2][j] * shape_func( elem_type, 2, ref ) +
                         vertexes[3][j] * shape_func( elem_type, 3, ref ) +
                         vertexes[4][j] * shape_func( elem_type, 4, ref ) +
                         vertexes[5][j] * shape_func( elem_type, 5, ref ) +
                         vertexes[6][j] * shape_func( elem_type, 6, ref ) +
                         vertexes[7][j] * shape_func( elem_type, 7, ref );
            }
        }
        else if ( elem_type == 6 )
        {
            for ( int j = 0; j < 3; ++j )
            {
                res[j] = vertexes[0][j] * shape_func( elem_type, 0, ref ) +
                         vertexes[1][j] * shape_func( elem_type, 1, ref ) +
                         vertexes[2][j] * shape_func( elem_type, 2, ref ) +
                         vertexes[3][j] * shape_func( elem_type, 3, ref ) +
                         vertexes[4][j] * shape_func( elem_type, 4, ref ) +
                         vertexes[5][j] * shape_func( elem_type, 5, ref );
            }
        }
        else if ( elem_type == 9 )
        {
            for ( int j = 0; j < 3; ++j )
            {
                res[j] = vertexes[0][j] * shape_func( elem_type, 0, ref ) +
                         vertexes[1][j] * shape_func( elem_type, 1, ref ) +
                         vertexes[2][j] * shape_func( elem_type, 2, ref ) +
                         vertexes[3][j] * shape_func( elem_type, 3, ref ) +
                         vertexes[4][j] * shape_func( elem_type, 4, ref ) +
                         vertexes[5][j] * shape_func( elem_type, 5, ref );
            }
        }
        else if ( elem_type == 1 )
        {
            for ( int j = 0; j < 3; ++j )
            {
                res[j] = vertexes[0][j] * shape_func( elem_type, 0, ref ) +
                         vertexes[1][j] * shape_func( elem_type, 1, ref );
            }
        }
        else if ( elem_type == 8 )
        {
            for ( int j = 0; j < 3; ++j )
            {
                res[j] = vertexes[0][j] * shape_func( elem_type, 0, ref ) +
                         vertexes[1][j] * shape_func( elem_type, 1, ref ) +
                         vertexes[2][j] * shape_func( elem_type, 2, ref );
            }
        }
        else if ( elem_type == 11 )
        {
            for ( int j = 0; j < 3; ++j )
            {
                res[j] = vertexes[0][j] * shape_func( elem_type, 0, ref ) +
                         vertexes[1][j] * shape_func( elem_type, 1, ref ) +
                         vertexes[2][j] * shape_func( elem_type, 2, ref ) +
                         vertexes[3][j] * shape_func( elem_type, 3, ref ) +
                         vertexes[4][j] * shape_func( elem_type, 4, ref ) +
                         vertexes[5][j] * shape_func( elem_type, 5, ref ) +
                         vertexes[6][j] * shape_func( elem_type, 6, ref ) +
                         vertexes[7][j] * shape_func( elem_type, 7, ref ) +
                         vertexes[8][j] * shape_func( elem_type, 8, ref ) +
                         vertexes[9][j] * shape_func( elem_type, 9, ref );
            }
        }
        else
        {
            //TODO
        }
    }

    gmsh_mesh_elem_reference()
    {
        faces_n[1]  = 0;
        faces_n[2]  = 3;
        faces_n[3]  = 4;
        faces_n[4]  = 4;
        faces_n[5]  = 6;
        faces_n[6]  = 5;
        faces_n[7]  = 5;
        faces_n[8]  = 0;
        //NOTE for planar elements faces are their edges (same convention as for type 2 above)
        faces_n[9]  = 3;
        faces_n[11] = 4;

        prim_verts_n[1]  = verts_n[1]  = 2;
        prim_verts_n[2]  = verts_n[2]  = 3;
        prim_verts_n[3]  = verts_n[3]  = 4;
        prim_verts_n[4]  = verts_n[4]  = 4;
        prim_verts_n[5]  = verts_n[5]  = 8;
        prim_verts_n[6]  = verts_n[6]  = 6;
        prim_verts_n[7]  = verts_n[7]  = 5;
        prim_verts_n[8]  = 2;
        verts_n[8]       = 3;
        prim_verts_n[9]  = 3;
        verts_n[9]       = 6;
        prim_verts_n[11] = 4;
        verts_n[11]      = 10;

        //NOTE reference vertexes coordinates are taken
        //from gmsh source files, i.e. Geo/MTetrahedron.h, Geo/MHexahedron.h, etc (getNode method)

        //triangle vertexes
        prim_verts[2][0] = verts[2][0] = vec( 0., 0., 0. );
        prim_verts[2][1] = verts[2][1] = vec( 1., 0., 0. );
        prim_verts[2][2] = verts[2][2] = vec( 0., 1., 0. );
        //quadrangle vertexes
        prim_verts[3][0] = verts[3][0] = vec( -1., -1., 0. );
        prim_verts[3][1] = verts[3][1] = vec( 1., -1., 0. );
        prim_verts[3][2] = verts[3][2] = vec( 1., 1., 0. );
        prim_verts[3][3] = verts[3][3] = vec( -1., 1., 0. );
        //tetrahedron vertexes
        prim_verts[4][0] = verts[4][0] = vec( 0., 0., 0. );
        prim_verts[4][1] = verts[4][1] = vec( 1., 0., 0. );
        prim_verts[4][2] = verts[4][2] = vec( 0., 1., 0. );
        prim_verts[4][3] = verts[4][3] = vec( 0., 0., 1. );
        //hexahedron vertexes
        prim_verts[5][0] = verts[5][0] = vec( -1., -1., -1. );
        prim_verts[5][1] = verts[5][1] = vec( 1., -1., -1. );
        prim_verts[5][2] = verts[5][2] = vec( 1., 1., -1. );
        prim_verts[5][3] = verts[5][3] = vec( -1., 1., -1. );
        prim_verts[5][4] = verts[5][4] = vec( -1., -1., 1. );
        prim_verts[5][5] = verts[5][5] = vec( 1., -1., 1. );
        prim_verts[5][6] = verts[5][6] = vec( 1., 1., 1. );
        prim_verts[5][7] = verts[5][7] = vec( -1., 1., 1. );
        //prism vertexes
        prim_verts[6][0] = verts[6][0] = vec( 0., 0., -1. );
        prim_verts[6][1] = verts[6][1] = vec( 1., 0., -1. );
        prim_verts[6][2] = verts[6][2] = vec( 0., 1., -1. );
        prim_verts[6][3] = verts[6][3] = vec( 0., 0., 1. );
        prim_verts[6][4] = verts[6][4] = vec( 1., 0., 1. );
        prim_verts[6][5] = verts[6][5] = vec( 0., 1., 1. );
        //2-node line vertexes
        prim_verts[1][0] = verts[1][0] = vec( -1., 0., 0. );
        prim_verts[1][1] = verts[1][1] = vec( 1., 0., 0. );
        //3-node line vertexes (gmsh MLine3, mid node is on the edge)
        prim_verts[8][0] = verts[8][0] = vec( -1., 0., 0. );
        prim_verts[8][1] = verts[8][1] = vec( 1., 0., 0. );
        verts[8][2] = vec( 0., 0., 0. );
        //6-node triangle vertexes (gmsh MTriangle6, mid-edge node numbering follows edges_tri {01,12,20})
        prim_verts[9][0] = verts[9][0] = vec( 0., 0., 0. );
        prim_verts[9][1] = verts[9][1] = vec( 1., 0., 0. );
        prim_verts[9][2] = verts[9][2] = vec( 0., 1., 0. );
        verts[9][3] = vec( .5, 0., 0. );
        verts[9][4] = vec( .5, .5, 0. );
        verts[9][5] = vec( 0., .5, 0. );
        //10-node tetrahedron vertexes (gmsh MTetrahedron10, mid-edge node numbering follows edges_tetra {01,12,20,30,32,31})
        prim_verts[11][0] = verts[11][0] = vec( 0., 0., 0. );
        prim_verts[11][1] = verts[11][1] = vec( 1., 0., 0. );
        prim_verts[11][2] = verts[11][2] = vec( 0., 1., 0. );
        prim_verts[11][3] = verts[11][3] = vec( 0., 0., 1. );
        verts[11][4] = vec( .5, 0., 0. );
        verts[11][5] = vec( .5, .5, 0. );
        verts[11][6] = vec( 0., .5, 0. );
        verts[11][7] = vec( 0., 0., .5 );
        verts[11][8] = vec( 0., .5, .5 );
        verts[11][9] = vec( .5, 0., .5 );
        //TODO other types

        //faces types
        face_elem_type[4][0] = 2;
        face_elem_type[4][1] = 2;
        face_elem_type[4][2] = 2;
        face_elem_type[4][3] = 2;
        face_elem_type[5][0] = 3;
        face_elem_type[5][1] = 3;
        face_elem_type[5][2] = 3;
        face_elem_type[5][3] = 3;
        face_elem_type[5][4] = 3;
        face_elem_type[5][5] = 3;
        face_elem_type[6][0] = 2;
        face_elem_type[6][1] = 2;
        face_elem_type[6][2] = 3;
        face_elem_type[6][3] = 3;
        face_elem_type[6][4] = 3;
        face_elem_type[7][0] = 2;
        face_elem_type[7][1] = 2;
        face_elem_type[7][2] = 2;
        face_elem_type[7][3] = 2;
        face_elem_type[7][4] = 3;
        //triangle edges are 2-node lines
        face_elem_type[2][0] = 1;
        face_elem_type[2][1] = 1;
        face_elem_type[2][2] = 1;
        //6-node triangle edges are 3-node lines
        face_elem_type[9][0] = 8;
        face_elem_type[9][1] = 8;
        face_elem_type[9][2] = 8;
        //10-node tetrahedron faces are 6-node triangles
        face_elem_type[11][0] = 9;
        face_elem_type[11][1] = 9;
        face_elem_type[11][2] = 9;
        face_elem_type[11][3] = 9;
        //TODO other types

        //NOTE faces enumeration and vertexes enumeration inside faces is taken
        //from gmsh source files, i.e. Geo/MTetrahedron.h (static int faces_tetra),
        //Geo/MHexahedron.h (static int faces_hexa), etc.
        //TODO 6 (prism)
        //faces verts numbers
        face_prim_verts_n[4][0] = face_verts_n[4][0] = 3;
        face_prim_verts_n[4][1] = face_verts_n[4][1] = 3;
        face_prim_verts_n[4][2] = face_verts_n[4][2] = 3;
        face_prim_verts_n[4][3] = face_verts_n[4][3] = 3;
        face_prim_verts_n[5][0] = face_verts_n[5][0] = 4;
        face_prim_verts_n[5][1] = face_verts_n[5][1] = 4;
        face_prim_verts_n[5][2] = face_verts_n[5][2] = 4;
        face_prim_verts_n[5][3] = face_verts_n[5][3] = 4;
        face_prim_verts_n[5][4] = face_verts_n[5][4] = 4;
        face_prim_verts_n[5][5] = face_verts_n[5][5] = 4;
        face_prim_verts_n[6][0] = face_verts_n[6][0] = 3;
        face_prim_verts_n[6][1] = face_verts_n[6][1] = 3;
        face_prim_verts_n[6][2] = face_verts_n[6][2] = 4;
        face_prim_verts_n[6][3] = face_verts_n[6][3] = 4;
        face_prim_verts_n[6][4] = face_verts_n[6][4] = 4;
        face_prim_verts_n[7][0] = face_verts_n[7][0] = 3;
        face_prim_verts_n[7][1] = face_verts_n[7][1] = 3;
        face_prim_verts_n[7][2] = face_verts_n[7][2] = 3;
        face_prim_verts_n[7][3] = face_verts_n[7][3] = 3;
        face_prim_verts_n[7][4] = face_verts_n[7][4] = 4;
        //triangle edges (2-node lines)
        face_prim_verts_n[2][0] = face_verts_n[2][0] = 2;
        face_prim_verts_n[2][1] = face_verts_n[2][1] = 2;
        face_prim_verts_n[2][2] = face_verts_n[2][2] = 2;
        //6-node triangle edges (3-node lines, faces-as-edges convention)
        face_prim_verts_n[9][0] = 2; face_verts_n[9][0] = 3;
        face_prim_verts_n[9][1] = 2; face_verts_n[9][1] = 3;
        face_prim_verts_n[9][2] = 2; face_verts_n[9][2] = 3;
        //10-node tetrahedron faces (6-node triangles)
        face_prim_verts_n[11][0] = 3; face_verts_n[11][0] = 6;
        face_prim_verts_n[11][1] = 3; face_verts_n[11][1] = 6;
        face_prim_verts_n[11][2] = 3; face_verts_n[11][2] = 6;
        face_prim_verts_n[11][3] = 3; face_verts_n[11][3] = 6;
        /*face_verts_n[6][0] = 4;
        face_verts_n[6][1] = 4;
        face_verts_n[6][2] = 4;
        face_verts_n[6][3] = 4;
        face_verts_n[6][4] = 4;*/

        //tetrahedron faces verts (gmsh MTetrahedron faces_tetra {{0,2,1},{0,1,3},{0,3,2},{3,1,2}})
        face_prim_verts[4][0][0] = face_verts[4][0][0] = 0;
        face_prim_verts[4][0][1] = face_verts[4][0][1] = 2;
        face_prim_verts[4][0][2] = face_verts[4][0][2] = 1;
        face_prim_verts[4][1][0] = face_verts[4][1][0] = 0;
        face_prim_verts[4][1][1] = face_verts[4][1][1] = 1;
        face_prim_verts[4][1][2] = face_verts[4][1][2] = 3;
        face_prim_verts[4][2][0] = face_verts[4][2][0] = 0;
        face_prim_verts[4][2][1] = face_verts[4][2][1] = 3;
        face_prim_verts[4][2][2] = face_verts[4][2][2] = 2;
        face_prim_verts[4][3][0] = face_verts[4][3][0] = 3;
        face_prim_verts[4][3][1] = face_verts[4][3][1] = 1;
        face_prim_verts[4][3][2] = face_verts[4][3][2] = 2;
        //hexahedron faces verts
        face_prim_verts[5][0][0] = face_verts[5][0][0] = 0;
        face_prim_verts[5][0][1] = face_verts[5][0][1] = 3;
        face_prim_verts[5][0][2] = face_verts[5][0][2] = 2;
        face_prim_verts[5][0][3] = face_verts[5][0][3] = 1;
        face_prim_verts[5][1][0] = face_verts[5][1][0] = 0;
        face_prim_verts[5][1][1] = face_verts[5][1][1] = 1;
        face_prim_verts[5][1][2] = face_verts[5][1][2] = 5;
        face_prim_verts[5][1][3] = face_verts[5][1][3] = 4;
        face_prim_verts[5][2][0] = face_verts[5][2][0] = 0;
        face_prim_verts[5][2][1] = face_verts[5][2][1] = 4;
        face_prim_verts[5][2][2] = face_verts[5][2][2] = 7;
        face_prim_verts[5][2][3] = face_verts[5][2][3] = 3;
        face_prim_verts[5][3][0] = face_verts[5][3][0] = 1;
        face_prim_verts[5][3][1] = face_verts[5][3][1] = 2;
        face_prim_verts[5][3][2] = face_verts[5][3][2] = 6;
        face_prim_verts[5][3][3] = face_verts[5][3][3] = 5;
        face_prim_verts[5][4][0] = face_verts[5][4][0] = 2;
        face_prim_verts[5][4][1] = face_verts[5][4][1] = 3;
        face_prim_verts[5][4][2] = face_verts[5][4][2] = 7;
        face_prim_verts[5][4][3] = face_verts[5][4][3] = 6;
        face_prim_verts[5][5][0] = face_verts[5][5][0] = 4;
        face_prim_verts[5][5][1] = face_verts[5][5][1] = 5;
        face_prim_verts[5][5][2] = face_verts[5][5][2] = 6;
        face_prim_verts[5][5][3] = face_verts[5][5][3] = 7;
        //prism faces verts
        face_prim_verts[6][0][0] = face_verts[6][0][0] = 0;
        face_prim_verts[6][0][1] = face_verts[6][0][1] = 2;
        face_prim_verts[6][0][2] = face_verts[6][0][2] = 1;
        face_prim_verts[6][1][0] = face_verts[6][1][0] = 3;
        face_prim_verts[6][1][1] = face_verts[6][1][1] = 4;
        face_prim_verts[6][1][2] = face_verts[6][1][2] = 5;
        face_prim_verts[6][2][0] = face_verts[6][2][0] = 0;
        face_prim_verts[6][2][1] = face_verts[6][2][1] = 1;
        face_prim_verts[6][2][2] = face_verts[6][2][2] = 4;
        face_prim_verts[6][2][3] = face_verts[6][2][3] = 3;
        face_prim_verts[6][3][0] = face_verts[6][3][0] = 0;
        face_prim_verts[6][3][1] = face_verts[6][3][1] = 3;
        face_prim_verts[6][3][2] = face_verts[6][3][2] = 5;
        face_prim_verts[6][3][3] = face_verts[6][3][3] = 2;
        face_prim_verts[6][4][0] = face_verts[6][4][0] = 1;
        face_prim_verts[6][4][1] = face_verts[6][4][1] = 2;
        face_prim_verts[6][4][2] = face_verts[6][4][2] = 5;
        face_prim_verts[6][4][3] = face_verts[6][4][3] = 4;
        //pyramid faces verts
        face_prim_verts[7][0][0] = face_verts[7][0][0] = 0;
        face_prim_verts[7][0][1] = face_verts[7][0][1] = 1;
        face_prim_verts[7][0][2] = face_verts[7][0][2] = 4;
        face_prim_verts[7][1][0] = face_verts[7][1][0] = 3;
        face_prim_verts[7][1][1] = face_verts[7][1][1] = 0;
        face_prim_verts[7][1][2] = face_verts[7][1][2] = 4;
        face_prim_verts[7][2][0] = face_verts[7][2][0] = 1;
        face_prim_verts[7][2][1] = face_verts[7][2][1] = 2;
        face_prim_verts[7][2][2] = face_verts[7][2][2] = 4;
        face_prim_verts[7][3][0] = face_verts[7][3][0] = 2;
        face_prim_verts[7][3][1] = face_verts[7][3][1] = 3;
        face_prim_verts[7][3][2] = face_verts[7][3][2] = 4;
        face_prim_verts[7][4][0] = face_verts[7][4][0] = 0;
        face_prim_verts[7][4][1] = face_verts[7][4][1] = 3;
        face_prim_verts[7][4][2] = face_verts[7][4][2] = 2;
        face_prim_verts[7][4][3] = face_verts[7][4][3] = 1;
        //triangle edges verts (gmsh MTriangle edges_tri {01,12,20}, 2-node lines)
        face_prim_verts[2][0][0] = face_verts[2][0][0] = 0;
        face_prim_verts[2][0][1] = face_verts[2][0][1] = 1;
        face_prim_verts[2][1][0] = face_verts[2][1][0] = 1;
        face_prim_verts[2][1][1] = face_verts[2][1][1] = 2;
        face_prim_verts[2][2][0] = face_verts[2][2][0] = 2;
        face_prim_verts[2][2][1] = face_verts[2][2][1] = 0;
        //6-node triangle edges verts (edges_tri corners + mid-edge nodes)
        face_prim_verts[9][0][0] = face_verts[9][0][0] = 0;
        face_prim_verts[9][0][1] = face_verts[9][0][1] = 1;
        face_verts[9][0][2] = 3;
        face_prim_verts[9][1][0] = face_verts[9][1][0] = 1;
        face_prim_verts[9][1][1] = face_verts[9][1][1] = 2;
        face_verts[9][1][2] = 4;
        face_prim_verts[9][2][0] = face_verts[9][2][0] = 2;
        face_prim_verts[9][2][1] = face_verts[9][2][1] = 0;
        face_verts[9][2][2] = 5;
        //10-node tetrahedron faces verts
        //(faces_tetra corners + MTetrahedron10::getFaceVertices mid-edge nodes per face edge)
        face_prim_verts[11][0][0] = face_verts[11][0][0] = 0;
        face_prim_verts[11][0][1] = face_verts[11][0][1] = 2;
        face_prim_verts[11][0][2] = face_verts[11][0][2] = 1;
        face_verts[11][0][3] = 6;
        face_verts[11][0][4] = 5;
        face_verts[11][0][5] = 4;
        face_prim_verts[11][1][0] = face_verts[11][1][0] = 0;
        face_prim_verts[11][1][1] = face_verts[11][1][1] = 1;
        face_prim_verts[11][1][2] = face_verts[11][1][2] = 3;
        face_verts[11][1][3] = 4;
        face_verts[11][1][4] = 9;
        face_verts[11][1][5] = 7;
        face_prim_verts[11][2][0] = face_verts[11][2][0] = 0;
        face_prim_verts[11][2][1] = face_verts[11][2][1] = 3;
        face_prim_verts[11][2][2] = face_verts[11][2][2] = 2;
        face_verts[11][2][3] = 7;
        face_verts[11][2][4] = 8;
        face_verts[11][2][5] = 6;
        face_prim_verts[11][3][0] = face_verts[11][3][0] = 3;
        face_prim_verts[11][3][1] = face_verts[11][3][1] = 1;
        face_prim_verts[11][3][2] = face_verts[11][3][2] = 2;
        face_verts[11][3][3] = 9;
        face_verts[11][3][4] = 5;
        face_verts[11][3][5] = 8;
        //TODO other types (quad family second order: 10, 16 edge/face tables)
    }
};

} /// namespace mesh
} /// namespace nmfd

#endif
