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

#ifndef __NMFD_CUBATURE_REFERENCE_H__
#define __NMFD_CUBATURE_REFERENCE_H__

//TODO mesh/device_tag.h is temporal

#include <cmath>
#include <stdexcept>
#include <scfd/utils/device_tag.h>
#include <scfd/static_vec/vec.h>
#include <nmfd/mesh/gmsh_mesh_elem_reference.h> /// get_gmsh_primary_elem_type

//NOTE element types and local coordinate systems are synced with t_mesh_elem_reference_tml.h (and, accordingly, with gmsh)

//TODO we must use some macros for definition of the 'most complex' element type, that is supported (i.e., tetrahedra, 3prism or hexahedron)
//TODO decide what fp type we use to initialize quadrature points and weights; i prefer to use double initially and then cast them to actuall type T (like float)
//TODO it would be useful also to have cubature structure for given element and given order (see for example some TODO's in t_DG_tml constructor)

//TODO it must be 8 if we need pyramids! for now we just don't need em.
#define NMFD_MESH_CUBATURE_REFERENCE_ELEM_TYPES_N 7

namespace nmfd
{
namespace mesh
{

template <int max_order>
struct cubature_reference_max_pnts_n
{
};

template <int max_order>
struct face_cubature_reference_max_pnts_n
{
};

//ISSUE am i sure that product of nth order rules gives nth order rule in corresponding dimension?

template <>
struct cubature_reference_max_pnts_n<0>
{
    //static const int value = 1;   //for tetrahedron
    //static const int value = 1;     //for prism
    static const int value = 1; //for hexahedron
};

template <>
struct cubature_reference_max_pnts_n<1>
{
    //static const int value = 1;   //for tetrahedron
    //static const int value = 1;     //for prism
    static const int value = 1; //for hexahedron
};

template <>
struct cubature_reference_max_pnts_n<2>
{
    //static const int value = 4;   //for tetrahedron
    //static const int value = 6;   //for prism
    static const int value = 8; //for hexahedron (product of 1d 3dr order rules)
};

template <>
struct cubature_reference_max_pnts_n<3>
{
    //static const int value = 5;   //for tetrahedron
    //static const int value = 8;   //for prism
    static const int value = 8; //for hexahedron (product of 1d 3dr order rules)
};

/*template<>
struct cubature_reference_max_pnts_n<4>
{
        static const int value = 10;
};*/
template <>
struct cubature_reference_max_pnts_n<4>
{
    //static const int value = 14;  //for tetrahedron
    static const int value = 18; //for prism
    //static const int value = 14;  //for hexahedron (HEXAHEDRON(5) from getfem++)
    //static const int value = 27;
};

template <>
struct cubature_reference_max_pnts_n<5>
{
    //static const int value = 14;  //for tetrahedron
    static const int value = 21; //for prism
    //static const int value = 14;  //for hexahedron (HEXAHEDRON(5) from getfem++)
    //static const int value = 27;
};

template <>
struct cubature_reference_max_pnts_n<6>
{
    //static const int value = 15;  //for tetrahedron
    static const int value = 58; //for hexahedron (HEXAHEDRON(9) from getfem++)
};

/// runtime version of cubature_reference_max_pnts_n structure
__DEVICE_TAG__ int get_cubature_reference_max_pnts_n( int max_order )
{
    switch ( max_order )
    {
    case 0:
        return cubature_reference_max_pnts_n<0>::value;
    case 1:
        return cubature_reference_max_pnts_n<1>::value;
    case 2:
        return cubature_reference_max_pnts_n<2>::value;
    case 3:
        return cubature_reference_max_pnts_n<3>::value;
    case 4:
        return cubature_reference_max_pnts_n<4>::value;
    case 5:
        return cubature_reference_max_pnts_n<5>::value;
    case 6:
        return cubature_reference_max_pnts_n<6>::value;
    default:
        return -1;
        /// TODO error
    }
}

template <>
struct face_cubature_reference_max_pnts_n<0>
{
    //static const int value = 1;   //for triangle
    static const int value = 1; //for quadrangle
};

template <>
struct face_cubature_reference_max_pnts_n<1>
{
    //static const int value = 1;   //for triangle
    static const int value = 1; //for quadrangle
};

template <>
struct face_cubature_reference_max_pnts_n<2>
{
    //static const int value = 3;   //for triangle
    static const int value = 4; //for quadrangle
};

template <>
struct face_cubature_reference_max_pnts_n<3>
{
    //static const int value = 4;   //for triangle
    static const int value = 4; //for quadrangle
};

template <>
struct face_cubature_reference_max_pnts_n<4>
{
    //static const int value = 6;   //for triangle
    static const int value = 9; //for quadrangle
};

template <>
struct face_cubature_reference_max_pnts_n<5>
{
    //static const int value = 7;   //for triangle
    static const int value = 9; //for quadrangle
};

template <>
struct face_cubature_reference_max_pnts_n<6>
{
    //static const int value = 12;  //for triangle
    static const int value = 16; //for quadrangle (4x4 product of 4th order Gauss rules)
};

/// runtime version of face_cubature_reference_max_pnts_n structure
__DEVICE_TAG__ int get_face_cubature_reference_max_pnts_n( int max_order )
{
    switch ( max_order )
    {
    case 0:
        return face_cubature_reference_max_pnts_n<0>::value;
    case 1:
        return face_cubature_reference_max_pnts_n<1>::value;
    case 2:
        return face_cubature_reference_max_pnts_n<2>::value;
    case 3:
        return face_cubature_reference_max_pnts_n<3>::value;
    case 4:
        return face_cubature_reference_max_pnts_n<4>::value;
    case 5:
        return face_cubature_reference_max_pnts_n<5>::value;
    case 6:
        return face_cubature_reference_max_pnts_n<6>::value;
    default:
        return -1;
        /// TODO error
    }
}

template <int max_order, class T, int Dim>
struct elem_cubature_reference
{
    //NOTE pretending vec_t has the same dimension as solver/mesh dims for now
    typedef scfd::static_vec::vec<T, Dim> vec_t;

    static const int max_pnts_n = cubature_reference_max_pnts_n<max_order>::value;

    //ISSUE add elem_type field?

    unsigned char pnts_n[max_order + 1];
    T             weights[max_order + 1][max_pnts_n];
    vec_t         pnts[max_order + 1][max_pnts_n];

    __DEVICE_TAG__ unsigned char get_pnts_n( unsigned char order ) const
    {
        return pnts_n[order];
    }
    __DEVICE_TAG__ T get_weight( unsigned char order, unsigned char pnt_i ) const
    {
        return weights[order][pnt_i];
    }
    //several interfaces to get cubature points coordinates
    __DEVICE_TAG__ const vec_t &get_pnt( unsigned char order, unsigned char pnt_i ) const
    {
        return pnts[order][pnt_i];
    }
    __DEVICE_TAG__ void get_pnt( unsigned char order, unsigned char pnt_i, vec_t &res ) const
    {
        res = pnts[order][pnt_i];
    }
    __DEVICE_TAG__ T get_pnt( unsigned char order, unsigned char pnt_i, unsigned char j ) const
    {
        return pnts[order][pnt_i][j];
    }

    void __init_line()
    {
        //1d cubature on [-1, 1]; zero unused reference components for all orders and points
        //NOTE cubature table contains all elem types up to Dim dimensions (lines too for Dim >= 2)
        for ( int order = 0; order <= max_order; ++order )
            for ( int pnt_i = 0; pnt_i < max_pnts_n; ++pnt_i )
                for ( int j = 1; j < Dim; ++j )
                    pnts[order][pnt_i][j] = T( 0.f );

        //orders 0, 1 - single point at 0 (midpoint rule)
        pnts_n[0] = 1;
        weights[0][0] = T( 2.f );
        pnts[0][0][0] = T( 0.f );
        pnts_n[1] = 1;
        weights[1][0] = T( 2.f );
        pnts[1][0][0] = T( 0.f );
        if ( max_order == 1 )
            return;
        if ( max_order > 6 )
            throw std::runtime_error( "elem_cubature_reference::__init_line : not supported order" );
        //orders 2, 3 - 2-point Gauss rule (exact through cubic)
        const T x_gauss_2 = sqrt( T( 1.f ) / T( 3.f ) );
        for ( int order = 2; order <= max_order && order <= 3; ++order )
        {
            pnts_n[order]     = 2;
            weights[order][0] = T( 1.f );
            weights[order][1] = T( 1.f );
            pnts[order][0][0] = -x_gauss_2;
            pnts[order][1][0] = x_gauss_2;
        }
        if ( max_order == 2 )
            return;
        //orders 4, 5 - 3-point Gauss rule (exact through quintic)
        const T x_gauss_3 = sqrt( T( 3.f ) / T( 5.f ) );
        for ( int order = 4; order <= max_order && order <= 5; ++order )
        {
            pnts_n[order]     = 3;
            weights[order][0] = T( 5.f ) / T( 9.f );
            weights[order][1] = T( 8.f ) / T( 9.f );
            weights[order][2] = T( 5.f ) / T( 9.f );
            pnts[order][0][0] = -x_gauss_3;
            pnts[order][1][0] = T( 0.f );
            pnts[order][2][0] = x_gauss_3;
        }
        if ( max_order < 6 )
            return;
        //order 6 - 4-point Gauss rule (exact through septic)
        //NOTE emitted by the generation pipeline copied to nmfd/mesh/detail/:
        //emit_cpp_rules.py (source: analytic 4-pt Gauss); emitted reference: cpp_order6_blocks.txt
        const T x_gauss_4a = T( 0.86113631159405257522 );
        const T x_gauss_4b = T( 0.33998104358485626480 );
        const T w_gauss_4a = T( 0.34785484513745385737 );
        const T w_gauss_4b = T( 0.65214515486254614263 );
        pnts_n[6] = 4;
        weights[6][0] = w_gauss_4a;
        weights[6][1] = w_gauss_4b;
        weights[6][2] = w_gauss_4b;
        weights[6][3] = w_gauss_4a;
        pnts[6][0][0] = -x_gauss_4a;
        pnts[6][1][0] = -x_gauss_4b;
        pnts[6][2][0] = x_gauss_4b;
        pnts[6][3][0] = x_gauss_4a;
    }
    void __init_triangle()
    {
        //all W_XX are normalized to one but area of reference triangle is 0.5, so i simply multiply them on 0.5
        T ref_area( 0.5f );

        T W_0[1] = { 1.0 };
        T X_0[1] = { 1.0 / 3.0 };
        T Y_0[1] = { 1.0 / 3.0 };

        pnts_n[0] = 1;
        for ( int pnt_i = 0; pnt_i < 1; pnt_i++ )
        {
            weights[0][pnt_i] = W_0[pnt_i] * ref_area;
            pnts[0][pnt_i][0] = X_0[pnt_i];
            pnts[0][pnt_i][1] = Y_0[pnt_i];
            pnts[0][pnt_i][2] = T( 0.f );
        };

        pnts_n[1] = 1;
        for ( int pnt_i = 0; pnt_i < 1; pnt_i++ )
        {
            weights[1][pnt_i] = W_0[pnt_i] * ref_area;
            pnts[1][pnt_i][0] = X_0[pnt_i];
            pnts[1][pnt_i][1] = Y_0[pnt_i];
            pnts[1][pnt_i][2] = T( 0.f );
        };
        if ( max_order == 1 )
            return;

        T W_1[3]  = { 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0 };
        T X_1[3]  = { 1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0 };
        T Y_1[3]  = { 1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0 };
        pnts_n[2] = 3;
        for ( int pnt_i = 0; pnt_i < 3; pnt_i++ )
        {
            weights[2][pnt_i] = W_1[pnt_i] * ref_area;
            pnts[2][pnt_i][0] = X_1[pnt_i];
            pnts[2][pnt_i][1] = Y_1[pnt_i];
            pnts[2][pnt_i][2] = T( 0.f );
        };
        if ( max_order == 2 )
            return;

        T W_2[4]  = { -27. / 48., 25. / 48., 25. / 48., 25. / 48. };
        T X_2[4]  = { 1.0 / 3.0, 1.0 / 5.0, 1.0 / 5.0, 3.0 / 5.0 };
        T Y_2[4]  = { 1.0 / 3.0, 3.0 / 5.0, 1.0 / 5.0, 1.0 / 5.0 };
        pnts_n[3] = 4;
        for ( int pnt_i = 0; pnt_i < 4; pnt_i++ )
        {
            weights[3][pnt_i] = W_2[pnt_i] * ref_area;
            pnts[3][pnt_i][0] = X_2[pnt_i];
            pnts[3][pnt_i][1] = Y_2[pnt_i];
            pnts[3][pnt_i][2] = T( 0.f );
        };
        if ( max_order == 3 )
            return;

        T W_3[6]  = { 0.22338158967801, 0.22338158967801, 0.22338158967801,
                      0.10995174365532, 0.10995174365532, 0.10995174365532 };
        T X_3[6]  = { 0.44594849091597, 0.44594849091597, 0.10810301816807,
                      0.09157621350977, 0.09157621350977, 0.81684757298046 };
        T Y_3[6]  = { 0.44594849091597, 0.10810301816807, 0.44594849091597,
                      0.09157621350977, 0.81684757298046, 0.09157621350977 };
        pnts_n[4] = 6;
        for ( int pnt_i = 0; pnt_i < 6; pnt_i++ )
        {
            weights[4][pnt_i] = W_3[pnt_i] * ref_area;
            pnts[4][pnt_i][0] = X_3[pnt_i];
            pnts[4][pnt_i][1] = Y_3[pnt_i];
            pnts[4][pnt_i][2] = T( 0.f );
        };
        if ( max_order == 4 )
            return;

        T W_4[7]  = { 0.22500000000000, 0.13239415278851, 0.13239415278851, 0.13239415278851,
                      0.12593918054483, 0.12593918054483, 0.12593918054483 };
        T X_4[7]  = { 0.33333333333333, 0.47014206410511, 0.47014206410511, 0.05971587178977,
                      0.10128650732346, 0.10128650732346, 0.79742698535309 };
        T Y_4[7]  = { 0.33333333333333, 0.47014206410511, 0.05971587178977, 0.47014206410511,
                      0.10128650732346, 0.79742698535309, 0.10128650732346 };
        pnts_n[5] = 7;
        for ( int pnt_i = 0; pnt_i < 7; pnt_i++ )
        {
            weights[5][pnt_i] = W_4[pnt_i] * ref_area;
            pnts[5][pnt_i][0] = X_4[pnt_i];
            pnts[5][pnt_i][1] = Y_4[pnt_i];
            pnts[5][pnt_i][2] = T( 0.f );
        };
        if ( max_order == 5 )
            return;

        /// NOTE from getfem++ cubature/TRIANGLE_6.IM (Encyclopaedia of Cubature
        /// Formulas), 12 points, exact through degree 6. Weights already account for
        /// the reference triangle area (sum up to 0.5), so they are used as-is here
        /// without multiplying on ref_area (as in the getfem blocks of __init_tetrahedron)
        /// NOTE emitted by the generation pipeline copied to nmfd/mesh/detail/:
        /// emit_cpp_rules.py (source: getfem++ cubature/TRIANGLE_6.IM); emitted reference:
        /// cpp_order6_blocks.txt
        T W_5[12] = { 0.025422453185103409, 0.025422453185103409, 0.025422453185103409,
                      0.058393137863189684, 0.058393137863189684, 0.058393137863189684,
                      0.041425537809186785, 0.041425537809186785, 0.041425537809186785,
                      0.041425537809186785, 0.041425537809186785, 0.041425537809186785 };
        T X_5[12] = { 0.063089014491502227, 0.063089014491502227, 0.87382197101699555,
                      0.24928674517091043, 0.24928674517091043, 0.50142650965817914,
                      0.053145049844816945, 0.053145049844816945, 0.31035245103378439,
                      0.31035245103378439, 0.63650249912139867, 0.63650249912139867 };
        T Y_5[12] = { 0.063089014491502227, 0.87382197101699555, 0.063089014491502227,
                      0.24928674517091043, 0.50142650965817914, 0.24928674517091043,
                      0.31035245103378439, 0.63650249912139867, 0.053145049844816945,
                      0.63650249912139867, 0.053145049844816945, 0.31035245103378439 };
        pnts_n[6] = 12;
        for ( int pnt_i = 0; pnt_i < 12; pnt_i++ )
        {
            weights[6][pnt_i] = W_5[pnt_i];
            pnts[6][pnt_i][0] = X_5[pnt_i];
            pnts[6][pnt_i][1] = Y_5[pnt_i];
            pnts[6][pnt_i][2] = T( 0.f );
        };
        if ( max_order == 6 )
            return;

        throw std::runtime_error( "elem_cubature_reference::__init_triangle : not supported order" );

        //TODO
    }
    void __init_quad()
    {
        //all W_XX are normalized to one but area of reference quad is 4., so i simply multiply them on 4.
        T ref_area( 4.f );

        T W_0[1] = { 1. };
        T X_0[1] = { 0. };
        T Y_0[1] = { 0. };
        T Z_0[1] = { 0. };

        pnts_n[0] = 1;
        for ( int pnt_i = 0; pnt_i < 1; pnt_i++ )
        {
            weights[0][pnt_i] = W_0[pnt_i] * ref_area;
            pnts[0][pnt_i][0] = X_0[pnt_i];
            pnts[0][pnt_i][1] = Y_0[pnt_i];
            pnts[0][pnt_i][2] = Z_0[pnt_i];
        };

        pnts_n[1] = 1;
        for ( int pnt_i = 0; pnt_i < 1; pnt_i++ )
        {
            weights[1][pnt_i] = W_0[pnt_i] * ref_area;
            pnts[1][pnt_i][0] = X_0[pnt_i];
            pnts[1][pnt_i][1] = Y_0[pnt_i];
            pnts[1][pnt_i][2] = Z_0[pnt_i];
        };
        if ( max_order == 1 )
            return;

        //this is direct product of 2 3rd order Gauss quadratures
        T W_1[4] = { 0.25, 0.25, 0.25, 0.25 };
        T X_1[4] = { -0.5773502691896257, 0.5773502691896257, -0.5773502691896257, 0.5773502691896257 };
        T Y_1[4] = { -0.5773502691896257, -0.5773502691896257, 0.5773502691896257, 0.5773502691896257 };
        T Z_1[4] = { 0.0000000000000000, 0.0000000000000000, 0.0000000000000000, 0.0000000000000000 };

        pnts_n[2] = 4;
        for ( int pnt_i = 0; pnt_i < 4; pnt_i++ )
        {
            weights[2][pnt_i] = W_1[pnt_i] * ref_area;
            pnts[2][pnt_i][0] = X_1[pnt_i];
            pnts[2][pnt_i][1] = Y_1[pnt_i];
            pnts[2][pnt_i][2] = Z_1[pnt_i];
        };
        if ( max_order == 2 )
            return;

        pnts_n[3] = 4;
        for ( int pnt_i = 0; pnt_i < 4; pnt_i++ )
        {
            weights[3][pnt_i] = W_1[pnt_i] * ref_area;
            pnts[3][pnt_i][0] = X_1[pnt_i];
            pnts[3][pnt_i][1] = Y_1[pnt_i];
            pnts[3][pnt_i][2] = Z_1[pnt_i];
        };
        if ( max_order == 3 )
            return;

        //5/18 8/18 5/18 are coefficients for 1d quadrature
        //this is direct product of 2 5th order Gauss quadratures
        double W_2[9] = { 0.07716049382716049382716049382716, 0.12345679012345679012345679012346,
                          0.07716049382716049382716049382716, 0.12345679012345679012345679012346,
                          0.19753086419753086419753086419753, 0.12345679012345679012345679012346,
                          0.07716049382716049382716049382716, 0.12345679012345679012345679012346,
                          0.07716049382716049382716049382716 };
        double X_2[9] = { -0.77459666924148337703585307995648, 0.00000000000000000000000000000000,
                          0.77459666924148337703585307995648,  -0.77459666924148337703585307995648,
                          0.00000000000000000000000000000000,  0.77459666924148337703585307995648,
                          -0.77459666924148337703585307995648, 0.00000000000000000000000000000000,
                          0.77459666924148337703585307995648 };
        double Y_2[9] = { -0.77459666924148337703585307995648, -0.77459666924148337703585307995648,
                          -0.77459666924148337703585307995648, 0.00000000000000000000000000000000,
                          0.00000000000000000000000000000000,  0.00000000000000000000000000000000,
                          0.77459666924148337703585307995648,  0.77459666924148337703585307995648,
                          0.77459666924148337703585307995648 };
        double Z_2[9] = { 0.00000000000000000000000000000000, 0.00000000000000000000000000000000,
                          0.00000000000000000000000000000000, 0.00000000000000000000000000000000,
                          0.00000000000000000000000000000000, 0.00000000000000000000000000000000,
                          0.00000000000000000000000000000000, 0.00000000000000000000000000000000,
                          0.00000000000000000000000000000000 };

        pnts_n[4] = 9;
        for ( int pnt_i = 0; pnt_i < 9; pnt_i++ )
        {
            weights[4][pnt_i] = W_2[pnt_i] * ref_area;
            pnts[4][pnt_i][0] = X_2[pnt_i];
            pnts[4][pnt_i][1] = Y_2[pnt_i];
            pnts[4][pnt_i][2] = Z_2[pnt_i];
        };
        if ( max_order == 4 )
            return;

        pnts_n[5] = 9;
        for ( int pnt_i = 0; pnt_i < 9; pnt_i++ )
        {
            weights[5][pnt_i] = W_2[pnt_i] * ref_area;
            pnts[5][pnt_i][0] = X_2[pnt_i];
            pnts[5][pnt_i][1] = Y_2[pnt_i];
            pnts[5][pnt_i][2] = Z_2[pnt_i];
        };
        if ( max_order == 5 )
            return;

        //order 6 - direct product of 2 4th order Gauss quadratures
        //4-point Gauss nodes on [-1, 1]: +-0.86113631159405257522, +-0.33998104358485626480;
        //weights 0.34785484513745385737 (outer nodes), 0.65214515486254614263 (inner nodes);
        //halved per direction so that W_3 sums to one
        //NOTE emitted by the generation pipeline copied to nmfd/mesh/detail/:
        //emit_cpp_rules.py (source: analytic 4x4 tensor Gauss); emitted reference:
        //cpp_order6_blocks.txt
        double W_3[16] = { 0.030250748321400501, 0.056712962962962958, 0.056712962962962958,
                           0.030250748321400501, 0.056712962962962958, 0.10632332575267356,
                           0.10632332575267356, 0.056712962962962958, 0.056712962962962958,
                           0.10632332575267356, 0.10632332575267356, 0.056712962962962958,
                           0.030250748321400501, 0.056712962962962958, 0.056712962962962958,
                           0.030250748321400501 };
        double X_3[16] = { -0.86113631159405257, -0.86113631159405257, -0.86113631159405257,
                           -0.86113631159405257, -0.33998104358485626, -0.33998104358485626,
                           -0.33998104358485626, -0.33998104358485626, 0.33998104358485626,
                           0.33998104358485626, 0.33998104358485626, 0.33998104358485626,
                           0.86113631159405257, 0.86113631159405257, 0.86113631159405257,
                           0.86113631159405257 };
        double Y_3[16] = { -0.86113631159405257, -0.33998104358485626, 0.33998104358485626,
                           0.86113631159405257, -0.86113631159405257, -0.33998104358485626,
                           0.33998104358485626, 0.86113631159405257, -0.86113631159405257,
                           -0.33998104358485626, 0.33998104358485626, 0.86113631159405257,
                           -0.86113631159405257, -0.33998104358485626, 0.33998104358485626,
                           0.86113631159405257 };
        double Z_3[16] = { 0, 0, 0,
                           0, 0, 0,
                           0, 0, 0,
                           0, 0, 0,
                           0, 0, 0,
                           0 };

        pnts_n[6] = 16;
        for ( int pnt_i = 0; pnt_i < 16; pnt_i++ )
        {
            weights[6][pnt_i] = W_3[pnt_i] * ref_area;
            pnts[6][pnt_i][0] = X_3[pnt_i];
            pnts[6][pnt_i][1] = Y_3[pnt_i];
            pnts[6][pnt_i][2] = Z_3[pnt_i];
        };
        if ( max_order == 6 )
            return;

        throw std::runtime_error( "elem_cubature_reference::__init_quad : not supported order" );

        //TODO
    }
    void __init_tetrahedron()
    {
        //all W_XX are normalized to one but area of reference tetrahedron is 1/6, so i simply multiply them on 1/6
        T ref_vol( 1. / 6. );
        T a, b, c, d, e, f, h, i;

        /// https://getfem.org/userdoc/appendixB.html# IM_TETRAHEDRON(1)
        /// Note that ref_vol is already accounted in getfem, no need to multiply on it second time
        T W_0[1] = { 1. / 6. };
        T X_0[1] = { 1. / 4. };
        T Y_0[1] = { 1. / 4. };
        T Z_0[1] = { 1. / 4. };

        pnts_n[0] = 1;
        for ( int pnt_i = 0; pnt_i < 1; pnt_i++ )
        {
            weights[0][pnt_i] = W_0[pnt_i];
            pnts[0][pnt_i][0] = X_0[pnt_i];
            pnts[0][pnt_i][1] = Y_0[pnt_i];
            pnts[0][pnt_i][2] = Z_0[pnt_i];
        };

        pnts_n[1] = 1;
        for ( int pnt_i = 0; pnt_i < 1; pnt_i++ )
        {
            weights[1][pnt_i] = W_0[pnt_i];
            pnts[1][pnt_i][0] = X_0[pnt_i];
            pnts[1][pnt_i][1] = Y_0[pnt_i];
            pnts[1][pnt_i][2] = Z_0[pnt_i];
        };
        if ( max_order == 1 )
            return;

        /// https://getfem.org/userdoc/appendixB.html# IM_TETRAHEDRON(2)
        /// Note that ref_vol is already accounted in getfem, no need to multiply on it second time
        a         = ( 5. - std::sqrt( 5. ) ) / 20.;
        b         = ( 5. + 3. * std::sqrt( 5. ) ) / 20.;
        T W_1[4]  = { 1. / 24., 1. / 24., 1. / 24., 1. / 24. };
        T X_1[4]  = { a, a, a, b };
        T Y_1[4]  = { a, b, a, a };
        T Z_1[4]  = { a, a, b, a };
        pnts_n[2] = 4;
        for ( int pnt_i = 0; pnt_i < 4; pnt_i++ )
        {
            weights[2][pnt_i] = W_1[pnt_i];
            pnts[2][pnt_i][0] = X_1[pnt_i];
            pnts[2][pnt_i][1] = Y_1[pnt_i];
            pnts[2][pnt_i][2] = Z_1[pnt_i];
        };
        if ( max_order == 2 )
            return;

        /// https://getfem.org/userdoc/appendixB.html# IM_TETRAHEDRON(3)
        /// Note that ref_vol is already accounted in getfem, no need to multiply on it second time
        T W_2[5]  = { -2. / 15., 3. / 40., 3. / 40., 3. / 40., 3. / 40. };
        T X_2[5]  = { 1. / 4., 1. / 6., 1. / 6., 1. / 6., 1. / 2. };
        T Y_2[5]  = { 1. / 4., 1. / 6., 1. / 2., 1. / 6., 1. / 6. };
        T Z_2[5]  = { 1. / 4., 1. / 6., 1. / 6., 1. / 2., 1. / 6. };
        pnts_n[3] = 5;
        for ( int pnt_i = 0; pnt_i < 5; pnt_i++ )
        {
            weights[3][pnt_i] = W_2[pnt_i];
            pnts[3][pnt_i][0] = X_2[pnt_i];
            pnts[3][pnt_i][1] = Y_2[pnt_i];
            pnts[3][pnt_i][2] = Z_2[pnt_i];
        };
        if ( max_order == 3 )
            return;

        //TODO TEST this 10 point qubature.. is it wrong??
        /*T W_3[10] = {0.217765,0.217765,0.217765,0.217765,0.02149,0.02149,0.02149,0.02149,0.02149,0.02149};
        T X_3[10] = {0.568431,0.143856,0.143856,0.143856,0,0.5,0.5,0.5,0,0};
        T Y_3[10] = {0.143856,0.143856,0.143856,0.568431,0.5,0,0.5,0,0.5,0};
        T Z_3[10] = {0.143856,0.143856,0.568431,0.143856,0.5,0.5,0,0,0,0.5};
        pnts_n[4] = 10;
        for (int pnt_i=0; pnt_i<10; pnt_i++) {
            weights[4][4][pnt_i] = W_3[pnt_i];
            pnts[4][4][pnt_i][0] = X_3[pnt_i];
            pnts[4][4][pnt_i][1] = Y_3[pnt_i];
            pnts[4][4][pnt_i][2] = Z_3[pnt_i];
        };
        if (max_order == 4) return;*/

        T X_3[11] = { 0.2500000000000000, 0.7857142857142857, 0.0714285714285714, 0.0714285714285714,
                      0.0714285714285714, 0.1005964238332008, 0.3994035761667992, 0.3994035761667992,
                      0.3994035761667992, 0.1005964238332008, 0.1005964238332008 };
        T Y_3[11] = { 0.2500000000000000, 0.0714285714285714, 0.0714285714285714, 0.0714285714285714,
                      0.7857142857142857, 0.3994035761667992, 0.1005964238332008, 0.3994035761667992,
                      0.1005964238332008, 0.3994035761667992, 0.1005964238332008 };
        T Z_3[11] = { 0.2500000000000000, 0.0714285714285714, 0.0714285714285714, 0.7857142857142857,
                      0.0714285714285714, 0.3994035761667992, 0.3994035761667992, 0.1005964238332008,
                      0.1005964238332008, 0.1005964238332008, 0.3994035761667992 };
        T W_3[11] = { -0.0789333333333333, 0.0457333333333333, 0.0457333333333333, 0.0457333333333333,
                      0.0457333333333333,  0.1493333333333333, 0.1493333333333333, 0.1493333333333333,
                      0.1493333333333333,  0.1493333333333333, 0.1493333333333333 };
        pnts_n[4] = 11;
        for ( int pnt_i = 0; pnt_i < 11; pnt_i++ )
        {
            weights[4][pnt_i] = W_3[pnt_i] * ref_vol;
            pnts[4][pnt_i][0] = X_3[pnt_i];
            pnts[4][pnt_i][1] = Y_3[pnt_i];
            pnts[4][pnt_i][2] = Z_3[pnt_i];
        };
        /*T W_3[14] = {0.0190476,0.0190476,0.0190476,0.0190476,0.0190476,0.0190476,0.0885898,0.0885898,0.0885898,0.0885898,0.132839,0.132839,0.132839,0.132839};
        T X_3[14] = {0  ,0.5,0.5,0.5,0  ,0  ,0.69842 ,0.100527,0.100527,0.100527,0.0568814,0.314373 ,0.314373 ,0.314373};
        T Y_3[14] = {0.5,0  ,0.5,0  ,0.5,0  ,0.100527,0.100527,0.100527,0.69842 ,0.314373 ,0.314373 ,0.314373 ,0.0568814};
        T Z_3[14] = {0.5,0.5,0  ,0  ,0  ,0.5,0.100527,0.100527,0.69842 ,0.100527,0.314373 ,0.314373 ,0.0568814,0.314373};*/
        /*pnts_n[4] = 14;
        for (int pnt_i=0; pnt_i<14; pnt_i++) {
            weights[4][4][pnt_i] = W_3[pnt_i];
            pnts[4][4][pnt_i][0] = X_3[pnt_i];
            pnts[4][4][pnt_i][1] = Y_3[pnt_i];
            pnts[4][4][pnt_i][2] = Z_3[pnt_i];
        };*/
        if ( max_order == 4 )
            return;

        /// https://getfem.org/userdoc/appendixB.html# IM_TETRAHEDRON(5)
        /// Note that ref_vol is already accounted in getfem, no need to multiply on it second time
        a         = ( 7. + std::sqrt( 15. ) ) / 34.;
        b         = ( 7. - std::sqrt( 15. ) ) / 34.;
        c         = ( 13. + 3. * std::sqrt( 15. ) ) / 34.;
        d         = ( 13. - 3. * std::sqrt( 15. ) ) / 34.;
        e         = ( 5. - std::sqrt( 15. ) ) / 20.;
        f         = ( 5. + std::sqrt( 15. ) ) / 20.;
        h         = ( 2665. - 14. * std::sqrt( 15. ) ) / 226800.;
        i         = ( 2665. + 14. * std::sqrt( 15. ) ) / 226800.;
        T W_4[15] = { 8. / 405., h,         h,         h,         h,         i,         i,        i,
                      i,         5. / 567., 5. / 567., 5. / 567., 5. / 567., 5. / 567., 5. / 567. };
        /// NOTE appendix B point table swaps c/d for the two 4-point orbits relative to
        /// cubature/TETRA_5.IM (weight-h orbit uses d = 1 - 3a, weight-i orbit uses
        /// c = 1 - 3b); rule is exact through degree 5 with the corrected assembly
        T X_4[15] = { 1. / 4., a, d, a, a, b, c, b, b, e, e, f, e, f, f };
        T Y_4[15] = { 1. / 4., a, a, d, a, b, b, c, b, e, f, e, f, e, f };
        T Z_4[15] = { 1. / 4., a, a, a, d, b, b, b, c, f, e, e, f, f, e };
        pnts_n[5] = 15;
        for ( int pnt_i = 0; pnt_i < 15; pnt_i++ )
        {
            weights[5][pnt_i] = W_4[pnt_i];
            pnts[5][pnt_i][0] = X_4[pnt_i];
            pnts[5][pnt_i][1] = Y_4[pnt_i];
            pnts[5][pnt_i][2] = Z_4[pnt_i];
        };
        if ( max_order == 5 )
            return;

        /// NOTE from getfem++ cubature/TETRA_6.IM (Encyclopaedia of Cubature
        /// Formulas), 24 points, exact through degree 6. Weights already account for
        /// the reference tetrahedron volume (sum up to 1/6), so they are used as-is
        /// here without multiplying on ref_vol (as in the getfem blocks above)
        /// NOTE emitted by the generation pipeline copied to nmfd/mesh/detail/:
        /// emit_cpp_rules.py (source: getfem++ cubature/TETRA_6.IM); emitted reference:
        /// cpp_order6_blocks.txt
        T W_5[24] = { 0.0066537917096945818, 0.0066537917096945818, 0.0066537917096945818,
                      0.0066537917096945818, 0.0016795351758867739, 0.0016795351758867739,
                      0.0016795351758867739, 0.0016795351758867739, 0.0092261969239424545,
                      0.0092261969239424545, 0.0092261969239424545, 0.0092261969239424545,
                      0.0080357142857142849, 0.0080357142857142849, 0.0080357142857142849,
                      0.0080357142857142849, 0.0080357142857142849, 0.0080357142857142849,
                      0.0080357142857142849, 0.0080357142857142849, 0.0080357142857142849,
                      0.0080357142857142849, 0.0080357142857142849, 0.0080357142857142849 };
        T X_5[24] = { 0.21460287125915203, 0.21460287125915203, 0.21460287125915203,
                      0.35619138622254387, 0.040673958534611351, 0.040673958534611351,
                      0.040673958534611351, 0.87797812439616596, 0.032986329573173601,
                      0.32233789014227548, 0.32233789014227548, 0.32233789014227548,
                      0.063661001875017525, 0.063661001875017525, 0.063661001875017525,
                      0.063661001875017525, 0.063661001875017525, 0.063661001875017525,
                      0.26967233145831582, 0.26967233145831582, 0.26967233145831582,
                      0.60300566479164908, 0.60300566479164908, 0.60300566479164908 };
        T Y_5[24] = { 0.21460287125915203, 0.21460287125915203, 0.35619138622254387,
                      0.21460287125915203, 0.040673958534611351, 0.040673958534611351,
                      0.87797812439616596, 0.040673958534611351, 0.32233789014227548,
                      0.032986329573173601, 0.32233789014227548, 0.32233789014227548,
                      0.063661001875017525, 0.063661001875017525, 0.26967233145831582,
                      0.26967233145831582, 0.60300566479164908, 0.60300566479164908,
                      0.063661001875017525, 0.063661001875017525, 0.60300566479164908,
                      0.063661001875017525, 0.063661001875017525, 0.26967233145831582 };
        T Z_5[24] = { 0.21460287125915203, 0.35619138622254387, 0.21460287125915203,
                      0.21460287125915203, 0.040673958534611351, 0.87797812439616596,
                      0.040673958534611351, 0.040673958534611351, 0.32233789014227548,
                      0.32233789014227548, 0.032986329573173601, 0.32233789014227548,
                      0.26967233145831582, 0.60300566479164908, 0.063661001875017525,
                      0.60300566479164908, 0.063661001875017525, 0.26967233145831582,
                      0.063661001875017525, 0.60300566479164908, 0.063661001875017525,
                      0.063661001875017525, 0.26967233145831582, 0.063661001875017525 };
        pnts_n[6] = 24;
        for ( int pnt_i = 0; pnt_i < 24; pnt_i++ )
        {
            weights[6][pnt_i] = W_5[pnt_i];
            pnts[6][pnt_i][0] = X_5[pnt_i];
            pnts[6][pnt_i][1] = Y_5[pnt_i];
            pnts[6][pnt_i][2] = Z_5[pnt_i];
        };
        if ( max_order == 6 )
            return;

        throw std::runtime_error( "elem_cubature_reference::__init_tetrahedron : not supported order" );

        //TODO 8th order

        /*T W_8[45] = {-0.235962,0.0244879,0.0244879,0.0244879,0.0244879,0.00394852,0.00394852,0.00394852,0.00394852,0.0263056,0.0263056,0.0263056,0.0263056,0.0263056,0.0263056,0.0829804,0.0829804,0.0829804,0.0829804,0.0829804,0.0829804,0.0254426,0.0254426,0.0254426,0.0254426,0.0254426,0.0254426,0.0254426,0.0254426,0.0254426,0.0254426,0.0254426,0.0254426,0.0134324,0.0134324,0.0134324,0.0134324,0.0134324,0.0134324,0.0134324,0.0134324,0.0134324,0.0134324,0.0134324,0.0134324};
        T X_8[45] = {0.25,0.617587,0.127471,0.127471,0.127471,0.903764,0.0320788,0.0320788,0.0320788,0.450223,0.0497771,0.0497771,0.0497771,0.450223,0.450223,0.31627,0.18373,0.18373,0.18373,0.31627,0.31627,0.0229178,0.231901,0.231901,0.51328,0.231901,0.231901,0.231901,0.0229178,0.51328,0.231901,0.0229178,0.51328,0.730313,0.03797,0.03797,0.193746,0.03797,0.03797,0.03797,0.730313,0.193746,0.03797,0.730313,0.193746};
        T Y_8[45] = {0.25,0.127471,0.127471,0.127471,0.617587,0.0320788,0.0320788,0.0320788,0.903764,0.0497771,0.450223,0.0497771,0.450223,0.0497771,0.450223,0.18373,0.31627,0.18373,0.31627,0.18373,0.31627,0.231901,0.0229178,0.231901,0.231901,0.51328,0.231901,0.0229178,0.51328,0.231901,0.51328,0.231901,0.0229178,0.03797,0.730313,0.03797,0.03797,0.193746,0.03797,0.730313,0.193746,0.03797,0.193746,0.03797,0.730313};
        T Z_8[45] = {0.25,0.127471,0.127471,0.617587,0.127471,0.0320788,0.0320788,0.903764,0.0320788,0.0497771,0.0497771,0.450223,0.450223,0.450223,0.0497771,0.18373,0.18373,0.31627,0.31627,0.31627,0.18373,0.231901,0.231901,0.0229178,0.231901,0.231901,0.51328,0.51328,0.231901,0.0229178,0.0229178,0.51328,0.231901,0.03797,0.03797,0.730313,0.03797,0.03797,0.193746,0.193746,0.03797,0.730313,0.730313,0.193746,0.03797};
        for (int pnt_i=0; pnt_i < 45; pnt_i++) {
            weights[4][6][pnt_i] = W_6[pnt_i];
            pnts[4][6][pnt_i][0] = X_6[pnt_i];
            pnts[4][6][pnt_i][1] = Y_6[pnt_i];
            pnts[4][6][pnt_i][2] = Z_6[pnt_i];
        }*/
    }
    void __init_hexahedron()
    {
        //all W_XX are normalized to one but area of reference hexahedron is 8, so i simply multiply them on 8
        T ref_vol( 8.f );

        T W_0[1] = { 1. };
        T X_0[1] = { 0. };
        T Y_0[1] = { 0. };
        T Z_0[1] = { 0. };

        pnts_n[0] = 1;
        for ( int pnt_i = 0; pnt_i < 1; pnt_i++ )
        {
            weights[0][pnt_i] = W_0[pnt_i] * ref_vol;
            pnts[0][pnt_i][0] = X_0[pnt_i];
            pnts[0][pnt_i][1] = Y_0[pnt_i];
            pnts[0][pnt_i][2] = Z_0[pnt_i];
        };

        pnts_n[1] = 1;
        for ( int pnt_i = 0; pnt_i < 1; pnt_i++ )
        {
            weights[1][pnt_i] = W_0[pnt_i] * ref_vol;
            pnts[1][pnt_i][0] = X_0[pnt_i];
            pnts[1][pnt_i][1] = Y_0[pnt_i];
            pnts[1][pnt_i][2] = Z_0[pnt_i];
        };
        if ( max_order == 1 )
            return;

        //this is direct product of 3 3rd order Gauss quadratures
        T W_1[8] = { 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125 };
        T X_1[8] = { -0.5773502691896257, -0.5773502691896257, -0.5773502691896257, -0.5773502691896257,
                     0.5773502691896257,  0.5773502691896257,  0.5773502691896257,  0.5773502691896257 };
        T Y_1[8] = { -0.5773502691896257, -0.5773502691896257, 0.5773502691896257, 0.5773502691896257,
                     -0.5773502691896257, -0.5773502691896257, 0.5773502691896257, 0.5773502691896257 };
        T Z_1[8] = { -0.5773502691896257, 0.5773502691896257, -0.5773502691896257, 0.5773502691896257,
                     -0.5773502691896257, 0.5773502691896257, -0.5773502691896257, 0.5773502691896257 };

        pnts_n[2] = 8;
        for ( int pnt_i = 0; pnt_i < 8; pnt_i++ )
        {
            weights[2][pnt_i] = W_1[pnt_i] * ref_vol;
            pnts[2][pnt_i][0] = X_1[pnt_i];
            pnts[2][pnt_i][1] = Y_1[pnt_i];
            pnts[2][pnt_i][2] = Z_1[pnt_i];
        };
        if ( max_order == 2 )
            return;

        pnts_n[3] = 8;
        for ( int pnt_i = 0; pnt_i < 8; pnt_i++ )
        {
            weights[3][pnt_i] = W_1[pnt_i] * ref_vol;
            pnts[3][pnt_i][0] = X_1[pnt_i];
            pnts[3][pnt_i][1] = Y_1[pnt_i];
            pnts[3][pnt_i][2] = Z_1[pnt_i];
        };
        if ( max_order == 3 )
            return;

        //HEXAHEDRON(5) from getfem++ see cubature/HEXAHEDRON_5.IM (originally was on 1x1x1 cube and had 2 points with full hexahedra symmetry)
        T W_2[14] = { 0.11080332409972299168975069252077, 0.11080332409972299168975069252077,
                      0.11080332409972299168975069252077, 0.11080332409972299168975069252077,
                      0.11080332409972299168975069252077, 0.11080332409972299168975069252077,
                      0.04189750692520775623268698060942, 0.04189750692520775623268698060942,
                      0.04189750692520775623268698060942, 0.04189750692520775623268698060942,
                      0.04189750692520775623268698060942, 0.04189750692520775623268698060942,
                      0.04189750692520775623268698060942, 0.04189750692520775623268698060942 };
        T X_2[14] = { -0.79582242575422146326454882047612, 0.79582242575422146326454882047612,
                      0.00000000000000000000000000000000,  0.00000000000000000000000000000000,
                      0.00000000000000000000000000000000,  0.00000000000000000000000000000000,
                      -0.75878691063932814626903427811226, 0.75878691063932814626903427811226,
                      -0.75878691063932814626903427811226, 0.75878691063932814626903427811226,
                      -0.75878691063932814626903427811226, 0.75878691063932814626903427811226,
                      -0.75878691063932814626903427811226, 0.75878691063932814626903427811226 };
        T Y_2[14] = { 0.00000000000000000000000000000000,  0.00000000000000000000000000000000,
                      -0.79582242575422146326454882047612, 0.79582242575422146326454882047612,
                      0.00000000000000000000000000000000,  0.00000000000000000000000000000000,
                      -0.75878691063932814626903427811226, -0.75878691063932814626903427811226,
                      0.75878691063932814626903427811226,  0.75878691063932814626903427811226,
                      -0.75878691063932814626903427811226, -0.75878691063932814626903427811226,
                      0.75878691063932814626903427811226,  0.75878691063932814626903427811226 };
        T Z_2[14] = { 0.00000000000000000000000000000000,  0.00000000000000000000000000000000,
                      0.00000000000000000000000000000000,  0.00000000000000000000000000000000,
                      -0.79582242575422146326454882047612, 0.79582242575422146326454882047612,
                      -0.75878691063932814626903427811226, -0.75878691063932814626903427811226,
                      -0.75878691063932814626903427811226, -0.75878691063932814626903427811226,
                      0.75878691063932814626903427811226,  0.75878691063932814626903427811226,
                      0.75878691063932814626903427811226,  0.75878691063932814626903427811226 };

        pnts_n[4] = 14;
        for ( int pnt_i = 0; pnt_i < 14; pnt_i++ )
        {
            weights[4][pnt_i] = W_2[pnt_i] * ref_vol;
            pnts[4][pnt_i][0] = X_2[pnt_i];
            pnts[4][pnt_i][1] = Y_2[pnt_i];
            pnts[4][pnt_i][2] = Z_2[pnt_i];
        };
        if ( max_order == 4 )
            return;

        pnts_n[5] = 14;
        for ( int pnt_i = 0; pnt_i < 14; pnt_i++ )
        {
            weights[5][pnt_i] = W_2[pnt_i] * ref_vol;
            pnts[5][pnt_i][0] = X_2[pnt_i];
            pnts[5][pnt_i][1] = Y_2[pnt_i];
            pnts[5][pnt_i][2] = Z_2[pnt_i];
        };
        if ( max_order == 5 )
            return;

        //order 6 - HEXAHEDRON(9) from getfem++ see cubature/HEXAHEDRON_9.IM (originally was on
        //0..1 cube and had 58 points with full hyperoctahedral symmetry; mapped to -1..1
        //with x -> 2x - 1, weights sum to one and are multiplied on ref_vol below)
        //NOTE emitted by the generation pipeline copied to nmfd/mesh/detail/:
        //emit_cpp_rules.py (source: getfem++ cubature/HEXAHEDRON_9.IM); emitted reference:
        //cpp_order6_blocks.txt
        T W_3[58] = { 0.05415937446870682, 0.05415937446870682, 0.05415937446870682,
                      0.05415937446870682, 0.05415937446870682, 0.05415937446870682,
                      0.011473725767022205, 0.011473725767022205, 0.011473725767022205,
                      0.011473725767022205, 0.011473725767022205, 0.011473725767022205,
                      0.011473725767022205, 0.011473725767022205, 0.011473725767022205,
                      0.011473725767022205, 0.011473725767022205, 0.011473725767022205,
                      0.024857479768002937, 0.024857479768002937, 0.024857479768002937,
                      0.024857479768002937, 0.024857479768002937, 0.024857479768002937,
                      0.024857479768002937, 0.024857479768002937, 0.0062685994124186285,
                      0.0062685994124186285, 0.0062685994124186285, 0.0062685994124186285,
                      0.0062685994124186285, 0.0062685994124186285, 0.0062685994124186285,
                      0.0062685994124186285, 0.012014600439171672, 0.012014600439171672,
                      0.012014600439171672, 0.012014600439171672, 0.012014600439171672,
                      0.012014600439171672, 0.012014600439171672, 0.012014600439171672,
                      0.012014600439171672, 0.012014600439171672, 0.012014600439171672,
                      0.012014600439171672, 0.012014600439171672, 0.012014600439171672,
                      0.012014600439171672, 0.012014600439171672, 0.012014600439171672,
                      0.012014600439171672, 0.012014600439171672, 0.012014600439171672,
                      0.012014600439171672, 0.012014600439171672, 0.012014600439171672,
                      0.012014600439171672 };
        T X_3[58] = { -0.61368146959170899, 0, 0,
                      0, 0, 0.61368146959170899,
                      -0.87768712325767839, -0.87768712325767839, -0.87768712325767839,
                      -0.87768712325767839, 0, 0,
                      0, 0, 0.87768712325767839,
                      0.87768712325767839, 0.87768712325767839, 0.87768712325767839,
                      -0.56411080702003003, -0.56411080702003003, -0.56411080702003003,
                      -0.56411080702003003, 0.56411080702003003, 0.56411080702003003,
                      0.56411080702003003, 0.56411080702003003, -0.87009978466197602,
                      -0.87009978466197602, -0.87009978466197602, -0.87009978466197602,
                      0.87009978466197602, 0.87009978466197602, 0.87009978466197602,
                      0.87009978466197602, -0.93853042186467173, -0.93853042186467173,
                      -0.93853042186467173, -0.93853042186467173, -0.43226790263086223,
                      -0.43226790263086223, -0.43226790263086223, -0.43226790263086223,
                      -0.43226790263086223, -0.43226790263086223, -0.43226790263086223,
                      -0.43226790263086223, 0.43226790263086223, 0.43226790263086223,
                      0.43226790263086223, 0.43226790263086223, 0.43226790263086223,
                      0.43226790263086223, 0.43226790263086223, 0.43226790263086223,
                      0.93853042186467173, 0.93853042186467173, 0.93853042186467173,
                      0.93853042186467173 };
        T Y_3[58] = { 0, -0.61368146959170899, 0,
                      0, 0.61368146959170899, 0,
                      -0.87768712325767839, 0, 0,
                      0.87768712325767839, -0.87768712325767839, -0.87768712325767839,
                      0.87768712325767839, 0.87768712325767839, -0.87768712325767839,
                      0, 0, 0.87768712325767839,
                      -0.56411080702003003, -0.56411080702003003, 0.56411080702003003,
                      0.56411080702003003, -0.56411080702003003, -0.56411080702003003,
                      0.56411080702003003, 0.56411080702003003, -0.87009978466197602,
                      -0.87009978466197602, 0.87009978466197602, 0.87009978466197602,
                      -0.87009978466197602, -0.87009978466197602, 0.87009978466197602,
                      0.87009978466197602, -0.43226790263086223, -0.43226790263086223,
                      0.43226790263086223, 0.43226790263086223, -0.93853042186467173,
                      -0.93853042186467173, -0.43226790263086223, -0.43226790263086223,
                      0.43226790263086223, 0.43226790263086223, 0.93853042186467173,
                      0.93853042186467173, -0.93853042186467173, -0.93853042186467173,
                      -0.43226790263086223, -0.43226790263086223, 0.43226790263086223,
                      0.43226790263086223, 0.93853042186467173, 0.93853042186467173,
                      -0.43226790263086223, -0.43226790263086223, 0.43226790263086223,
                      0.43226790263086223 };
        T Z_3[58] = { 0, 0, -0.61368146959170899,
                      0.61368146959170899, 0, 0,
                      0, -0.87768712325767839, 0.87768712325767839,
                      0, -0.87768712325767839, 0.87768712325767839,
                      -0.87768712325767839, 0.87768712325767839, 0,
                      -0.87768712325767839, 0.87768712325767839, 0,
                      -0.56411080702003003, 0.56411080702003003, -0.56411080702003003,
                      0.56411080702003003, -0.56411080702003003, 0.56411080702003003,
                      -0.56411080702003003, 0.56411080702003003, -0.87009978466197602,
                      0.87009978466197602, -0.87009978466197602, 0.87009978466197602,
                      -0.87009978466197602, 0.87009978466197602, -0.87009978466197602,
                      0.87009978466197602, -0.43226790263086223, 0.43226790263086223,
                      -0.43226790263086223, 0.43226790263086223, -0.43226790263086223,
                      0.43226790263086223, -0.93853042186467173, 0.93853042186467173,
                      -0.93853042186467173, 0.93853042186467173, -0.43226790263086223,
                      0.43226790263086223, -0.43226790263086223, 0.43226790263086223,
                      -0.93853042186467173, 0.93853042186467173, -0.93853042186467173,
                      0.93853042186467173, -0.43226790263086223, 0.43226790263086223,
                      -0.43226790263086223, 0.43226790263086223, -0.43226790263086223,
                      0.43226790263086223 };

        pnts_n[6] = 58;
        for ( int pnt_i = 0; pnt_i < 58; pnt_i++ )
        {
            weights[6][pnt_i] = W_3[pnt_i] * ref_vol;
            pnts[6][pnt_i][0] = X_3[pnt_i];
            pnts[6][pnt_i][1] = Y_3[pnt_i];
            pnts[6][pnt_i][2] = Z_3[pnt_i];
        };
        if ( max_order == 6 )
            return;

        /*double W_2[27] = {     0.07716049382716049382716049382716*5./18.,  0.12345679012345679012345679012346*5./18.,  0.07716049382716049382716049382716*5./18.,
                     0.12345679012345679012345679012346*5./18.,  0.19753086419753086419753086419753*5./18.,  0.12345679012345679012345679012346*5./18.,
                     0.07716049382716049382716049382716*5./18.,  0.12345679012345679012345679012346*5./18.,  0.07716049382716049382716049382716*5./18.,
                     0.07716049382716049382716049382716*8./18.,  0.12345679012345679012345679012346*8./18.,  0.07716049382716049382716049382716*8./18.,
                     0.12345679012345679012345679012346*8./18.,  0.19753086419753086419753086419753*8./18.,  0.12345679012345679012345679012346*8./18.,
                     0.07716049382716049382716049382716*8./18.,  0.12345679012345679012345679012346*8./18.,  0.07716049382716049382716049382716*8./18.,
                     0.07716049382716049382716049382716*5./18.,  0.12345679012345679012345679012346*5./18.,  0.07716049382716049382716049382716*5./18.,
                     0.12345679012345679012345679012346*5./18.,  0.19753086419753086419753086419753*5./18.,  0.12345679012345679012345679012346*5./18.,
                     0.07716049382716049382716049382716*5./18.,  0.12345679012345679012345679012346*5./18.,  0.07716049382716049382716049382716*5./18. };
        double X_2[27] = {  -0.77459666924148337703585307995648,     0.00000000000000000000000000000000,     0.77459666924148337703585307995648,
                    -0.77459666924148337703585307995648,     0.00000000000000000000000000000000,     0.77459666924148337703585307995648,
                    -0.77459666924148337703585307995648,     0.00000000000000000000000000000000,     0.77459666924148337703585307995648,
                    -0.77459666924148337703585307995648,     0.00000000000000000000000000000000,     0.77459666924148337703585307995648,
                    -0.77459666924148337703585307995648,     0.00000000000000000000000000000000,     0.77459666924148337703585307995648,
                    -0.77459666924148337703585307995648,     0.00000000000000000000000000000000,     0.77459666924148337703585307995648,
                    -0.77459666924148337703585307995648,     0.00000000000000000000000000000000,     0.77459666924148337703585307995648,
                    -0.77459666924148337703585307995648,     0.00000000000000000000000000000000,     0.77459666924148337703585307995648,
                    -0.77459666924148337703585307995648,     0.00000000000000000000000000000000,     0.77459666924148337703585307995648 };
        double Y_2[27] = {  -0.77459666924148337703585307995648,    -0.77459666924148337703585307995648,    -0.77459666924148337703585307995648,
                     0.00000000000000000000000000000000,     0.00000000000000000000000000000000,     0.00000000000000000000000000000000,
                     0.77459666924148337703585307995648,     0.77459666924148337703585307995648,     0.77459666924148337703585307995648,
                     -0.77459666924148337703585307995648,   -0.77459666924148337703585307995648,    -0.77459666924148337703585307995648,
                     0.00000000000000000000000000000000,     0.00000000000000000000000000000000,     0.00000000000000000000000000000000,
                     0.77459666924148337703585307995648,     0.77459666924148337703585307995648,     0.77459666924148337703585307995648,
                     -0.77459666924148337703585307995648,   -0.77459666924148337703585307995648,    -0.77459666924148337703585307995648,
                     0.00000000000000000000000000000000,     0.00000000000000000000000000000000,     0.00000000000000000000000000000000,
                     0.77459666924148337703585307995648,     0.77459666924148337703585307995648,     0.77459666924148337703585307995648 };
        double Z_2[27] = {  -0.77459666924148337703585307995648,    -0.77459666924148337703585307995648,    -0.77459666924148337703585307995648,
                    -0.77459666924148337703585307995648,    -0.77459666924148337703585307995648,    -0.77459666924148337703585307995648,
                    -0.77459666924148337703585307995648,    -0.77459666924148337703585307995648,    -0.77459666924148337703585307995648,
                     0.00000000000000000000000000000000,     0.00000000000000000000000000000000,     0.00000000000000000000000000000000,
                     0.00000000000000000000000000000000,     0.00000000000000000000000000000000,     0.00000000000000000000000000000000,
                     0.00000000000000000000000000000000,     0.00000000000000000000000000000000,     0.00000000000000000000000000000000,
                     0.77459666924148337703585307995648,     0.77459666924148337703585307995648,     0.77459666924148337703585307995648,
                     0.77459666924148337703585307995648,     0.77459666924148337703585307995648,     0.77459666924148337703585307995648,
                     0.77459666924148337703585307995648,     0.77459666924148337703585307995648,     0.77459666924148337703585307995648 };*/

        /*pnts_n[4] = 27;
                for (int pnt_i=0; pnt_i < 27; pnt_i++) {
            weights[4][pnt_i] = W_2[pnt_i]*ref_vol;
            pnts[4][pnt_i][0] = X_2[pnt_i];
            pnts[4][pnt_i][1] = Y_2[pnt_i];
            pnts[4][pnt_i][2] = Z_2[pnt_i];
        };
        if (max_order == 4) return;

        pnts_n[5] = 27;
                for (int pnt_i=0; pnt_i < 27; pnt_i++) {
            weights[5][pnt_i] = W_2[pnt_i]*ref_vol;
            pnts[5][pnt_i][0] = X_2[pnt_i];
            pnts[5][pnt_i][1] = Y_2[pnt_i];
            pnts[5][pnt_i][2] = Z_2[pnt_i];
        };
        if (max_order == 5) return;*/

        throw std::runtime_error( "elem_cubature_reference::__init_hexahedron : not supported order" );
    }
    void __init_prism()
    {
        //all W_XX are normalized to one
        T ref_vol( 1.f );

        T W_0[1] = { 1.0 };
        T X_0[1] = { 1.0 / 3.0 };
        T Y_0[1] = { 1.0 / 3.0 };
        T Z_0[1] = { 0. };

        pnts_n[0] = 1;
        for ( int pnt_i = 0; pnt_i < 1; pnt_i++ )
        {
            weights[0][pnt_i] = W_0[pnt_i] * ref_vol;
            pnts[0][pnt_i][0] = X_0[pnt_i];
            pnts[0][pnt_i][1] = Y_0[pnt_i];
            pnts[0][pnt_i][2] = Z_0[pnt_i];
        };

        pnts_n[1] = 1;
        for ( int pnt_i = 0; pnt_i < 1; pnt_i++ )
        {
            weights[1][pnt_i] = W_0[pnt_i] * ref_vol;
            pnts[1][pnt_i][0] = X_0[pnt_i];
            pnts[1][pnt_i][1] = Y_0[pnt_i];
            pnts[1][pnt_i][2] = Z_0[pnt_i];
        };
        if ( max_order == 1 )
            return;

        T W_1[6]  = { 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0 };
        T X_1[6]  = { 1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0 };
        T Y_1[6]  = { 1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0 };
        T Z_1[6]  = { -0.5773502691896257, -0.5773502691896257, -0.5773502691896257,
                      0.5773502691896257,  0.5773502691896257,  0.5773502691896257 };
        pnts_n[2] = 6;
        for ( int pnt_i = 0; pnt_i < 6; pnt_i++ )
        {
            weights[2][pnt_i] = W_1[pnt_i] * ref_vol;
            pnts[2][pnt_i][0] = X_1[pnt_i];
            pnts[2][pnt_i][1] = Y_1[pnt_i];
            pnts[2][pnt_i][2] = Z_1[pnt_i];
        };
        if ( max_order == 2 )
            return;

        T W_2[8]  = { -27. / 96., 25. / 96., 25. / 96., 25. / 96., -27. / 96., 25. / 96., 25. / 96., 25. / 96. };
        T X_2[8]  = { 1.0 / 3.0, 1.0 / 5.0, 1.0 / 5.0, 3.0 / 5.0, 1.0 / 3.0, 1.0 / 5.0, 1.0 / 5.0, 3.0 / 5.0 };
        T Y_2[8]  = { 1.0 / 3.0, 3.0 / 5.0, 1.0 / 5.0, 1.0 / 5.0, 1.0 / 3.0, 3.0 / 5.0, 1.0 / 5.0, 1.0 / 5.0 };
        T Z_2[8]  = { -0.5773502691896257, -0.5773502691896257, -0.5773502691896257, -0.5773502691896257,
                      0.5773502691896257,  0.5773502691896257,  0.5773502691896257,  0.5773502691896257 };
        pnts_n[3] = 8;
        for ( int pnt_i = 0; pnt_i < 8; pnt_i++ )
        {
            weights[3][pnt_i] = W_2[pnt_i] * ref_vol;
            pnts[3][pnt_i][0] = X_2[pnt_i];
            pnts[3][pnt_i][1] = Y_2[pnt_i];
            pnts[3][pnt_i][2] = Z_2[pnt_i];
        };
        if ( max_order == 3 )
            return;

        T W_3[18] = { 0.22338158967801 * 5. / 18., 0.22338158967801 * 5. / 18., 0.22338158967801 * 5. / 18.,
                      0.10995174365532 * 5. / 18., 0.10995174365532 * 5. / 18., 0.10995174365532 * 5. / 18.,
                      0.22338158967801 * 8. / 18., 0.22338158967801 * 8. / 18., 0.22338158967801 * 8. / 18.,
                      0.10995174365532 * 8. / 18., 0.10995174365532 * 8. / 18., 0.10995174365532 * 8. / 18.,
                      0.22338158967801 * 5. / 18., 0.22338158967801 * 5. / 18., 0.22338158967801 * 5. / 18.,
                      0.10995174365532 * 5. / 18., 0.10995174365532 * 5. / 18., 0.10995174365532 * 5. / 18. };
        T X_3[18] = { 0.44594849091597, 0.44594849091597, 0.10810301816807, 0.09157621350977, 0.09157621350977,
                      0.81684757298046, 0.44594849091597, 0.44594849091597, 0.10810301816807, 0.09157621350977,
                      0.09157621350977, 0.81684757298046, 0.44594849091597, 0.44594849091597, 0.10810301816807,
                      0.09157621350977, 0.09157621350977, 0.81684757298046 };
        T Y_3[18] = { 0.44594849091597, 0.10810301816807, 0.44594849091597, 0.09157621350977, 0.81684757298046,
                      0.09157621350977, 0.44594849091597, 0.10810301816807, 0.44594849091597, 0.09157621350977,
                      0.81684757298046, 0.09157621350977, 0.44594849091597, 0.10810301816807, 0.44594849091597,
                      0.09157621350977, 0.81684757298046, 0.09157621350977 };
        T Z_3[18] = { -0.77459666924148337703585307995648, -0.77459666924148337703585307995648,
                      -0.77459666924148337703585307995648, -0.77459666924148337703585307995648,
                      -0.77459666924148337703585307995648, -0.77459666924148337703585307995648,
                      0.00000000000000000000000000000000,  0.00000000000000000000000000000000,
                      0.00000000000000000000000000000000,  0.00000000000000000000000000000000,
                      0.00000000000000000000000000000000,  0.00000000000000000000000000000000,
                      0.77459666924148337703585307995648,  0.77459666924148337703585307995648,
                      0.77459666924148337703585307995648,  0.77459666924148337703585307995648,
                      0.77459666924148337703585307995648,  0.77459666924148337703585307995648 };
        pnts_n[4] = 18;
        for ( int pnt_i = 0; pnt_i < 18; pnt_i++ )
        {
            weights[4][pnt_i] = W_3[pnt_i] * ref_vol;
            pnts[4][pnt_i][0] = X_3[pnt_i];
            pnts[4][pnt_i][1] = Y_3[pnt_i];
            pnts[4][pnt_i][2] = Z_3[pnt_i];
        };
        if ( max_order == 4 )
            return;

        T W_4[21] = { 0.22500000000000 * 5. / 18, 0.13239415278851 * 5. / 18, 0.13239415278851 * 5. / 18,
                      0.13239415278851 * 5. / 18, 0.12593918054483 * 5. / 18, 0.12593918054483 * 5. / 18,
                      0.12593918054483 * 5. / 18, 0.22500000000000 * 8. / 18, 0.13239415278851 * 8. / 18,
                      0.13239415278851 * 8. / 18, 0.13239415278851 * 8. / 18, 0.12593918054483 * 8. / 18,
                      0.12593918054483 * 8. / 18, 0.12593918054483 * 8. / 18, 0.22500000000000 * 5. / 18,
                      0.13239415278851 * 5. / 18, 0.13239415278851 * 5. / 18, 0.13239415278851 * 5. / 18,
                      0.12593918054483 * 5. / 18, 0.12593918054483 * 5. / 18, 0.12593918054483 * 5. / 18 };
        T X_4[21] = { 0.33333333333333, 0.47014206410511, 0.47014206410511, 0.05971587178977, 0.10128650732346,
                      0.10128650732346, 0.79742698535309, 0.33333333333333, 0.47014206410511, 0.47014206410511,
                      0.05971587178977, 0.10128650732346, 0.10128650732346, 0.79742698535309, 0.33333333333333,
                      0.47014206410511, 0.47014206410511, 0.05971587178977, 0.10128650732346, 0.10128650732346,
                      0.79742698535309 };
        T Y_4[21] = { 0.33333333333333, 0.47014206410511, 0.05971587178977, 0.47014206410511, 0.10128650732346,
                      0.79742698535309, 0.10128650732346, 0.33333333333333, 0.47014206410511, 0.05971587178977,
                      0.47014206410511, 0.10128650732346, 0.79742698535309, 0.10128650732346, 0.33333333333333,
                      0.47014206410511, 0.05971587178977, 0.47014206410511, 0.10128650732346, 0.79742698535309,
                      0.10128650732346 };
        T Z_4[21] = { -0.77459666924148337703585307995648, -0.77459666924148337703585307995648,
                      -0.77459666924148337703585307995648, -0.77459666924148337703585307995648,
                      -0.77459666924148337703585307995648, -0.77459666924148337703585307995648,
                      -0.77459666924148337703585307995648, 0.00000000000000000000000000000000,
                      0.00000000000000000000000000000000,  0.00000000000000000000000000000000,
                      0.00000000000000000000000000000000,  0.00000000000000000000000000000000,
                      0.00000000000000000000000000000000,  0.00000000000000000000000000000000,
                      0.77459666924148337703585307995648,  0.77459666924148337703585307995648,
                      0.77459666924148337703585307995648,  0.77459666924148337703585307995648,
                      0.77459666924148337703585307995648,  0.77459666924148337703585307995648,
                      0.77459666924148337703585307995648 };
        pnts_n[5] = 21;
        for ( int pnt_i = 0; pnt_i < 21; pnt_i++ )
        {
            weights[5][pnt_i] = W_4[pnt_i] * ref_vol;
            pnts[5][pnt_i][0] = X_4[pnt_i];
            pnts[5][pnt_i][1] = Y_4[pnt_i];
            pnts[5][pnt_i][2] = Z_4[pnt_i];
        };
        if ( max_order == 5 )
            return;

        //order 6 - direct product of IM_TRIANGLE(6) (12 points) and 4-point Gauss
        //rule on [-1, 1] (48 points); triangle weights are the getfem ones multiplied
        //by 2 (sum to one as in the blocks above), Gauss weights divided by 2 (sum to
        //one), so the product sums to one = ref_vol
        //NOTE emitted by the generation pipeline copied to nmfd/mesh/detail/:
        //emit_cpp_rules.py (source: getfem++ IM_TRIANGLE(6) x analytic 4-pt Gauss);
        //emitted reference: cpp_order6_blocks.txt
        T WT_5[12] = { 0.050844906370206819, 0.050844906370206819, 0.050844906370206819,
                       0.11678627572637937, 0.11678627572637937, 0.11678627572637937,
                       0.082851075618373571, 0.082851075618373571, 0.082851075618373571,
                       0.082851075618373571, 0.082851075618373571, 0.082851075618373571 };
        T XT_5[12] = { 0.063089014491502227, 0.063089014491502227, 0.87382197101699555,
                       0.24928674517091043, 0.24928674517091043, 0.50142650965817914,
                       0.053145049844816945, 0.053145049844816945, 0.31035245103378439,
                       0.31035245103378439, 0.63650249912139867, 0.63650249912139867 };
        T YT_5[12] = { 0.063089014491502227, 0.87382197101699555, 0.063089014491502227,
                       0.24928674517091043, 0.50142650965817914, 0.24928674517091043,
                       0.31035245103378439, 0.63650249912139867, 0.053145049844816945,
                       0.63650249912139867, 0.053145049844816945, 0.31035245103378439 };
        T WG_5[4] = { 0.17392742256872692, 0.32607257743127305, 0.32607257743127305, 0.17392742256872692 };
        T ZG_5[4] = { -0.86113631159405257, -0.33998104358485626, 0.33998104358485626, 0.86113631159405257 };
        pnts_n[6] = 48;
        for ( int iz = 0; iz < 4; ++iz )
            for ( int it = 0; it < 12; ++it )
            {
                const int pnt_i = iz * 12 + it;
                weights[6][pnt_i] = WT_5[it] * WG_5[iz] * ref_vol;
                pnts[6][pnt_i][0] = XT_5[it];
                pnts[6][pnt_i][1] = YT_5[it];
                pnts[6][pnt_i][2] = ZG_5[iz];
            };
        if ( max_order == 6 )
            return;

        throw std::runtime_error( "elem_cubature_reference::__init_prism : not supported order" );

        //TODO
    }

    /*template<class ElemRef>
    void    init_for_coords
    (
        const elem_cubature_reference &q_ref, int elem_type,
        const ElemRef &e, const vec_t *vertexes
    )
    {
        for (unsigned char ord = 0;ord <= max_order;++ord) 
        {
            pnts_n[ord] = q_ref.pnts_n[ord];
            for (unsigned char pnt_i = 0;pnt_i < pnts_n[ord];++pnt_i) 
            {
                //abs here is just in case of wrong vertexes orientation
                weights[ord][pnt_i] = std::abs( e.ref_to_phys_jacob_det(elem_type, vertexes, q_ref.pnts[ord][pnt_i]) )*q_ref.weights[ord][pnt_i];
                e.ref_to_phys(elem_type, vertexes, q_ref.pnts[ord][pnt_i], pnts[ord][pnt_i]);
            }
        }
    }*/
};

//ISSUE what about dimension? divide it or make it 'all in one'?
//NOTE it's recommended to use methods accessors instead of directly accessing arrays
template <int max_order, class T, int Dim>
struct cubature_reference
{
    //NOTE pretending vec_t has the same dimension as solver/mesh dims for now
    typedef scfd::static_vec::vec<T, Dim>          vec_t;
    typedef elem_cubature_reference<max_order, T, Dim> elem_cubature_t;

    static const int max_pnts_n = cubature_reference_max_pnts_n<max_order>::value;

    /*int       pnts_n[NMFD_MESH_CUBATURE_REFERENCE_ELEM_TYPES_N][max_order+1];
    T       weights[NMFD_MESH_CUBATURE_REFERENCE_ELEM_TYPES_N][max_order+1][max_pnts_n];
    vec_t       pnts[NMFD_MESH_CUBATURE_REFERENCE_ELEM_TYPES_N][max_order+1][max_pnts_n];*/
    elem_cubature_t cubatures[NMFD_MESH_CUBATURE_REFERENCE_ELEM_TYPES_N - 1];

    /// NOTE high order element types are remapped to their primary (linear) counterparts
    /// (cubatures table stores rules for primary types 1..6: line, triangle, quad, tetra, hexa, prism)
    __DEVICE_TAG__ const elem_cubature_t &get_elem_cubature( int elem_type ) const
    {
        return cubatures[get_gmsh_primary_elem_type( elem_type ) - 1];
    }
    __DEVICE_TAG__ unsigned char get_pnts_n( int elem_type, unsigned char order ) const
    {
        return cubatures[get_gmsh_primary_elem_type( elem_type ) - 1].pnts_n[order];
    }
    __DEVICE_TAG__ T get_weight( int elem_type, unsigned char order, unsigned char pnt_i ) const
    {
        return cubatures[get_gmsh_primary_elem_type( elem_type ) - 1].weights[order][pnt_i];
    }
    //several interfaces to get cubature points coordinates
    __DEVICE_TAG__ const vec_t &get_pnt( int elem_type, unsigned char order, unsigned char pnt_i ) const
    {
        return cubatures[get_gmsh_primary_elem_type( elem_type ) - 1].pnts[order][pnt_i];
    }
    __DEVICE_TAG__ void get_pnt( int elem_type, unsigned char order, unsigned char pnt_i, vec_t &res ) const
    {
        res = cubatures[get_gmsh_primary_elem_type( elem_type ) - 1].pnts[order][pnt_i];
    }
    __DEVICE_TAG__ T get_pnt( int elem_type, unsigned char order, unsigned char pnt_i, unsigned char j ) const
    {
        return cubatures[get_gmsh_primary_elem_type( elem_type ) - 1].pnts[order][pnt_i][j];
    }


    cubature_reference()
    {
        //fill data
        /*cubatures[2].__init_triangle();
        cubatures[3].__init_quad();
        cubatures[4].__init_tetrahedron();
        cubatures[5].__init_hexahedron();
        cubatures[6].__init_prism();*/
        /// NOTE table indexed by primary elem type - 1 (see get_gmsh_primary_elem_type)
        cubatures[0].__init_line();
        cubatures[1].__init_triangle();
        cubatures[2].__init_quad();
        cubatures[3].__init_tetrahedron();
        cubatures[4].__init_hexahedron();
        cubatures[5].__init_prism();
        //TODO other types
    }
};

} /// namespace mesh
} /// namespace nmfd

#endif
