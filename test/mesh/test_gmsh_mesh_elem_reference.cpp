// Host self-checks for nmfd/mesh/gmsh_mesh_elem_reference.h:
// - second order element tables for types 9 (6-node tri) and 11 (10-node tet)
//   against vendored gmsh source-of-truth tables (MTetrahedron.h, MTriangle.h);
// - P2 nodal shape funcs (partition of unity, Kronecker delta, finite-difference derivatives);
// - ref_to_phys affine map reproduction (straight geometry assumption);
// - ref_to_phys_jacob_det: type-11 reference volume via cubature ~ 1/6, signedness,
//   sign/value parity with the type-4 affine path (matters for curved-geometry step);
// - type-9 surface metric sanity;
// - type-4 face winding fix (faces_tetra), type-2 edge tables, line types 1/8,
//   get_primary_elem_type mapping.
// No gtest here on purpose (framework migration is a separate task), see test/detail/Makefile style.

#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

#include <nmfd/mesh/gmsh_mesh_elem_reference.h>
#include <nmfd/mesh/cubature_reference.h>

namespace
{

using elem_ref_t = nmfd::mesh::gmsh_mesh_elem_reference<double, 3>;
using vec_t      = elem_ref_t::vec;
using cubature_t = nmfd::mesh::cubature_reference<4, double, 3>;

int failures = 0;

void check( bool cond, const char *name )
{
    if ( !cond )
    {
        ++failures;
        std::printf( "FAIL %s\n", name );
    }
}

void check_close( double val, double expected, double tol, const char *name )
{
    if ( !( std::fabs( val - expected ) <= tol ) )
    {
        ++failures;
        std::printf( "FAIL %s: |%.17g - %.17g| > %.17g\n", name, val, expected, tol );
    }
}

void check_vec_close( const vec_t &v, const vec_t &expected, double tol, const char *name )
{
    for ( int j = 0; j < 3; ++j )
        if ( !( std::fabs( v[j] - expected[j] ) <= tol ) )
        {
            ++failures;
            std::printf( "FAIL %s: component %d: |%.17g - %.17g| > %.17g\n", name, j, v[j], expected[j],
                         tol );
        }
}

//gmsh source-of-truth tables (contrib/gmsh/src/geo/MTetrahedron.h, MTriangle.h)
const int faces_tetra[4][3] = { { 0, 2, 1 }, { 0, 1, 3 }, { 0, 3, 2 }, { 3, 1, 2 } };
const int edges_tetra[6][2] = { { 0, 1 }, { 1, 2 }, { 2, 0 }, { 3, 0 }, { 3, 2 }, { 3, 1 } };
const int edges_tri[3][2]   = { { 0, 1 }, { 1, 2 }, { 2, 0 } };

//Valid TRI6 slot orderings of [c0, c1, c2, m01, m12, m20] (corner nodes first, mid-edge
//nodes following the corner cycle): identity, rotation (even corner-part parity), reversal
//(odd corner-part parity - the plan's example pi = (1 2)(3 5); the full 6-node parity is
//always even, D3 subset A6).
const int tri6_orderings[3][6] = {
    { 0, 1, 2, 3, 4, 5 },
    { 1, 2, 0, 4, 5, 3 },
    { 0, 2, 1, 5, 4, 3 },
};

vec_t midpoint( const vec_t &a, const vec_t &b )
{
    return vec_t( .5 * ( a[0] + b[0] ), .5 * ( a[1] + b[1] ), .5 * ( a[2] + b[2] ) );
}

vec_t ref_vert( const elem_ref_t &ref, int elem_type, int i )
{
    return ref.get_vert( elem_type, i );
}

//Physical nodes of face f of a straight tet (identity physical map) in the element-local
//face_verts[11][f] order
void face_nodes_11( const elem_ref_t &ref, int f, vec_t *nodes )
{
    int fvn = ref.get_face_verts_n( 11, f );
    for ( int v = 0; v < fvn; ++v )
        nodes[v] = ref_vert( ref, 11, ref.get_face_vert_i( 11, f, v ) );
}

struct affine_map_t
{
    double a[3][3];
    double b[3];

    vec_t operator()( const vec_t &p ) const
    {
        return vec_t( a[0][0] * p[0] + a[0][1] * p[1] + a[0][2] * p[2] + b[0],
                      a[1][0] * p[0] + a[1][1] * p[1] + a[1][2] * p[2] + b[1],
                      a[2][0] * p[0] + a[2][1] * p[1] + a[2][2] * p[2] + b[2] );
    }
};

struct rng_t
{
    std::mt19937                 gen{ 42u };
    std::uniform_real_distribution<double> u01{ 0., 1. };
};

vec_t random_tet_pnt( rng_t &rng )
{
    double u, v, w;
    do
    {
        u = rng.u01( rng.gen );
        v = rng.u01( rng.gen );
        w = rng.u01( rng.gen );
    } while ( u + v + w >= 1. );
    return vec_t( u, v, w );
}

vec_t random_tri_pnt( rng_t &rng )
{
    double u, v;
    do
    {
        u = rng.u01( rng.gen );
        v = rng.u01( rng.gen );
    } while ( u + v >= 1. );
    return vec_t( u, v, 0. );
}

void test_counts_and_line_chain( const elem_ref_t &ref )
{
    //2-node line
    check( ref.get_faces_n( 1 ) == 0, "type 1 faces_n == 0" );
    check( ref.get_verts_n( 1 ) == 2, "type 1 verts_n == 2" );
    check( ref.get_prim_verts_n( 1 ) == 2, "type 1 prim_verts_n == 2" );
    check_vec_close( ref_vert( ref, 1, 0 ), vec_t( -1., 0., 0. ), 1e-15, "type 1 vert 0" );
    check_vec_close( ref_vert( ref, 1, 1 ), vec_t( 1., 0., 0. ), 1e-15, "type 1 vert 1" );
    //3-node line
    check( ref.get_faces_n( 8 ) == 0, "type 8 faces_n == 0" );
    check( ref.get_verts_n( 8 ) == 3, "type 8 verts_n == 3" );
    check( ref.get_prim_verts_n( 8 ) == 2, "type 8 prim_verts_n == 2" );
    check_vec_close( ref_vert( ref, 8, 2 ), vec_t( 0., 0., 0. ), 1e-15, "type 8 mid vert" );
    //triangle edge tables (faces-as-edges convention)
    check( ref.get_faces_n( 2 ) == 3, "type 2 faces_n == 3" );
    for ( int f = 0; f < 3; ++f )
    {
        char name[128];
        std::snprintf( name, sizeof( name ), "type 2 face %d is 2-node line", f );
        check( ref.get_face_elem_type( 2, f ) == 1, name );
        std::snprintf( name, sizeof( name ), "type 2 face %d verts_n == 2", f );
        check( ref.get_face_verts_n( 2, f ) == 2, name );
        std::snprintf( name, sizeof( name ), "type 2 face %d prim_verts_n == 2", f );
        check( ref.get_face_prim_verts_n( 2, f ) == 2, name );
        for ( int v = 0; v < 2; ++v )
        {
            std::snprintf( name, sizeof( name ), "type 2 face %d vert %d == edges_tri", f, v );
            check( ref.get_face_vert_i( 2, f, v ) == edges_tri[f][v], name );
            std::snprintf( name, sizeof( name ), "type 2 face %d prim vert %d == edges_tri", f, v );
            check( ref.get_face_prim_vert_i( 2, f, v ) == edges_tri[f][v], name );
        }
    }
}

void test_type11_tables( const elem_ref_t &ref )
{
    check( ref.get_faces_n( 11 ) == 4, "type 11 faces_n == 4" );
    check( ref.get_verts_n( 11 ) == 10, "type 11 verts_n == 10" );
    check( ref.get_prim_verts_n( 11 ) == 4, "type 11 prim_verts_n == 4" );
    //primary verts == type 4 verts
    for ( int i = 0; i < 4; ++i )
    {
        char name[128];
        std::snprintf( name, sizeof( name ), "type 11 prim vert %d == type 4 vert", i );
        check_vec_close( ref.get_prim_vert( 11, i ), ref_vert( ref, 4, i ), 1e-15, name );
    }
    //mid-edge node n = 4 + i follows edges_tetra[i]
    for ( int e = 0; e < 6; ++e )
    {
        char name[128];
        std::snprintf( name, sizeof( name ), "type 11 vert %d == midpoint of edges_tetra[%d]", 4 + e, e );
        check_vec_close( ref_vert( ref, 11, 4 + e ),
                         midpoint( ref_vert( ref, 11, edges_tetra[e][0] ), ref_vert( ref, 11, edges_tetra[e][1] ) ),
                         1e-15, name );
    }
    for ( int f = 0; f < 4; ++f )
    {
        char name[128];
        std::snprintf( name, sizeof( name ), "type 11 face %d is type 9", f );
        check( ref.get_face_elem_type( 11, f ) == 9, name );
        std::snprintf( name, sizeof( name ), "type 11 face %d verts_n == 6", f );
        check( ref.get_face_verts_n( 11, f ) == 6, name );
        std::snprintf( name, sizeof( name ), "type 11 face %d prim_verts_n == 3", f );
        check( ref.get_face_prim_verts_n( 11, f ) == 3, name );
        //corners == faces_tetra
        for ( int v = 0; v < 3; ++v )
        {
            std::snprintf( name, sizeof( name ), "type 11 face %d corner %d == faces_tetra", f, v );
            check( ref.get_face_vert_i( 11, f, v ) == faces_tetra[f][v], name );
            std::snprintf( name, sizeof( name ), "type 11 face %d prim vert %d == faces_tetra", f, v );
            check( ref.get_face_prim_vert_i( 11, f, v ) == faces_tetra[f][v], name );
        }
        //mid-edge node triple: node on face edge (corner_k, corner_k+1), cf. MTetrahedron10::getFaceVertices
        for ( int k = 0; k < 3; ++k )
        {
            int ca    = ref.get_face_vert_i( 11, f, k );
            int cb    = ref.get_face_vert_i( 11, f, ( k + 1 ) % 3 );
            int mid_n = ref.get_face_vert_i( 11, f, 3 + k );
            std::snprintf( name, sizeof( name ), "type 11 face %d mid node %d == midpoint of face edge (%d,%d)", f,
                           mid_n, ca, cb );
            check_vec_close( ref_vert( ref, 11, mid_n ),
                             midpoint( ref_vert( ref, 11, ca ), ref_vert( ref, 11, cb ) ), 1e-15, name );
        }
    }
}

void test_type9_tables( const elem_ref_t &ref )
{
    check( ref.get_faces_n( 9 ) == 3, "type 9 faces_n == 3" );
    check( ref.get_verts_n( 9 ) == 6, "type 9 verts_n == 6" );
    check( ref.get_prim_verts_n( 9 ) == 3, "type 9 prim_verts_n == 3" );
    for ( int i = 0; i < 3; ++i )
    {
        char name[128];
        std::snprintf( name, sizeof( name ), "type 9 prim vert %d == type 2 vert", i );
        check_vec_close( ref.get_prim_vert( 9, i ), ref_vert( ref, 2, i ), 1e-15, name );
    }
    //mid-edge ref coords per MTriangle6
    check_vec_close( ref_vert( ref, 9, 3 ), vec_t( .5, 0., 0. ), 1e-15, "type 9 vert 3 == (.5,0,0)" );
    check_vec_close( ref_vert( ref, 9, 4 ), vec_t( .5, .5, 0. ), 1e-15, "type 9 vert 4 == (.5,.5,0)" );
    check_vec_close( ref_vert( ref, 9, 5 ), vec_t( 0., .5, 0. ), 1e-15, "type 9 vert 5 == (0,.5,0)" );
    //faces-as-edges convention
    for ( int f = 0; f < 3; ++f )
    {
        char name[128];
        std::snprintf( name, sizeof( name ), "type 9 face %d is 3-node line", f );
        check( ref.get_face_elem_type( 9, f ) == 8, name );
        std::snprintf( name, sizeof( name ), "type 9 face %d verts_n == 3", f );
        check( ref.get_face_verts_n( 9, f ) == 3, name );
        std::snprintf( name, sizeof( name ), "type 9 face %d prim_verts_n == 2", f );
        check( ref.get_face_prim_verts_n( 9, f ) == 2, name );
        for ( int v = 0; v < 2; ++v )
        {
            std::snprintf( name, sizeof( name ), "type 9 face %d vert %d == edges_tri", f, v );
            check( ref.get_face_vert_i( 9, f, v ) == edges_tri[f][v], name );
            std::snprintf( name, sizeof( name ), "type 9 face %d prim vert %d == edges_tri", f, v );
            check( ref.get_face_prim_vert_i( 9, f, v ) == edges_tri[f][v], name );
        }
        int mid_n = ref.get_face_vert_i( 9, f, 2 );
        std::snprintf( name, sizeof( name ), "type 9 face %d mid node == midpoint of edges_tri[%d]", f, f );
        check( mid_n == 3 + f, name );
        check_vec_close( ref_vert( ref, 9, mid_n ),
                         midpoint( ref_vert( ref, 9, edges_tri[f][0] ), ref_vert( ref, 9, edges_tri[f][1] ) ), 1e-15,
                         name );
    }
}

void test_type4_winding( const elem_ref_t &ref )
{
    for ( int f = 0; f < 4; ++f )
        for ( int v = 0; v < 3; ++v )
        {
            char name[128];
            std::snprintf( name, sizeof( name ), "type 4 face %d vert %d == faces_tetra (winding fix)", f, v );
            check( ref.get_face_vert_i( 4, f, v ) == faces_tetra[f][v], name );
            std::snprintf( name, sizeof( name ), "type 4 face %d prim vert %d == faces_tetra (winding fix)", f, v );
            check( ref.get_face_prim_vert_i( 4, f, v ) == faces_tetra[f][v], name );
        }
}

void test_shape_funcs( const elem_ref_t &ref, rng_t &rng )
{
    const int types[2] = { 11, 9 };
    for ( int t : types )
    {
        int verts_num = ref.get_verts_n( t );
        //Kronecker delta at all nodes
        for ( int i = 0; i < verts_num; ++i )
            for ( int j = 0; j < verts_num; ++j )
            {
                char name[128];
                std::snprintf( name, sizeof( name ), "type %d N_%d(node %d) == delta", t, i, j );
                check_close( ref.shape_func( t, i, ref_vert( ref, t, j ) ), i == j ? 1. : 0., 1e-14, name );
            }
        //partition of unity at nodes, centroid and random interior points
        std::vector<vec_t> pnts;
        for ( int i = 0; i < verts_num; ++i )
            pnts.push_back( ref_vert( ref, t, i ) );
        pnts.push_back( t == 11 ? vec_t( 1. / 3., 1. / 3., 1. / 3. ) : vec_t( 1. / 3., 1. / 3., 0. ) );
        for ( int n = 0; n < 20; ++n )
            pnts.push_back( t == 11 ? random_tet_pnt( rng ) : random_tri_pnt( rng ) );
        for ( size_t p = 0; p < pnts.size(); ++p )
        {
            double sum = 0.;
            for ( int i = 0; i < verts_num; ++i )
                sum += ref.shape_func( t, i, pnts[p] );
            char name[128];
            std::snprintf( name, sizeof( name ), "type %d partition of unity at pnt %d", t, (int) p );
            check_close( sum, 1., 1e-13, name );
        }
        //derivatives via central finite differences
        const double h = 1e-6;
        for ( int n = 0; n < 10; ++n )
        {
            vec_t p = t == 11 ? random_tet_pnt( rng ) : random_tri_pnt( rng );
            for ( int i = 0; i < verts_num; ++i )
                for ( int j = 0; j < 3; ++j )
                {
                    vec_t ph = p, pm = p;
                    ph[j] += h;
                    pm[j] -= h;
                    double fd = ( ref.shape_func( t, i, ph ) - ref.shape_func( t, i, pm ) ) / ( 2. * h );
                    char  name[128];
                    std::snprintf( name, sizeof( name ), "type %d dN_%d/d%d ~ finite difference", t, i, j );
                    check_close( ref.shape_func_der( t, i, p, j ), fd, 1e-9, name );
                }
        }
    }
}

void test_ref_to_phys( const elem_ref_t &ref, rng_t &rng )
{
    affine_map_t map{ { { 2., .5, 0. }, { -.25, 1.5, .5 }, { 1., .75, 3. } }, { 1., -2., .5 } };

    //type 11: P2 interpolation reproduces affine maps exactly for straight elements
    vec_t nodes11[10];
    for ( int i = 0; i < 10; ++i )
        nodes11[i] = map( ref_vert( ref, 11, i ) );
    for ( int n = 0; n < 10; ++n )
    {
        vec_t  p = random_tet_pnt( rng );
        vec_t  res;
        ref.ref_to_phys( 11, nodes11, p, res );
        char name[128];
        std::snprintf( name, sizeof( name ), "type 11 ref_to_phys reproduces affine map at pnt %d", n );
        check_vec_close( res, map( p ), 1e-12, name );
    }
    //also at nodes themselves
    for ( int i = 0; i < 10; ++i )
    {
        vec_t res;
        ref.ref_to_phys( 11, nodes11, ref_vert( ref, 11, i ), res );
        char name[128];
        std::snprintf( name, sizeof( name ), "type 11 ref_to_phys node %d", i );
        check_vec_close( res, nodes11[i], 1e-12, name );
    }

    //type 9 (planar, 3rd ref component ignored)
    vec_t nodes9[6];
    for ( int i = 0; i < 6; ++i )
        nodes9[i] = map( ref_vert( ref, 9, i ) );
    for ( int n = 0; n < 10; ++n )
    {
        vec_t p = random_tri_pnt( rng );
        vec_t res;
        ref.ref_to_phys( 9, nodes9, p, res );
        char name[128];
        std::snprintf( name, sizeof( name ), "type 9 ref_to_phys reproduces affine map at pnt %d", n );
        check_vec_close( res, map( p ), 1e-12, name );
    }
}

void test_jacob_det( const elem_ref_t &ref, rng_t &rng )
{
    cubature_t cub;

    //type 4 order-4 cubature weights sum to reference tet volume 1/6
    double wsum = 0.;
    int    pn   = cub.get_pnts_n( 4, 4 );
    for ( int i = 0; i < pn; ++i )
        wsum += cub.get_weight( 4, 4, i );
    check_close( wsum, 1. / 6., 1e-13, "type 4 order-4 cubature weights sum == 1/6" );

    //type-11 map of its own reference nodes is identity -> det_J == 1 pointwise,
    //reference volume via cubature == 1/6, and det_J == type-4 det_J (sign and value parity
    //with the affine path)
    vec_t nodes11[10];
    for ( int i = 0; i < 10; ++i )
        nodes11[i] = ref_vert( ref, 11, i );
    vec_t nodes4[4];
    for ( int i = 0; i < 4; ++i )
        nodes4[i] = ref_vert( ref, 4, i );
    double vol = 0.;
    for ( int i = 0; i < pn; ++i )
    {
        vec_t pnt   = cub.get_pnt( 4, 4, i );
        double det11 = ref.ref_to_phys_jacob_det( 11, nodes11, pnt );
        double det4  = ref.ref_to_phys_jacob_det( 4, nodes4, pnt );
        char  name[128];
        std::snprintf( name, sizeof( name ), "type 11 det_J == 1 (identity embedding) at pnt %d", i );
        check_close( det11, 1., 1e-13, name );
        std::snprintf( name, sizeof( name ), "type 11 det_J == type 4 det_J at pnt %d", i );
        check_close( det11, det4, 1e-13, name );
        vol += cub.get_weight( 4, 4, i ) * det11;
    }
    check_close( vol, 1. / 6., 1e-13, "type 11 reference volume via jacob_det * cubature == 1/6" );

    //signed determinant: inverted element gives negative det_J (both for type 4 and type 11);
    //inverted type-11 node set = swapped corners + mid-edge nodes recomputed from the
    //swapped topology (as gmsh writes them), i.e. still a straight element
    vec_t inv11[10];
    inv11[0] = ref_vert( ref, 4, 0 );
    inv11[1] = ref_vert( ref, 4, 2 );
    inv11[2] = ref_vert( ref, 4, 1 );
    inv11[3] = ref_vert( ref, 4, 3 );
    for ( int e = 0; e < 6; ++e )
        inv11[4 + e] = midpoint( inv11[edges_tetra[e][0] ], inv11[edges_tetra[e][1] ] );
    vec_t  p_cent( .25, .25, .25 );
    double det_inv11 = ref.ref_to_phys_jacob_det( 11, inv11, p_cent );
    check_close( det_inv11, -1., 1e-12, "type 11 det_J is signed (inverted element ~ -1)" );
    vec_t  inv4[4];
    inv4[0] = ref_vert( ref, 4, 0 );
    inv4[1] = ref_vert( ref, 4, 2 );
    inv4[2] = ref_vert( ref, 4, 1 );
    inv4[3] = ref_vert( ref, 4, 3 );
    double det_inv4 = ref.ref_to_phys_jacob_det( 4, inv4, p_cent );
    check_close( det_inv4, -1., 1e-12, "type 4 det_J is signed (inverted element ~ -1)" );
    check( det_inv11 < 0. && det_inv4 < 0., "inverted det_J sign parity type 4 vs type 11" );
    double det_inv_parity = ref.ref_to_phys_jacob_det( 11, inv11, p_cent ) -
                            ref.ref_to_phys_jacob_det( 4, inv4, p_cent );
    check_close( det_inv_parity, 0., 1e-13, "type 11 det_J == type 4 det_J on inverted element" );

    (void) rng;
}

void test_type9_surface_metric( const elem_ref_t &ref )
{
    cubature_t cub;

    //type 2 order-4 cubature weights sum to reference triangle area 0.5
    //(known table drift ~5e-15, hence tolerance 1e-13)
    double wsum = 0.;
    int    pn   = cub.get_pnts_n( 2, 4 );
    for ( int i = 0; i < pn; ++i )
        wsum += cub.get_weight( 2, 4, i );
    check_close( wsum, .5, 1e-13, "type 2 order-4 cubature weights sum == 0.5" );

    //reference tri6 embedded into z = 0 plane -> metric integral == reference area 0.5
    vec_t nodes9[6];
    for ( int i = 0; i < 6; ++i )
        nodes9[i] = ref_vert( ref, 9, i );
    double area = 0.;
    double area_scaled = 0.;
    for ( int i = 0; i < pn; ++i )
    {
        vec_t pnt = cub.get_pnt( 2, 4, i );
        area += cub.get_weight( 2, 4, i ) * ref.ref_to_phys_jacob_det( 9, nodes9, pnt );
        //linearly scaled by (2, 3, 1) in-plane -> area == 0.5 * 6
        vec_t nodes_s[6];
        for ( int n = 0; n < 6; ++n )
            nodes_s[n] = vec_t( 2. * nodes9[n][0], 3. * nodes9[n][1], 0. );
        area_scaled += cub.get_weight( 2, 4, i ) * ref.ref_to_phys_jacob_det( 9, nodes_s, pnt );
    }
    check_close( area, .5, 1e-13, "type 9 surface metric integral (identity plane embedding) == 0.5" );
    check_close( area_scaled, 3., 1e-12, "type 9 surface metric integral (scaled by 2x3) == 3" );
}

void test_primary_map_and_is_3d( const elem_ref_t &ref )
{
    check( ref.get_primary_elem_type( 8 ) == 1, "get_primary_elem_type(8) == 1" );
    check( ref.get_primary_elem_type( 9 ) == 2, "get_primary_elem_type(9) == 2" );
    check( ref.get_primary_elem_type( 10 ) == 3, "get_primary_elem_type(10) == 3" );
    check( ref.get_primary_elem_type( 11 ) == 4, "get_primary_elem_type(11) == 4" );
    check( ref.get_primary_elem_type( 12 ) == 5, "get_primary_elem_type(12) == 5" );
    for ( int t = 1; t <= 7; ++t )
    {
        char name[128];
        std::snprintf( name, sizeof( name ), "get_primary_elem_type(%d) is identity", t );
        check( ref.get_primary_elem_type( t ) == t, name );
    }
    check( ref.get_primary_elem_type( 16 ) == 16, "get_primary_elem_type(16) is identity (not mapped yet)" );

    check( !ref.is_3d( 2 ), "is_3d(2) == false" );
    check( !ref.is_3d( 3 ), "is_3d(3) == false" );
    check( !ref.is_3d( 9 ), "is_3d(9) == false" );
    check( ref.is_3d( 4 ), "is_3d(4) == true" );
    check( ref.is_3d( 5 ), "is_3d(5) == true" );
    check( ref.is_3d( 6 ), "is_3d(6) == true" );
    check( ref.is_3d( 11 ), "is_3d(11) == true" );
    check( ref.is_3d( 12 ), "is_3d(12) == true" );
    check( ref.is_2d( 9 ), "is_2d(9) == true" );
    check( ref.is_2d( 10 ), "is_2d(10) == true" );
    check( !ref.is_2d( 11 ), "is_2d(11) == false" );
    check( !ref.is_2d( 12 ), "is_2d(12) == false" );
}

void test_face_nodes_perm( const elem_ref_t &ref )
{
    //expected single-int codes of the 3 valid D3 orderings (see calc's doc comment):
    //identity -> 0; rotation (corner part even) -> non-negative; reversal -> negative
    const int expect_code[3] = { 0, 2, -3 };

    for ( int f = 0; f < 4; ++f )
    {
        int   fvn    = ref.get_face_verts_n( 11, f );
        int   prim_n = ref.get_face_prim_verts_n( 11, f );
        vec_t set1[6], set1_prim[elem_ref_t::face_max_prim_verts_n];
        face_nodes_11( ref, f, set1 );
        for ( int v = 0; v < prim_n; ++v )
            set1_prim[v] = set1[v]; //corners lead the layout

        for ( int o = 0; o < 3; ++o )
        {
            vec_t set2[6], set2_prim[elem_ref_t::face_max_prim_verts_n], res[6];
            for ( int i = 0; i < fvn; ++i )
                set2[i] = set1[tri6_orderings[o][i]];
            for ( int v = 0; v < prim_n; ++v )
                set2_prim[v] = set2[v];

            int perm;
            ref.calc_face_nodes_perm( 9, set1_prim, set2_prim, perm );
            char name[128];
            std::snprintf( name, sizeof( name ), "face %d order %d: code == %d", f, o, expect_code[o] );
            check( perm == expect_code[o], name );

            ref.apply_face_nodes_perm( 9, set1, perm, res );
            for ( int i = 0; i < fvn; ++i )
            {
                std::snprintf( name, sizeof( name ), "face %d order %d: apply(set1, code)[%d] == set2[%d]", f, o, i,
                             i );
                check( res[i] == set2[i], name );
            }
        }

        //mismatch: set2 anchored at set1[0] is perturbed -> no bitwise-equal node for
        //set1[0] in set2 (the algorithm anchors on set1[0] only) -> the error code
        vec_t set2_bad[6], set2_bad_prim[elem_ref_t::face_max_prim_verts_n];
        for ( int i = 0; i < fvn; ++i )
            set2_bad[i] = set1[i];
        set2_bad[0][0] += 1e-3;
        for ( int v = 0; v < prim_n; ++v )
            set2_bad_prim[v] = set2_bad[v];
        int perm_bad;
        ref.calc_face_nodes_perm( 9, set1_prim, set2_bad_prim, perm_bad );
        char name[128];
        std::snprintf( name, sizeof( name ), "face %d mismatch: code == numeric_limits<int>::max()", f );
        check( perm_bad == std::numeric_limits<int>::max(), name );
    }
}

void test_face_perm_parity_rule( const elem_ref_t &ref )
{
    //the code SIGN is the orientation rule (pins the producer's flip_normal flag):
    //rotations (orientation-preserving, normal kept) -> code >= 0, reflections (normal
    //flipped) -> code < 0. For D3 the sign coincides with the corner-part parity of the
    //ordering (even <=> rotation, odd <=> reversal); the full 6-node permutation is always
    //even (D3 subset A6). The coincidence is D3-specific - the sign rule is valid for any
    //Dn (a 4-cycle of quad corners is an odd permutation but orientation-preserving).
    for ( int f = 0; f < 4; ++f )
    {
        int   prim_n = ref.get_face_prim_verts_n( 11, f );
        vec_t set1[6], set1_prim[elem_ref_t::face_max_prim_verts_n];
        face_nodes_11( ref, f, set1 );
        for ( int v = 0; v < prim_n; ++v )
            set1_prim[v] = set1[v];

        for ( int o = 0; o < 3; ++o )
        {
            vec_t set2[6], set2_prim[elem_ref_t::face_max_prim_verts_n];
            for ( int i = 0; i < 6; ++i )
                set2[i] = set1[tri6_orderings[o][i]];
            for ( int v = 0; v < prim_n; ++v )
                set2_prim[v] = set2[v];
            int perm;
            ref.calc_face_nodes_perm( 9, set1_prim, set2_prim, perm );

            int corner_parity = 0;
            for ( int a = 0; a < prim_n; ++a )
                for ( int b = a + 1; b < prim_n; ++b )
                    if ( tri6_orderings[o][a] > tri6_orderings[o][b] )
                        ++corner_parity;
            bool is_reverse = ( corner_parity & 1 ) != 0;

            char name[128];
            std::snprintf( name, sizeof( name ), "face %d order %d: code sign %s reversal", f, o,
                           is_reverse ? "< 0 (reflection)" : ">= 0 (rotation)" );
            check( ( perm < 0 ) == is_reverse, name );
        }
    }
}

void test_face_perm_lifting_identity( const elem_ref_t &ref )
{
    cubature_t cub;

    //straight tet, identity physical map: physical nodes == reference nodes
    //(the identity holds for any affine map - both sides commute with it)
    vec_t nodes11[10];
    for ( int i = 0; i < 10; ++i )
        nodes11[i] = ref_vert( ref, 11, i );

    for ( int f = 0; f < 4; ++f )
    {
        int   fvn = ref.get_face_verts_n( 11, f );
        vec_t L[6], R[6], C[6], R2[6];
        face_nodes_11( ref, f, L );
        ref.get_face_verts( 11, f, R );   //reference coords of the L ordering

        for ( int o = 0; o < 3; ++o )
        {
            for ( int i = 0; i < fvn; ++i )
                C[i] = L[tri6_orderings[o][i]];
            int perm;
            //full arrays passed - calc reads the primary prefixes (corners lead both lists)
            ref.calc_face_nodes_perm( 9, L, C, perm );
            ref.apply_face_nodes_perm( 9, R, perm, R2 );  //R2 in the canonical ordering

            //type-2 order-4 cubature points on the reference triangle (3rd component is 0)
            int pnts_n = cub.get_pnts_n( 2, 4 );
            for ( int p = 0; p < pnts_n; ++p )
            {
                vec_t face_ref = cub.get_pnt( 2, 4, p );
                vec_t elem_loc;
                ref.ref_to_phys( 9, R2, face_ref, elem_loc );

                //map_e(elem_loc) == g_pnt: the type-11 element map at the lifted element
                //reference coords == the canonical face map at face_ref
                vec_t lifted, canonical;
                ref.ref_to_phys( 11, nodes11, elem_loc, lifted );
                ref.ref_to_phys( 9, C, face_ref, canonical );

                char name[128];
                std::snprintf( name, sizeof( name ), "face %d order %d pnt %d: lifting identity", f, o, p );
                check_vec_close( lifted, canonical, 1e-12, name );
            }
        }
    }
}

void test_face_normal_orientation( const elem_ref_t &ref )
{
    vec_t nodes11[10];
    for ( int i = 0; i < 10; ++i )
        nodes11[i] = ref_vert( ref, 11, i );
    vec_t elem_center( .25, .25, .25 );   //centroid of the reference tet

    for ( int f = 0; f < 4; ++f )
    {
        vec_t face_vertexes[6];
        face_nodes_11( ref, f, face_vertexes );

        vec_t bary_ref( 1. / 3., 1. / 3., 0. );
        vec_t n = ref.embedded_elem_norm( 9, face_vertexes, bary_ref );
        n /= n.norm2();

        //for a straight face the P2 face map is affine, so bary_ref maps to the face centroid
        vec_t face_point;
        ref.ref_to_phys( 9, face_vertexes, bary_ref, face_point );

        char name[128];
        std::snprintf( name, sizeof( name ), "face %d: face_verts winding normal points away from elem center", f );
        check( scalar_prod( n, face_point - elem_center ) > 0., name );
    }
}

} /// namespace

int main()
{
    elem_ref_t ref;
    rng_t      rng;

    test_counts_and_line_chain( ref );
    test_type11_tables( ref );
    test_type9_tables( ref );
    test_type4_winding( ref );
    test_shape_funcs( ref, rng );
    test_ref_to_phys( ref, rng );
    test_jacob_det( ref, rng );
    test_type9_surface_metric( ref );
    test_primary_map_and_is_3d( ref );
    test_face_nodes_perm( ref );
    test_face_perm_parity_rule( ref );
    test_face_perm_lifting_identity( ref );
    test_face_normal_orientation( ref );

    if ( failures != 0 )
    {
        std::printf( "tests FAILED, failures = %d\n", failures );
    }
    else
    {
        std::printf( "tests PASSED\n" );
    }

    return failures ? 1 : 0;
}
