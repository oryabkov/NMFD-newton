#ifndef __BOUNDARY_H__
#define __BOUNDARY_H__

#include <iostream>
#include <stdexcept>
#include <string>

#include <scfd/utils/device_tag.h>
#include <scfd/utils/scalar_traits.h>
#include <scfd/static_vec/vec.h>

#include "physics_defaults.h"

#ifdef NMFD_ENABLE_NLOHMANN
#include <nlohmann/json.hpp>
#endif

namespace tests
{

template <class VectorSpace>
class boundary_cond
{
public:
    static const int dim        = VectorSpace::dim;
    static const int tensor_dim = VectorSpace::tensor_dim;

    using scalar_type  = typename VectorSpace::scalar_type;
    using vector_type  = typename VectorSpace::vector_type;
    using tensor_type  = scfd::static_vec::vec<scalar_type, tensor_dim>;

    using idx_nd_type      = typename VectorSpace::idx_nd_type;
    using grid_step_type   = scfd::static_vec::vec<scalar_type, dim>;

    using conditions   = int;
    using st = scfd::utils::scalar_traits<scalar_type>;

public:
    // -1 for dirichlet
    // +1 for neumann
    //  0 for periodic
    //  2 for nonlinear
    conditions left[dim][tensor_dim];   // left  boundary condition
    conditions right[dim][tensor_dim];  // right boundary condition
    scalar_type left_value[dim][tensor_dim]  = {};  // value for left  dirichlet boundary condition (optional)
    scalar_type right_value[dim][tensor_dim] = {};  // value for right dirichlet boundary condition (optional)

public:
    boundary_cond( conditions left[dim][tensor_dim], conditions right[dim][tensor_dim] )
        : gamma_( physics_defaults<scalar_type>::gamma ), cos_theta_( physics_defaults<scalar_type>::cos_theta )
    {
        for ( int j = 0; j < dim; ++j )
        {
            for ( int jj = 0; jj < tensor_dim; ++jj )
            {
                this->left[j][jj] = left[j][jj];
                this->right[j][jj] = right[j][jj];
            }
        }
    }

    boundary_cond( conditions left[dim][tensor_dim], conditions right[dim][tensor_dim], scalar_type gamma, scalar_type cos_theta)
        : boundary_cond(left, right)
    {
        gamma_ = gamma;
        cos_theta_ = cos_theta;
    }

    struct params
    {
        // -1 for dirichlet
        // +1 for neumann
        //  0 for periodic
        //  2 for nonlinear
        conditions left[dim][tensor_dim]  = { { -1, -1 }, { -1, -1 }, { -1, -1 } };
        conditions right[dim][tensor_dim] = { { -1, -1 }, { -1, -1 }, { -1, -1 } };
        scalar_type left_value[dim][tensor_dim]  = { { 0, 0 }, { 0, 0 }, { 0, 0 } };
        scalar_type right_value[dim][tensor_dim] = { { 0, 0 }, { 0, 0 }, { 0, 0 } };
        scalar_type cos_theta = physics_defaults<scalar_type>::cos_theta;
        scalar_type gamma      = physics_defaults<scalar_type>::gamma;

        params( const std::string & = "", const std::string & = "" )
        {
        }
        // Composition from the balancer output: the rank-local table slices the global one.
        params( const conditions left_[dim][tensor_dim], const conditions right_[dim][tensor_dim],
                const scalar_type left_value_[dim][tensor_dim], const scalar_type right_value_[dim][tensor_dim],
                scalar_type gamma_in, scalar_type cos_theta_in )
        {
            for ( int j = 0; j < dim; ++j )
            {
                for ( int jj = 0; jj < tensor_dim; ++jj )
                {
                    left[j][jj]        = left_[j][jj];
                    right[j][jj]       = right_[j][jj];
                    left_value[j][jj]  = left_value_[j][jj];
                    right_value[j][jj] = right_value_[j][jj];
                }
            }
            gamma     = gamma_in;
            cos_theta = cos_theta_in;
        }
#ifdef NMFD_ENABLE_NLOHMANN
        void from_json( const nlohmann::json &j )
        {
            cos_theta = j.value( "cos_theta", cos_theta );
            // Flat number tables, exactly as in the code: "left": [[0, 0], [0, 0], [1, 2]]
            // — per axis, per tensor component.
            if ( j.contains( "left" ) )
            {
                const nlohmann::json &l = j.at( "left" );
                for ( int a = 0; a < dim; ++a )
                    for ( int c = 0; c < tensor_dim; ++c )
                        left[a][c] = l.at( a ).at( c ).get<int>();
            }
            if ( j.contains( "right" ) )
            {
                const nlohmann::json &r = j.at( "right" );
                for ( int a = 0; a < dim; ++a )
                    for ( int c = 0; c < tensor_dim; ++c )
                        right[a][c] = r.at( a ).at( c ).get<int>();
            }
            if ( j.contains( "left_value" ) )
            {
                const nlohmann::json &l = j.at( "left_value" );
                for ( int a = 0; a < dim; ++a )
                    for ( int c = 0; c < tensor_dim; ++c )
                        left_value[a][c] = l.at( a ).at( c ).get<scalar_type>();
            }
            if ( j.contains( "right_value" ) )
            {
                const nlohmann::json &r = j.at( "right_value" );
                for ( int a = 0; a < dim; ++a )
                    for ( int c = 0; c < tensor_dim; ++c )
                        right_value[a][c] = r.at( a ).at( c ).get<scalar_type>();
            }
        }
        nlohmann::json to_json() const
        {
            nlohmann::json left_json  = nlohmann::json::array();
            nlohmann::json right_json = nlohmann::json::array();
            nlohmann::json left_values_json  = nlohmann::json::array();
            nlohmann::json right_values_json = nlohmann::json::array();
            for ( int a = 0; a < dim; ++a )
            {
                left_json.push_back( nlohmann::json::array() );
                right_json.push_back( nlohmann::json::array() );
                left_values_json.push_back( nlohmann::json::array() );
                right_values_json.push_back( nlohmann::json::array() );
                for ( int c = 0; c < tensor_dim; ++c )
                {
                    left_json[a].push_back( left[a][c] );
                    right_json[a].push_back( right[a][c] );
                    left_values_json[a].push_back( left_value[a][c] );
                    right_values_json[a].push_back( right_value[a][c] );
                }
            }
            return { { "left", left_json },
                     { "right", right_json },
                     { "left_value", left_values_json },
                     { "right_value", right_values_json },
                     { "cos_theta", cos_theta },
                     { "gamma", gamma } };
        }
#endif
        void validate_periodic_symmetry() const
        {
            // The balancer represents periodicity per axis, so a one-sided periodic wall
            // cannot be expressed.
            const char *axes[]  = { "x", "y", "z" };
            const char *comps[] = { "psi", "phi" };
            for ( int a = 0; a < dim; ++a )
            {
                for ( int c = 0; c < tensor_dim; ++c )
                {
                    if ( ( left[a][c] == 0 ) != ( right[a][c] == 0 ) )
                        throw std::invalid_argument(
                            std::string( "periodic boundary condition must be symmetric: axis " ) + axes[a] +
                            ", component " + comps[c] );
                }
            }
        }
    };
    using params_hierarchy = params;
    struct utils
    {
        utils() = default;
        template <class BackendT, class VecSpacePtr>
        utils( BackendT &, VecSpacePtr )
        {
        }
    };
    using utils_hierarchy = utils;

    boundary_cond( const utils_hierarchy & = utils_hierarchy(), const params_hierarchy &prm = params_hierarchy() )
    {
        for ( int j = 0; j < dim; ++j )
        {
            for ( int jj = 0; jj < tensor_dim; ++jj )
            {
                left[j][jj]        = prm.left[j][jj];
                right[j][jj]       = prm.right[j][jj];
                left_value[j][jj]  = prm.left_value[j][jj];
                right_value[j][jj] = prm.right_value[j][jj];
            }
        }
        gamma_     = prm.gamma;
        cos_theta_ = prm.cos_theta;
    }

    __DEVICE_TAG__ scalar_type compute_A( scalar_type h_j, scalar_type delta_val ) const
    {
        return delta_val * h_j * cos_theta_ / st::sqrt(2 * gamma_);
    }

    __DEVICE_TAG__ scalar_type compute_D( scalar_type C0, scalar_type A ) const
    {
        // return 1 + A * C0 + A * A;
        return A * A + scalar_type( 2 ) * A * C0 + scalar_type( 1 );
    }


    __DEVICE_TAG__ scalar_type nonlinear_ghost( scalar_type C0, scalar_type A ) const
    {
        if ( st::abs(cos_theta_) < scalar_type( 1e-7 ) )
        {
            return C0;
        }

        scalar_type Cq = st::max( scalar_type( -1 ), st::min( C0, scalar_type( 1 ) ) );
        // scalar_type Cq = C0;

        scalar_type D = compute_D( Cq, A );
        if ( D <= scalar_type( 0 ) )
        {
            #if !defined(PLATFORM_CUDA)
                std::cout << "D <= 0 in nonlinear_ghost" << " C0: " << C0 << " A: " << A << " D: " << D << std::endl;
            #endif
        }

        // return ( -( scalar_type( 2 ) + A * C0 ) + 2 * st::sqrt( D ) ) / A;
        return ( scalar_type( 2 ) * st::sqrt( D ) - A * Cq - scalar_type( 2 ) ) / A;
    }


    __DEVICE_TAG__ scalar_type nonlinear_ghost_coef_linearized( scalar_type C0_lin, scalar_type A ) const
    {
        if ( st::abs(cos_theta_) < scalar_type( 1e-7 ) )
        {
            return scalar_type( 1 );
        }

        scalar_type Cq = st::max( scalar_type( -1 ), st::min( C0_lin, scalar_type( 1 ) ) );
        // scalar_type Cq = C0_lin;

        scalar_type D = compute_D( Cq, A );
        if ( D <= scalar_type( 0 ) )
        {
            #if !defined(PLATFORM_CUDA)
                std::cout << "D <= 0 in nonlinear_ghost_coef_linearized" << " C0: " << C0_lin << " A: " << A << " D: " << D << std::endl;
                // assert();
                // printf();
            #endif
        }

        // D = st::max( D, scalar_type( 1e-14 ) );
        // return scalar_type( 1 ) / st::sqrt( D ) - scalar_type( 1 );

        scalar_type dxdCq = scalar_type( 2 ) / st::sqrt( D ) - scalar_type( 1 );
        if ( C0_lin < scalar_type( -1 ) || C0_lin > scalar_type( 1 ) )
        {
            return scalar_type( 0 );
        }

        return dxdCq;
    }


    // Used only in cahn_hilliard_op. Support only 1 stencil size!!!
    __DEVICE_TAG__ void get_ghost_tensor(
        const vector_type &vector, const idx_nd_type &dom_sz, const idx_nd_type &ghost_idx,
        const grid_step_type &step, tensor_type &res
    ) const
    {
        idx_nd_type internal_idx = ghost_idx;
        grid_step_type scaled_step = step;
        get_internal_idx( ghost_idx, dom_sz, step, internal_idx, scaled_step );

        vector.get_vec( res, internal_idx );

        // TODO: Think how to index values in delta
        // auto delta_ = delta_wrap_.get_vec( internal_idx );
        auto delta_ = 1;

        #pragma unroll
        for ( int j = 0; j < dim; ++j )
        {
            if ( ghost_idx[j] < 0 )
            {
                #pragma unroll
                for ( int jj = 0; jj < tensor_dim; ++jj )
                {
                    if ( left[j][jj] == 0 )
                    {
                        continue; // halo value, already correct
                    }
                    if ( left[j][jj] == 2 )
                    {
                        res[jj] = nonlinear_ghost( res[jj], compute_A( scaled_step[j], delta_ ) );
                    }
                    else if ( left[j][jj] == -1 )
                    {
                        res[jj] = scalar_type( 2 ) * left_value[j][jj] - res[jj];
                    }
                    else
                    {
                        res[jj] *= left[j][jj];
                    }
                }
            }
            else if ( ghost_idx[j] >= dom_sz[j] )
            {
                #pragma unroll
                for ( int jj = 0; jj < tensor_dim; ++jj )
                {
                    if ( right[j][jj] == 0 )
                    {
                        continue; // halo value, already correct
                    }
                    if ( right[j][jj] == 2 )
                    {
                        res[jj] = nonlinear_ghost( res[jj], compute_A( scaled_step[j], delta_ ) );
                    }
                    else if ( right[j][jj] == -1 )
                    {
                        res[jj] = scalar_type( 2 ) * right_value[j][jj] - res[jj];
                    }
                    else
                    {
                        res[jj] *= right[j][jj];
                    }
                }
            }
        }
    }


    // Used for linear operators like jacobi_op, jacobi_pre, prolongator and restrictor
    // Support any stencil size!!!
    __DEVICE_TAG__ void get_ghost_tensor_linearized(
        const vector_type &lin_vector, const vector_type &vector, const idx_nd_type &dom_sz,
        const idx_nd_type &ghost_idx, const grid_step_type &step, tensor_type &res
    ) const
    {
        idx_nd_type internal_idx = ghost_idx;
        grid_step_type scaled_step = step;
        get_internal_idx( ghost_idx, dom_sz, step, internal_idx, scaled_step );

        vector.get_vec( res, internal_idx );

        tensor_type mul = tensor_type::make_ones();
        get_ghost_coef_linearized( lin_vector, dom_sz, ghost_idx, step, mul );

        #pragma unroll
        for ( int j = 0; j < tensor_dim; ++j )
        {
            res[j] *= mul[j];
        }

    }


    __DEVICE_TAG__ void get_ghost_coef_linearized(
        const vector_type &lin_vector, const idx_nd_type &dom_sz, const idx_nd_type &ghost_idx,
        const grid_step_type &step, tensor_type &mul
    ) const
    {
        idx_nd_type internal_idx = ghost_idx;
        grid_step_type scaled_step = step;
        get_internal_idx( ghost_idx, dom_sz, step, internal_idx, scaled_step );

        auto lin_res = lin_vector.get_vec( internal_idx );
        // auto delta_  = delta_wrap_.get_vec( internal_idx );
        auto delta_ = 1;

        #pragma unroll
        for ( int j = 0; j < tensor_dim; ++j )
        {
            mul[j] = 1;
        }

        #pragma unroll
        for ( int j = 0; j < dim; ++j )
        {
            if ( ghost_idx[j] < 0 )
            {
                #pragma unroll
                for ( int jj = 0; jj < tensor_dim; ++jj )
                {
                    if ( left[j][jj] == 0 )
                    {
                        continue; // halo value, already correct
                    }
                    if ( left[j][jj] == 2 )
                    {
                        mul[jj] *= nonlinear_ghost_coef_linearized( lin_res[jj], compute_A( scaled_step[j], delta_ ) );
                    }
                    else
                    {
                        mul[jj] *= left[j][jj];
                    }
                }
            }

            if ( ghost_idx[j] >= dom_sz[j] )
            {
                #pragma unroll
                for ( int jj = 0; jj < tensor_dim; ++jj )
                {
                    if ( right[j][jj] == 0 )
                    {
                        continue; // halo value, already correct
                    }
                    if ( right[j][jj] == 2 )
                    {
                        mul[jj] *= nonlinear_ghost_coef_linearized( lin_res[jj], compute_A( scaled_step[j], delta_ ) );
                    }
                    else
                    {
                        mul[jj] *= right[j][jj];
                    }
                }
            }
        }
    }

    __DEVICE_TAG__ void get_diag_ghost_coef_linearized(
        const vector_type &lin_vector, const idx_nd_type &dom_sz, const idx_nd_type &ghost_idx,
        int axis, bool is_left, const grid_step_type &step, tensor_type &mul
    ) const
    {
        get_ghost_coef_linearized( lin_vector, dom_sz, ghost_idx, step, mul );

        #pragma unroll
        for ( int c = 0; c < tensor_dim; ++c )
        {
            if ( ( is_left ? left[axis][c] : right[axis][c] ) == 0 )
            {
                mul[c] = 0;
            }
        }
    }

    __DEVICE_TAG__ void get_lin_neighbor(
        const vector_type &lin_vector, const idx_nd_type &dom_sz, const idx_nd_type &ghost_idx,
        int axis, bool is_left, const grid_step_type &step, tensor_type &res
    ) const
    {
        tensor_type reflect{};
        get_ghost_tensor( lin_vector, dom_sz, ghost_idx, step, reflect );

        tensor_type halo{};
        lin_vector.get_vec( halo, ghost_idx );

        #pragma unroll
        for ( int c = 0; c < tensor_dim; ++c )
        {
            res[c] = ( ( is_left ? left[axis][c] : right[axis][c] ) == 0 ) ? halo[c] : reflect[c];
        }
    }

    __DEVICE_TAG__ void get_vec_neighbor(
        const vector_type &lin_vector, const vector_type &vector, const idx_nd_type &dom_sz,
        const idx_nd_type &ghost_idx, int axis, bool is_left, const grid_step_type &step, tensor_type &res
    ) const
    {
        tensor_type reflect{};
        get_ghost_tensor_linearized( lin_vector, vector, dom_sz, ghost_idx, step, reflect );

        tensor_type halo{};
        vector.get_vec( halo, ghost_idx );

        #pragma unroll
        for ( int c = 0; c < tensor_dim; ++c )
            res[c] = ( ( is_left ? left[axis][c] : right[axis][c] ) == 0 ) ? halo[c] : reflect[c];
    }

    __DEVICE_TAG__ void get_internal_idx( const idx_nd_type &ghost_idx, const idx_nd_type &dom_sz, const grid_step_type &step, idx_nd_type &internal_idx, grid_step_type &scaled_step) const
    {
        #pragma unroll
        for ( int j = 0; j < dim; ++j )
        {
            if ( ghost_idx[j] < 0 && left[j][0] != 0 )
            {
                internal_idx[j] = -ghost_idx[j] - 1;
                scaled_step[j] = (internal_idx[j] - ghost_idx[j]) * step[j];
            }
            else if ( ghost_idx[j] >= dom_sz[j] && right[j][0] != 0 )
            {
                internal_idx[j] = 2 * dom_sz[j] - ghost_idx[j] - 1;
                scaled_step[j] = (ghost_idx[j] - internal_idx[j]) * step[j];
            }
        }
    }

    __DEVICE_TAG__ void set_gamma( scalar_type gamma )
    {
        gamma_ = gamma;
    }

private:
    // Parameters for nonlinear boundary condition
    scalar_type     gamma_;
    scalar_type     cos_theta_;
};

} // namespace tests

#endif
