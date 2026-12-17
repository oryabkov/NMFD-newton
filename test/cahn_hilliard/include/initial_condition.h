#ifndef __TESTS_CAHN_HILLIARD_INITIAL_CONDITION_H__
#define __TESTS_CAHN_HILLIARD_INITIAL_CONDITION_H__

#include <string>

#include <scfd/static_vec/vec.h>

#include "perlin_noise.h"

#ifdef NMFD_ENABLE_NLOHMANN
#include <nlohmann/json.hpp>
#endif

namespace tests
{

template <class VectorSpace>
struct fill_geometry
{
    using scalar_type    = typename VectorSpace::scalar_type;
    using idx_nd_type    = typename VectorSpace::idx_nd_type;
    using grid_step_type = scfd::static_vec::vec<scalar_type, VectorSpace::dim>;

    grid_step_type step;
    grid_step_type origin = grid_step_type::make_zero();
    idx_nd_type    range;
    idx_nd_type    offset;
};

template <class VectorSpace>
class droplet_ic
{
public:
    using vector_space_type = VectorSpace;
    using scalar_type       = typename VectorSpace::scalar_type;
    using vector_type       = typename VectorSpace::vector_type;
    using view_type         = typename vector_type::view_type;
    using idx_nd_type       = typename VectorSpace::idx_nd_type;
    using grid_step_type    = scfd::static_vec::vec<scalar_type, VectorSpace::dim>;

    struct params
    {
        scalar_type half_size  = scalar_type( 0.25 );
        scalar_type height     = scalar_type( 0.5 );
        scalar_type value       = scalar_type( 0.9 );
        scalar_type background = scalar_type( -0.9 );

        params( const std::string & = "", const std::string & = "" )
        {
        }
#ifdef NMFD_ENABLE_NLOHMANN
        void from_json( const nlohmann::json &j )
        {
            half_size  = j.value( "half_size", half_size );
            height     = j.value( "height", height );
            value      = j.value( "value", value );
            background = j.value( "background", background );
        }
        nlohmann::json to_json() const
        {
            return { { "half_size", half_size },
                     { "height", height },
                     { "value", value },
                     { "background", background } };
        }
#endif
    };
    using params_hierarchy = params;
    using utils_hierarchy  = fill_geometry<VectorSpace>;

    droplet_ic( const utils_hierarchy &utils = utils_hierarchy(), const params_hierarchy &prm = params_hierarchy() ) :
        utils_( utils ), prm_( prm )
    {
    }

    void fill( vector_type &x ) const
    {
        view_type view( x, false );

        const scalar_type d = prm_.half_size;
        for ( int i = 0; i < utils_.range[0]; i++ )
        {
            for ( int j = 0; j < utils_.range[1]; j++ )
            {
                for ( int k = 0; k < utils_.range[2]; k++ )
                {
                    scalar_type x_ = utils_.origin[0] + utils_.step[0] * ( scalar_type( 0.5 ) + i + utils_.offset[0] );
                    scalar_type y_ = utils_.origin[1] + utils_.step[1] * ( scalar_type( 0.5 ) + j + utils_.offset[1] );
                    scalar_type z_ = utils_.origin[2] + utils_.step[2] * ( scalar_type( 0.5 ) + k + utils_.offset[2] );

                    view( i, j, k, 0 ) = scalar_type( 0 );

                    if ( x_ > scalar_type( 0.5 ) - d && x_ < scalar_type( 0.5 ) + d &&
                         y_ > scalar_type( 0.5 ) - d && y_ < scalar_type( 0.5 ) + d && z_ < prm_.height )
                    {
                        view( i, j, k, 1 ) = prm_.value;
                    }
                    else
                    {
                        view( i, j, k, 1 ) = prm_.background;
                    }
                }
            }
        }

        view.release();
    }

private:
    utils_hierarchy utils_;
    params_hierarchy prm_;
};


template <class VectorSpace>
class random_ic
{
public:
    using vector_space_type = VectorSpace;
    using scalar_type       = typename VectorSpace::scalar_type;
    using vector_type       = typename VectorSpace::vector_type;
    using view_type         = typename vector_type::view_type;
    using idx_nd_type       = typename VectorSpace::idx_nd_type;
    using grid_step_type    = scfd::static_vec::vec<scalar_type, VectorSpace::dim>;

    struct params
    {
        unsigned int seed      = 0;
        scalar_type  amplitude = scalar_type( 1.0 );

        params( const std::string & = "", const std::string & = "" )
        {
        }
#ifdef NMFD_ENABLE_NLOHMANN
        void from_json( const nlohmann::json &j )
        {
            seed      = j.value( "seed", seed );
            amplitude = j.value( "amplitude", amplitude );
        }
        nlohmann::json to_json() const
        {
            return { { "seed", seed }, { "amplitude", amplitude } };
        }
#endif
    };
    using params_hierarchy = params;
    using utils_hierarchy  = fill_geometry<VectorSpace>;

    random_ic( const utils_hierarchy &utils = utils_hierarchy(), const params_hierarchy &prm = params_hierarchy() ) :
        utils_( utils ), prm_( prm )
    {
    }

    void fill( vector_type &x ) const
    {
        view_type view( x, false );

        for ( int i = 0; i < utils_.range[0]; i++ )
        {
            for ( int j = 0; j < utils_.range[1]; j++ )
            {
                for ( int k = 0; k < utils_.range[2]; k++ )
                {
                    scalar_type x_ = utils_.origin[0] + utils_.step[0] * ( scalar_type( 0.5 ) + i + utils_.offset[0] );
                    scalar_type y_ = utils_.origin[1] + utils_.step[1] * ( scalar_type( 0.5 ) + j + utils_.offset[1] );
                    scalar_type z_ = utils_.origin[2] + utils_.step[2] * ( scalar_type( 0.5 ) + k + utils_.offset[2] );

                    view( i, j, k, 0 ) = scalar_type( 0 );
                    view( i, j, k, 1 ) = prm_.amplitude * perlin_noise_3d( x_, y_, z_, prm_.seed );
                }
            }
        }

        view.release();
    }

private:
    utils_hierarchy utils_;
    params_hierarchy prm_;
};

} // namespace tests

#endif // __TESTS_CAHN_HILLIARD_INITIAL_CONDITION_H__
