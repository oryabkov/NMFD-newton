#ifndef __TESTS_CAHN_HILLIARD_DOMAIN_H__
#define __TESTS_CAHN_HILLIARD_DOMAIN_H__

#include <stdexcept>
#include <string>

#include <scfd/static_vec/vec.h>

#include "boundary.h"

#ifdef NMFD_ENABLE_NLOHMANN
#include <nlohmann/json.hpp>
#endif

namespace tests
{

template <class VectorSpace>
class domain
{
public:
    static const int dim        = VectorSpace::dim;
    static const int tensor_dim = VectorSpace::tensor_dim;

    using scalar_type    = typename VectorSpace::scalar_type;
    using idx_nd_type    = scfd::static_vec::vec<int, dim>;
    using grid_step_type = scfd::static_vec::vec<scalar_type, dim>;

    using boundary_cond_type        = boundary_cond<VectorSpace>;
    using boundary_cond_params_type = typename boundary_cond_type::params_hierarchy;

    struct params
    {
        idx_nd_type               n      = idx_nd_type::make_ones();
        grid_step_type            length = grid_step_type::make_ones();
        grid_step_type            origin = grid_step_type::make_zero();
        boundary_cond_params_type boundary_conditions;

        params( const std::string & = "", const std::string & = "" )
        {
        }
#ifdef NMFD_ENABLE_NLOHMANN
        void from_json( const nlohmann::json &j )
        {
            if ( !j.contains( "Nx" ) || !j.contains( "Ny" ) || !j.contains( "Nz" ) || !j.contains( "Lx" ) ||
                 !j.contains( "Ly" ) || !j.contains( "Lz" ) || !j.contains( "origin" ) ||
                 !j.contains( "boundary_conditions" ) )
                throw std::runtime_error(
                    "domain: expected Nx, Ny, Nz, Lx, Ly, Lz, origin, boundary_conditions" );

            n[0]      = j.at( "Nx" ).get<int>();
            n[1]      = j.at( "Ny" ).get<int>();
            n[2]      = j.at( "Nz" ).get<int>();
            length[0] = j.at( "Lx" ).get<scalar_type>();
            length[1] = j.at( "Ly" ).get<scalar_type>();
            length[2] = j.at( "Lz" ).get<scalar_type>();

            if ( !j.at( "origin" ).is_array() || j.at( "origin" ).size() != dim )
                throw std::runtime_error( "domain: origin must be an array of three coordinates" );
            for ( int a = 0; a < dim; ++a )
                origin[a] = j.at( "origin" ).at( a ).get<scalar_type>();

            boundary_conditions.from_json( j.at( "boundary_conditions" ) );
        }

        nlohmann::json to_json() const
        {
            nlohmann::json origin_json = nlohmann::json::array();
            for ( int a = 0; a < dim; ++a )
                origin_json.push_back( origin[a] );

            return { { "Nx", n[0] },
                     { "Ny", n[1] },
                     { "Nz", n[2] },
                     { "Lx", length[0] },
                     { "Ly", length[1] },
                     { "Lz", length[2] },
                     { "origin", origin_json },
                     { "boundary_conditions", boundary_conditions.to_json() } };
        }
#endif
    };
    using params_hierarchy = params;

    domain( const params_hierarchy &prm = params_hierarchy() ) : params_( prm )
    {
    }

    const params_hierarchy &get_params() const noexcept
    {
        return params_;
    }

    params_hierarchy &get_params() noexcept
    {
        return params_;
    }

    const boundary_cond_params_type &get_boundary_conditions() const noexcept
    {
        return params_.boundary_conditions;
    }

    boundary_cond_params_type &get_boundary_conditions() noexcept
    {
        return params_.boundary_conditions;
    }

    idx_nd_type get_size() const noexcept
    {
        return params_.n;
    }

    grid_step_type get_length() const noexcept
    {
        return params_.length;
    }

    grid_step_type get_origin() const noexcept
    {
        return params_.origin;
    }

    grid_step_type get_step() const
    {
        grid_step_type h;
        for ( int a = 0; a < dim; ++a )
        {
            if ( params_.n[a] <= 0 )
                throw std::runtime_error( "domain: Nx, Ny, Nz must be positive" );
            if ( !( params_.length[a] > scalar_type( 0 ) ) )
                throw std::runtime_error( "domain: Lx, Ly, Lz must be positive" );
            h[a] = params_.length[a] / scalar_type( params_.n[a] );
        }
        return h;
    }

#ifdef NMFD_ENABLE_NLOHMANN
    nlohmann::json to_json() const
    {
        return params_.to_json();
    }
#endif

private:
    params_hierarchy params_;
};

} // namespace tests

#endif // __TESTS_CAHN_HILLIARD_DOMAIN_H__
