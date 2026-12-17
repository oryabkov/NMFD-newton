#ifndef __MOBILITY_H__
#define __MOBILITY_H__

#include <cmath>
#include <string>

#include <scfd/utils/device_tag.h>
#include <scfd/utils/scalar_traits.h>

#include "../physics_defaults.h"

#ifdef NMFD_ENABLE_NLOHMANN
#include <nlohmann/json.hpp>
#endif

namespace tests
{

template <class Scalar>
class constant_mobility
{
public:
    using scalar_type = Scalar;

    struct params
    {
        Scalar D = physics_defaults<scalar_type>::D;

        params( const std::string & = "", const std::string & = "" )
        {
        }
#ifdef NMFD_ENABLE_NLOHMANN
        void from_json( const nlohmann::json &j )
        {
            D = j.value( "D", D );
        }
        nlohmann::json to_json() const
        {
            return { { "D", D } };
        }
#endif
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

    constant_mobility( const utils_hierarchy & = utils_hierarchy(), const params_hierarchy &prm = params_hierarchy() )
        : D_( prm.D )
    {
    }

    __DEVICE_TAG__ Scalar operator()( Scalar phi ) const
    {
        return D_;
    }

    __DEVICE_TAG__ Scalar get_derivative( Scalar phi ) const
    {
        return Scalar( 0.0 );
    }


private:
    Scalar D_;
};

template <class Scalar>
class parabolic_mobility
{
    using st = scfd::utils::scalar_traits<Scalar>;

public:
    using scalar_type = Scalar;

    struct params
    {
        Scalar D      = physics_defaults<scalar_type>::D;
        Scalar offset = physics_defaults<scalar_type>::parabolic_offset;

        params( const std::string & = "", const std::string & = "" )
        {
        }
#ifdef NMFD_ENABLE_NLOHMANN
        void from_json( const nlohmann::json &j )
        {
            D      = j.value( "D", D );
            offset = j.value( "offset", offset );
        }
        nlohmann::json to_json() const
        {
            return { { "D", D }, { "offset", offset } };
        }
#endif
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

    parabolic_mobility( const utils_hierarchy & = utils_hierarchy(), const params_hierarchy &prm = params_hierarchy() )
        : D_( prm.D ), offset_( prm.offset )
    {
        A_ = D_*D_ - offset_*offset_;
        // B_ = offset_*offset_ / A_;
    }

    __DEVICE_TAG__ Scalar operator()( Scalar phi ) const
    {
        if (st::abs(phi) <= 1)
        {
            // return D_ * st::sqrt((1 + phi) * (1 + phi) * (1 - phi) * (1 - phi) + offset_ * offset_);
            return st::sqrt(A_ * (1 + phi) * (1 + phi) * (1 - phi) * (1 - phi) + offset_ * offset_);
        }
        else
        {
            // return D_ * offset_;
            return offset_;
        }
    }

    __DEVICE_TAG__ Scalar get_derivative( Scalar phi ) const
    {
        if (st::abs(phi) <= 1)
        {
            // return 2 * D_ * phi * (phi * phi - 1) / st::sqrt((1 + phi) * (1 + phi) * (1 - phi) * (1 - phi) + offset_ * offset_);
            return 2 * A_ * phi * (phi * phi - 1) / st::sqrt(A_ * (1 + phi) * (1 + phi) * (1 - phi) * (1 - phi) + offset_ * offset_);
        }
        else
        {
            return Scalar( 0.0 );
        }
    }

private:
    Scalar D_, offset_;
    Scalar A_; // Helpful constants
};

} // namespace tests

#endif
