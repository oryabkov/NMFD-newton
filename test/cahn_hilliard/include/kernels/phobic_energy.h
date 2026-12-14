#ifndef __PHOBIC_ENERGY_RHS_H__
#define __PHOBIC_ENERGY_RHS_H__

#include <cmath>
#include <string>

#include <scfd/utils/device_tag.h>
#include <scfd/utils/scalar_traits.h>

#ifdef NMFD_ENABLE_NLOHMANN
#include <nlohmann/json.hpp>
#endif


namespace tests
{

template <class Scalar>
class double_well_potential
{
public:
    using scalar_type = Scalar;

    struct params
    {
        params( const std::string & = "", const std::string & = "" )
        {
        }
#ifdef NMFD_ENABLE_NLOHMANN
        void from_json( const nlohmann::json & )
        {
        }
        nlohmann::json to_json() const
        {
            // An object, not null: the runtime composes child dumps via insert().
            return nlohmann::json::object();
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

    double_well_potential( const utils_hierarchy & = utils_hierarchy(), const params_hierarchy & = params_hierarchy() )
    {
    }

    __DEVICE_TAG__ Scalar operator()( Scalar phi_impl, Scalar phi_expl ) const
    {
        return phi_impl * phi_impl * phi_impl - phi_expl;
    }

    __DEVICE_TAG__ Scalar get_derivative( Scalar phi ) const
    {
        return 3 * phi * phi - 1;
    }

    __DEVICE_TAG__ Scalar get_energy( Scalar phi ) const
    {
        return Scalar( 0.25 ) * ( phi * phi - 1 ) * ( phi * phi - 1 );
    }
};

template <class Scalar>
class logarithmic_potential
{
    using st = scfd::utils::scalar_traits<Scalar>;

public:
    using scalar_type = Scalar;

    struct params
    {
        Scalar omega = Scalar( 3.0 );

        params( const std::string & = "", const std::string & = "" )
        {
        }
#ifdef NMFD_ENABLE_NLOHMANN
        void from_json( const nlohmann::json &j )
        {
            omega = j.value( "omega", omega );
        }
        nlohmann::json to_json() const
        {
            return { { "omega", omega } };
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

    logarithmic_potential( const utils_hierarchy & = utils_hierarchy(), const params_hierarchy &prm = params_hierarchy() )
        : omega_( prm.omega )
    {
    }

    __DEVICE_TAG__ Scalar operator()( Scalar phi_impl, Scalar phi_expl ) const
    {
        return std::log((Scalar( 1.0 ) + phi_impl) / (Scalar( 1.0 ) - phi_impl)) - omega_ * phi_expl;
    }

    __DEVICE_TAG__ Scalar get_derivative( Scalar phi ) const
    {
        return Scalar( 2.0 ) / (Scalar( 1.0 ) - phi * phi) - omega_;
    }

    __DEVICE_TAG__ Scalar get_energy( Scalar phi ) const
    {
        return ( Scalar( 1.0 ) + phi ) * std::log( Scalar( 1.0 ) + phi )
             + ( Scalar( 1.0 ) - phi ) * std::log( Scalar( 1.0 ) - phi )
             - ( omega_ / Scalar( 2.0 ) ) * phi * phi;
    }

private:
    Scalar omega_;
};

template <class Scalar>
class zero_potential
{
public:
    using scalar_type = Scalar;

    struct params
    {
        params( const std::string & = "", const std::string & = "" )
        {
        }
#ifdef NMFD_ENABLE_NLOHMANN
        void from_json( const nlohmann::json & )
        {
        }
        nlohmann::json to_json() const
        {
            return nlohmann::json::object();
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

    zero_potential( const utils_hierarchy & = utils_hierarchy(), const params_hierarchy & = params_hierarchy() )
    {
    }

    __DEVICE_TAG__ Scalar operator()( Scalar phi_impl, Scalar phi_expl ) const
    {
        return Scalar( 0.0 );
    }

    __DEVICE_TAG__ Scalar get_derivative( Scalar phi ) const
    {
        return Scalar( 0.0 );
    }

    __DEVICE_TAG__ Scalar get_energy( Scalar phi ) const
    {
        return Scalar( 0.0 );
    }
};

} // namespace tests

#endif
