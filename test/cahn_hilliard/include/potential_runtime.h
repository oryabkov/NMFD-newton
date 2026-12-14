#ifndef __TESTS_CAHN_HILLIARD_POTENTIAL_RUNTIME_H__
#define __TESTS_CAHN_HILLIARD_POTENTIAL_RUNTIME_H__

#include <stdexcept>
#include <string>

#include <scfd/utils/device_tag.h>

#ifdef NMFD_ENABLE_NLOHMANN
#include <nlohmann/json.hpp>
#endif

namespace tests
{

template <class DoubleWell, class Logarithmic, class Zero>
class potential_runtime
{
public:
    using scalar_type = typename DoubleWell::scalar_type;

    struct params_hierarchy
    {
        std::string type;
        typename DoubleWell::params_hierarchy  double_well;
        typename Logarithmic::params_hierarchy logarithmic;
        typename Zero::params_hierarchy        zero;

        params_hierarchy(
            const std::string &log_prefix = "", const std::string &log_name = "potential_runtime::" ) :
            type( "double_well" ),
            double_well( log_prefix, log_name + "double_well::" ),
            logarithmic( log_prefix, log_name + "logarithmic::" ),
            zero( log_prefix, log_name + "zero::" )
        {
        }
#ifdef NMFD_ENABLE_NLOHMANN
        void from_json( const nlohmann::json &j )
        {
            type = j.value( "type", type );
            if ( type == "double_well" )
                double_well.from_json( j );
            else if ( type == "logarithmic" )
                logarithmic.from_json( j );
            else if ( type == "zero" )
                zero.from_json( j );
            else
                throw std::runtime_error( "potential_runtime::wrong type: " + type );
        }
        nlohmann::json to_json() const
        {
            nlohmann::json j, j_type{ { "type", type } };
            if ( type == "double_well" )
                j = double_well.to_json();
            else if ( type == "logarithmic" )
                j = logarithmic.to_json();
            else if ( type == "zero" )
                j = zero.to_json();
            else
                throw std::runtime_error( "potential_runtime::wrong type: " + type );
            j.insert( j_type.begin(), j_type.end() );
            return j;
        }
#endif
    };
    /// All children carry the same empty utils, so the widest one represents them.
    using utils_hierarchy = typename DoubleWell::utils_hierarchy;

    potential_runtime(
        const utils_hierarchy &utils = utils_hierarchy(), const params_hierarchy &prm = params_hierarchy() ) :
        double_well_( utils, prm.double_well ),
        logarithmic_( typename Logarithmic::utils_hierarchy(), prm.logarithmic ),
        zero_( typename Zero::utils_hierarchy(), prm.zero )
    {
        if ( prm.type == "double_well" )
            kind_ = kind::double_well;
        else if ( prm.type == "logarithmic" )
            kind_ = kind::logarithmic;
        else if ( prm.type == "zero" )
            kind_ = kind::zero;
        else
            throw std::runtime_error( "potential_runtime::wrong type: " + prm.type );
    }

    __DEVICE_TAG__ scalar_type operator()( scalar_type phi_impl, scalar_type phi_expl ) const
    {
        switch ( kind_ )
        {
            case kind::logarithmic:
                return logarithmic_( phi_impl, phi_expl );
            case kind::zero:
                return zero_( phi_impl, phi_expl );
            default:
                return double_well_( phi_impl, phi_expl );
        }
    }

    __DEVICE_TAG__ scalar_type get_derivative( scalar_type phi ) const
    {
        switch ( kind_ )
        {
            case kind::logarithmic:
                return logarithmic_.get_derivative( phi );
            case kind::zero:
                return zero_.get_derivative( phi );
            default:
                return double_well_.get_derivative( phi );
        }
    }

    __DEVICE_TAG__ scalar_type get_energy( scalar_type phi ) const
    {
        switch ( kind_ )
        {
            case kind::logarithmic:
                return logarithmic_.get_energy( phi );
            case kind::zero:
                return zero_.get_energy( phi );
            default:
                return double_well_.get_energy( phi );
        }
    }

    std::string type() const
    {
        switch ( kind_ )
        {
            case kind::logarithmic:
                return "logarithmic";
            case kind::zero:
                return "zero";
            default:
                return "double_well";
        }
    }

private:
    enum class kind
    {
        double_well,
        logarithmic,
        zero
    };

    DoubleWell  double_well_;
    Logarithmic logarithmic_;
    Zero        zero_;
    kind        kind_;
};

} // namespace tests

#endif // __TESTS_CAHN_HILLIARD_POTENTIAL_RUNTIME_H__
