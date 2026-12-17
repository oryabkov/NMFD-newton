#ifndef __TESTS_CAHN_HILLIARD_MOBILITY_RUNTIME_H__
#define __TESTS_CAHN_HILLIARD_MOBILITY_RUNTIME_H__

#include <stdexcept>
#include <string>

#include <scfd/utils/device_tag.h>

#ifdef NMFD_ENABLE_NLOHMANN
#include <nlohmann/json.hpp>
#endif

namespace tests
{

template <class Constant, class Parabolic>
class mobility_runtime
{
public:
    using scalar_type = typename Constant::scalar_type;

    struct params_hierarchy
    {
        std::string type;
        typename Constant::params_hierarchy  constant;
        typename Parabolic::params_hierarchy parabolic;

        params_hierarchy(
            const std::string &log_prefix = "", const std::string &log_name = "mobility_runtime::" ) :
            type( "constant" ),
            constant( log_prefix, log_name + "constant::" ),
            parabolic( log_prefix, log_name + "parabolic::" )
        {
        }
#ifdef NMFD_ENABLE_NLOHMANN
        void from_json( const nlohmann::json &j )
        {
            type = j.value( "type", type );
            if ( type == "constant" )
                constant.from_json( j );
            else if ( type == "parabolic" )
                parabolic.from_json( j );
            else
                throw std::runtime_error( "mobility_runtime::wrong type: " + type );
        }
        nlohmann::json to_json() const
        {
            nlohmann::json j, j_type{ { "type", type } };
            if ( type == "constant" )
                j = constant.to_json();
            else if ( type == "parabolic" )
                j = parabolic.to_json();
            else
                throw std::runtime_error( "mobility_runtime::wrong type: " + type );
            j.insert( j_type.begin(), j_type.end() );
            return j;
        }
#endif
        scalar_type get_D() const
        {
            if ( type == "parabolic" )
                return parabolic.D;
            return constant.D;
        }
    };
    /// All children carry the same empty utils, so the widest one represents them.
    using utils_hierarchy = typename Constant::utils_hierarchy;

    mobility_runtime(
        const utils_hierarchy &utils = utils_hierarchy(), const params_hierarchy &prm = params_hierarchy() ) :
        constant_( utils, prm.constant ),
        parabolic_( typename Parabolic::utils_hierarchy(), prm.parabolic )
    {
        if ( prm.type == "constant" )
            kind_ = kind::constant;
        else if ( prm.type == "parabolic" )
            kind_ = kind::parabolic;
        else
            throw std::runtime_error( "mobility_runtime::wrong type: " + prm.type );
    }

    __DEVICE_TAG__ scalar_type operator()( scalar_type phi ) const
    {
        switch ( kind_ )
        {
            case kind::parabolic:
                return parabolic_( phi );
            default:
                return constant_( phi );
        }
    }

    __DEVICE_TAG__ scalar_type get_derivative( scalar_type phi ) const
    {
        switch ( kind_ )
        {
            case kind::parabolic:
                return parabolic_.get_derivative( phi );
            default:
                return constant_.get_derivative( phi );
        }
    }

    std::string type() const
    {
        switch ( kind_ )
        {
            case kind::parabolic:
                return "parabolic";
            default:
                return "constant";
        }
    }

private:
    enum class kind
    {
        constant,
        parabolic
    };

    Constant  constant_;
    Parabolic parabolic_;
    kind      kind_;
};

} // namespace tests

#endif // __TESTS_CAHN_HILLIARD_MOBILITY_RUNTIME_H__
