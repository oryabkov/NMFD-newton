#ifndef __TESTS_CAHN_HILLIARD_INITIAL_CONDITION_RUNTIME_H__
#define __TESTS_CAHN_HILLIARD_INITIAL_CONDITION_RUNTIME_H__

#include <stdexcept>
#include <string>

#include "initial_condition.h"

#ifdef NMFD_ENABLE_NLOHMANN
#include <nlohmann/json.hpp>
#endif

namespace tests
{

template <class Droplet, class Random>
class initial_condition_runtime
{
public:
    using vector_space_type = typename Droplet::vector_space_type;
    using vector_type       = typename vector_space_type::vector_type;

    struct params_hierarchy
    {
        std::string type;
        typename Droplet::params_hierarchy droplet;
        typename Random::params_hierarchy  random;

        params_hierarchy(
            const std::string &log_prefix = "", const std::string &log_name = "initial_condition_runtime::" ) :
            type( "droplet" ),
            droplet( log_prefix, log_name + "droplet::" ),
            random( log_prefix, log_name + "random::" )
        {
        }
#ifdef NMFD_ENABLE_NLOHMANN
        void from_json( const nlohmann::json &j )
        {
            type = j.value( "type", type );
            if ( type == "droplet" )
                droplet.from_json( j );
            else if ( type == "random" )
                random.from_json( j );
            else
                throw std::runtime_error( "initial_condition_runtime::wrong type: " + type );
        }
        nlohmann::json to_json() const
        {
            nlohmann::json j, j_type{ { "type", type } };
            if ( type == "droplet" )
                j = droplet.to_json();
            else if ( type == "random" )
                j = random.to_json();
            else
                throw std::runtime_error( "initial_condition_runtime::wrong type: " + type );
            j.insert( j_type.begin(), j_type.end() );
            return j;
        }
#endif
    };
    /// Both children deploy over the same fill geometry, so the widest one represents them.
    using utils_hierarchy = typename Droplet::utils_hierarchy;

    initial_condition_runtime(
        const utils_hierarchy &utils = utils_hierarchy(), const params_hierarchy &prm = params_hierarchy() ) :
        droplet_( utils, prm.droplet ),
        random_( utils, prm.random ),
        type_( prm.type ),
        kind_( kind::droplet )
    {
        if ( prm.type == "random" )
            kind_ = kind::random;
        else if ( prm.type != "droplet" )
            throw std::runtime_error( "initial_condition_runtime::wrong type: " + prm.type );
    }

    void fill( vector_type &x ) const
    {
        if ( kind_ == kind::random )
            random_.fill( x );
        else
            droplet_.fill( x );
    }

    const std::string &type() const
    {
        return type_;
    }

private:
    enum class kind
    {
        droplet,
        random
    };

    Droplet     droplet_;
    Random      random_;
    std::string type_;
    kind        kind_;
};

} // namespace tests

#endif // __TESTS_CAHN_HILLIARD_INITIAL_CONDITION_RUNTIME_H__
