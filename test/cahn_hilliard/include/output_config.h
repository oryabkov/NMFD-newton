#ifndef __TESTS_CAHN_HILLIARD_OUTPUT_CONFIG_H__
#define __TESTS_CAHN_HILLIARD_OUTPUT_CONFIG_H__

#include <stdexcept>
#include <string>

#ifdef NMFD_ENABLE_NLOHMANN
#include <nlohmann/json.hpp>
#endif

namespace tests
{

struct paraview_output_options
{
    bool        enabled   = false;
    std::string directory = "solution";
    int         every     = 1;

#ifdef NMFD_ENABLE_NLOHMANN
    void from_json( const nlohmann::json &j )
    {
        if ( !j.is_object() )
            throw std::runtime_error( "output.paraview must be an object" );
        enabled   = j.value( "enabled", enabled );
        directory = j.value( "directory", directory );
        every     = j.value( "every", every );
        if ( directory.empty() )
            throw std::runtime_error( "output.paraview.directory must not be empty" );
        if ( every < 1 )
            throw std::runtime_error( "output.paraview.every must be >= 1" );
    }

    nlohmann::json to_json() const
    {
        return { { "enabled", enabled }, { "directory", directory }, { "every", every } };
    }
#endif
};

struct restart_output_options
{
    bool        save      = false;
    int         every     = 0;
    std::string directory = "restart";
    std::string load_from;

#ifdef NMFD_ENABLE_NLOHMANN
    void from_json( const nlohmann::json &j )
    {
        if ( !j.is_object() )
            throw std::runtime_error( "output.restart must be an object" );
        save      = j.value( "save", save );
        every     = j.value( "every", every );
        directory = j.value( "directory", directory );
        load_from = j.value( "load_from", load_from );
        if ( directory.empty() )
            throw std::runtime_error( "output.restart.directory must not be empty" );
        if ( every < 0 )
            throw std::runtime_error( "output.restart.every must be >= 0" );
    }

    nlohmann::json to_json() const
    {
        return { { "save", save },
                 { "every", every },
                 { "directory", directory },
                 { "load_from", load_from } };
    }
#endif
};

struct cahn_hilliard_output_options
{
    paraview_output_options paraview;
    restart_output_options  restart;

#ifdef NMFD_ENABLE_NLOHMANN
    void from_json( const nlohmann::json &j )
    {
        if ( !j.is_object() )
            throw std::runtime_error( "output section must be an object" );
        if ( j.contains( "paraview" ) )
            paraview.from_json( j.at( "paraview" ) );
        if ( j.contains( "restart" ) )
            restart.from_json( j.at( "restart" ) );
    }

    nlohmann::json to_json() const
    {
        return { { "paraview", paraview.to_json() }, { "restart", restart.to_json() } };
    }
#endif
};

} // namespace tests

#endif // __TESTS_CAHN_HILLIARD_OUTPUT_CONFIG_H__
