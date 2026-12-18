#ifndef NMFD_ENABLE_NLOHMANN
#error "cahn_hilliard driver requires NMFD_ENABLE_NLOHMANN: set ENABLE_NLOHMANN = True in config.inc"
#endif

#include <fstream>
#include <memory>
#include <string>

#include "common.h"
#include "cahn_hilliard_env.h"

int main( int argc, char *argv[] )
{
    comm_platform_t comm( argc, argv );
    comm_info_t     comm_world = comm.comm_world();

    auto prof = std::make_shared<current_prof>();
    current_prof::set_inst( prof.get() );

    CLI::App     app{ "Cahn-Hilliard solver" };
    std::string  config_path;
    app.add_option( "--config", config_path, "JSON config selecting the solver chain, e.g. configs/gmres_mg.json" )
        ->required()
        ->check( CLI::ExistingFile )
        ->capture_default_str();
    try
    {
        app.parse( argc, argv );
    }
    catch ( const CLI::ParseError &e )
    {
        return ( comm_world.myid == 0 ) ? app.exit( e ) : e.get_exit_code();
    }

    utils_backend_t backend;
    log_t          &log = backend.log();

    nlohmann::json config;
    {
        std::ifstream cfg_file( config_path );
        if ( !cfg_file )
        {
            log.error_f( "cannot open config file '%s'", config_path.c_str() );
            return 1;
        }
        try
        {
            config = nlohmann::json::parse( cfg_file, nullptr, true, /*ignore_comments=*/true );
        }
        catch ( const std::exception &e )
        {
            log.error_f( "failed to read the config '%s': %s", config_path.c_str(), e.what() );
            return 1;
        }
    }

    tests::cahn_hilliard_run_options run_options;
    run_options.config_path = config_path;
    try
    {
        run_options.from_json( config );
    }
    catch ( const std::exception &e )
    {
        log.error_f( "failed to parse the 'run' config section: %s", e.what() );
        return 1;
    }
    log.set_verbosity( run_options.verbose ? 1 : 0 );

    try
    {
        tests::cahn_hilliard_env solver_env( config, run_options, comm_world, backend );
        solver_env.save_config();
        return solver_env.solve();
    }
    catch ( const std::exception &e )
    {
        log.error_f( "Cahn-Hilliard solver failed: %s", e.what() );
        return 1;
    }
}
