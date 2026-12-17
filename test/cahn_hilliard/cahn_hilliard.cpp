#ifndef NMFD_ENABLE_NLOHMANN
#error "cahn_hilliard driver requires NMFD_ENABLE_NLOHMANN: set ENABLE_NLOHMANN = True in config.inc"
#endif

#include "common.h"
#include "cahn_hilliard_env.h"

int main( int argc, char *argv[] )
{
    comm_platform_t comm( argc, argv );
    comm_info_t     comm_world = comm.comm_world();

    auto prof = std::make_shared<current_prof>();
    current_prof::set_inst( prof.get() );

    // Parse CLI arguments
    CLI::App app{ "Cahn-Hilliard solver test" };
    app.get_formatter()->column_width( 42 );

    int         grid_size   = 32;
    std::string output_dir  = ".";
    bool        save_coords = false;
    bool        verbose     = false;

    std::string config_path;

    int max_time_steps_cli = 0; // >0 overrides the config's time.max_steps (run control)

    app.add_option( "--config", config_path, "JSON config selecting the solver chain, e.g. configs/gmres_mg.json" )
        ->required()
        ->check( CLI::ExistingFile )
        ->capture_default_str();
    // Multigrid halves the grid down to two cells, so every extent must stay even all the way down.
    app.add_option( "grid_size", grid_size, "Number of grid points per dimension (e.g., 32)" )
        ->required()
        ->check( []( const std::string &str ) -> std::string {
            int val = std::stoi( str );
            if ( val < 2 || ( val & ( val - 1 ) ) != 0 )
                return "grid_size must be a power of two, got " + str + ".";
            return std::string();
        } );
    app.add_option( "output_dir", output_dir, "Output directory (must already exist; created by the caller, e.g. run.sh)" )
        ->capture_default_str();

    app.add_flag( "--save-coords", save_coords, "Save numerical solutions to binary files" );
    app.add_flag( "--verbose", verbose, "Print per-iteration residuals and the profiler breakdown to the log" );
    app.add_option( "--max-time-steps", max_time_steps_cli, "Run-control override of the config's time.max_steps" )
        ->capture_default_str();

    try
    {
        app.parse( argc, argv );
    }
    catch ( const CLI::ParseError &e )
    {
        int rc = ( comm_world.myid == 0 ) ? app.exit( e ) : e.get_exit_code();
        return rc;
    }

    utils_backend_t backend;
    log_t          &log = backend.log();
    log.set_verbosity( verbose ? 1 : 0 );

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
    run_options.grid_size               = grid_size;
    run_options.output_dir              = output_dir;
    run_options.config_path             = config_path;
    run_options.save_coords             = save_coords;
    run_options.verbose                 = verbose;
    run_options.max_time_steps_override = max_time_steps_cli;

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
