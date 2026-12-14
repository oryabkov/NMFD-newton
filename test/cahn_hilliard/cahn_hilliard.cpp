// TODO: universal Cahn-Hilliard driver.
//
// Seeded with the former test_cahn_hilliard_nonlinear.cpp content
// (droplet / nonlinear contact-angle case — the most feature-complete
// driver). To be reworked into a single driver that builds the whole
// simulated system (domain, BCs, initial condition, physics, time
// integration, Newton + linear solver + preconditioner) from a JSON
// config via the HierarchicAlgorithm params_hierarchy machinery.

#ifndef NMFD_ENABLE_NLOHMANN
#error "cahn_hilliard driver requires NMFD_ENABLE_NLOHMANN: set ENABLE_NLOHMANN = True in config.inc"
#endif

#include "common.h"

// Problem: the potential and mobility types are runtime-switchable (config-selected)
using phobic_energy = tests::potential_runtime<
    tests::double_well_potential<scalar>, tests::logarithmic_potential<scalar>, tests::zero_potential<scalar>>;
using mobility_t = tests::mobility_runtime<tests::constant_mobility<scalar>, tests::parabolic_mobility<scalar>>;

using time_derivative_t = tests::time_derivative<vec_ops_t, tensor_t>;

using free_energy_t = tests::free_energy<vec_ops_t, phobic_energy, dist_t>;

// MG
using prolongator_t = tests::prolongator<vec_ops_t, log_t, dist_t>;
using restrictor_t  = tests::restrictor<vec_ops_t, log_t, dist_t>;
using jacobi_op_t   = tests::jacobi_op<vec_ops_t, log_t, phobic_energy, time_derivative_t, mobility_t, dist_t>;
using ident_op_t    = nmfd::preconditioners::dummy<vec_ops_t, jacobi_op_t>;
using smoother_t    = tests::jacobi_pre<vec_ops_t, log_t, phobic_energy, time_derivative_t, mobility_t, dist_t>;
using coarsening_t  = tests::coarsening<jacobi_op_t, log_t>;

using mg_t =
    nmfd::preconditioners::mg<jacobi_op_t, restrictor_t, prolongator_t, smoother_t, ident_op_t, coarsening_t, log_t>;

using precond_interface = nmfd::preconditioners::preconditioner_interface<vec_ops_t, jacobi_op_t>;
using linsolver_base_t =
    nmfd::solvers::iter_solver_base<vec_ops_t, krylov_monitor_t, log_t, jacobi_op_t, precond_interface>;

using precond_runtime_t = tests::preconditioner_runtime<mg_t, smoother_t>;
using gmres_solver      = nmfd::solvers::gmres<vec_ops_t, krylov_monitor_t, log_t, jacobi_op_t, precond_runtime_t>;
using jacobi_solver     = nmfd::solvers::jacobi<vec_ops_t, jacobi_op_t, precond_runtime_t, krylov_monitor_t, log_t>;
using linsolver_runtime_t = nmfd::solvers::iter_solver_runtime<
    vec_ops_t, krylov_monitor_t, log_t, jacobi_op_t, precond_runtime_t, gmres_solver, jacobi_solver>;

// Newton
using cahn_hilliard_op_t = tests::cahn_hilliard_op<vec_ops_t, jacobi_op_t, log_t, phobic_energy, time_derivative_t, mobility_t, dist_t>;
using newton_iteration_t = nmfd::solvers::newton_iteration<vec_ops_t, cahn_hilliard_op_t, linsolver_runtime_t>;
using newton_solver_t = nmfd::solvers::nonlinear_solver<vec_ops_t, log_t, cahn_hilliard_op_t, newton_iteration_t>;

/**************************************/
// Default solver parameters
/**************************************/
constexpr scalar DEFAULT_D              = 1.0;
constexpr scalar DEFAULT_GAMMA          = 1e-4;
constexpr scalar DEFAULT_COS_THETA      = 0.5;
constexpr scalar DEFAULT_DT_INF         = 1.0;
constexpr int    DEFAULT_MAX_TIME_STEPS = 10;
constexpr int    DEFAULT_MAX_RETRIES    = 10;
constexpr scalar DEFAULT_TIME_TOL       = std::is_same<float, scalar>::value ? 5e-6f : 1e-10;

/**************************************/

int main( int argc, char *argv[] )
{
    comm_platform_t comm( argc, argv );
    comm_info_t     comm_world = comm.comm_world();

    auto prof = std::make_shared<current_prof>();
    current_prof::set_inst( prof.get() );

    // Parse CLI arguments
    CLI::App app{ "Cahn-Hilliard nonlinear contact-angle solver test" };
    app.get_formatter()->column_width( 42 );

    std::string solver_type;
    std::string preconditioner_type;
    int         grid_size   = 32;
    std::string output_dir  = ".";
    bool        save_coords = false;
    bool        verbose     = false;

    std::string config_path;

    scalar D              = DEFAULT_D;
    scalar gamma          = DEFAULT_GAMMA;
    scalar cos_theta      = DEFAULT_COS_THETA;
    scalar dt_inf         = DEFAULT_DT_INF;
    int    max_time_steps = DEFAULT_MAX_TIME_STEPS;
    scalar time_tol       = DEFAULT_TIME_TOL;

    app.add_option( "solver", solver_type, "Solver type" )
        ->required()
        ->check( CLI::IsMember( std::vector<std::string>{ "jacobi", "gmres" } ) );
    app.add_option( "preconditioner", preconditioner_type, "Preconditioner type (diagonal/Jacobi or multigrid)" )
        ->required()
        ->check( CLI::IsMember( std::vector<std::string>{ "diag", "mg" } ) );
    app.add_option( "--config", config_path, "JSON solver config, e.g. configs/gmres_mg.json" )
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
    app.add_option( "--D", D, "Diffusion coefficient" )->capture_default_str();
    app.add_option( "--gamma", gamma, "Squared length of transition regions" )->capture_default_str();
    app.add_option( "--cos-theta", cos_theta, "Cos(equilibrium contact angle) for boundary condition" )->capture_default_str();
    app.add_option( "--dt-inf", dt_inf, "1/dt for implicit time stepping" )->capture_default_str();
    app.add_option( "--max-time-steps", max_time_steps, "Maximum number of time steps" )->capture_default_str();
    app.add_option( "--time-tol", time_tol, "Time convergence tolerance" )->capture_default_str();

    try
    {
        app.parse( argc, argv );
    }
    catch ( const CLI::ParseError &e )
    {
        int rc = ( comm_world.myid == 0 ) ? app.exit( e ) : e.get_exit_code();
        return rc;
    }

    // Solver configuration
    const std::string scalar_label = std::is_same<float, scalar>::value ? "float" : "double";

    utils_backend_t backend;
    log_t          &log = backend.log();
    // Set log verbosity: 0 suppresses INFO messages, 1 allows them
    log.set_verbosity( verbose ? 1 : 0 );

    newton_solver_t::params_hierarchy newton_params;
    {
        std::ifstream cfg_file( config_path );
        if ( !cfg_file )
        {
            log.error_f( "cannot open config file '%s'", config_path.c_str() );
            return 1;
        }
        try
        {
            const nlohmann::json cfg = nlohmann::json::parse( cfg_file );
            newton_params.from_json( cfg.at( "solver" ) );
        }
        catch ( const std::exception &e )
        {
            log.error_f( "failed to read the solver config '%s': %s", config_path.c_str(), e.what() );
            return 1;
        }
    }

    // The positional arguments override the JSON "type" fields: one config covers all four
    // chains; the selected child inherits the shared monitor and preconditioner subtrees.
    auto &lin_solver_params = newton_params.iteration_operator.lin_solver;
    if ( solver_type == "gmres" && lin_solver_params.type == "jacobi" )
    {
        lin_solver_params.gmres.monitor        = lin_solver_params.jacobi.monitor;
        lin_solver_params.gmres.preconditioner = lin_solver_params.jacobi.preconditioner;
    }
    else if ( solver_type == "jacobi" && lin_solver_params.type == "gmres" )
    {
        lin_solver_params.jacobi.monitor        = lin_solver_params.gmres.monitor;
        lin_solver_params.jacobi.preconditioner = lin_solver_params.gmres.preconditioner;
    }
    lin_solver_params.type = solver_type;
    if ( solver_type == "gmres" )
        lin_solver_params.gmres.preconditioner.type = preconditioner_type;
    else
        lin_solver_params.jacobi.preconditioner.type = preconditioner_type;

    // Boundary conditions of the WHOLE computational domain:
    //   x,y periodic on both components; z is Neumann(+1) for psi both sides,
    //   nonlinear contact-angle(2) on left / Neumann(+1) on right for phi.
    //   -1 = dirichlet (value 0), +1 = neumann (derivative 0), 0 = periodic (reads opposite side), 2 = nonlinear.
    int global_left_bc[3][2]  = { { 0, 0 }, { 0, 0 }, { +1, 2 } };
    int global_right_bc[3][2] = { { 0, 0 }, { 0, 0 }, { +1, +1 } };

    // Write configuration header to log
    log.info( "========================================" );
#ifdef SCFD_BACKEND_ENABLE_MPI
    log.info( "Cahn-Hilliard Nonlinear Contact-Angle Solver Configuration (MPI)" );
#else
    log.info( "Cahn-Hilliard Nonlinear Contact-Angle Solver Configuration" );
#endif
    log.info( "========================================" );
    log.info( "" );
    log.info( "Problem Settings:" );
    log.info_f( "  Grid size:     %d x %d x %d", grid_size, grid_size, grid_size );
    log.info_f( "  Tensor dim:    %d", tensor_dim );
    log.info_f( "  Scalar type:   %s", scalar_label.c_str() );
    log.info_f( "  DOFs:          %lld", static_cast<long long>( grid_size ) * grid_size * grid_size * tensor_dim );
    log.info_f( "  Processes:     %d", comm_world.num_procs );
    log.info_f( "  D:             %e", static_cast<double>( D ) );
    log.info_f( "  gamma:         %e", static_cast<double>( gamma ) );
    log.info_f( "  cos(theta):    %e", static_cast<double>( cos_theta ) );
    log.info_f( "  dt_inf (init): %e", static_cast<double>( dt_inf ) );
    log.info_f( "  max_time_steps:%d", max_time_steps );
    log.info_f( "  time_tol:      %e", static_cast<double>( time_tol ) );
    log.info( "" );
    log.info( "Solver chain (config defaults, overridden by the positional arguments):" );
    log.info( "  Chain:         " + solver_type + " + " + preconditioner_type );
    log.info( "  Config:        " + config_path );
    log.info( newton_params.to_json().dump( 2 ) );
    log.info( "  Adaptive dt:   yes (rollback + retry, dt_inf*=2 on fail, dt_inf/=2 after streak)" );
    log.info_f( "  Retry cap:     %d attempts per step", DEFAULT_MAX_RETRIES + 1 );
    log.info( "" );
    log.info( "Boundary conditions table (cell = (left,right)):" );
    log.info_f( "  %10s %14s %14s %14s", "", "x", "y", "z" );
    for ( int c = 0; c < 2; ++c )
    {
        const char *row_label = ( c == 0 ) ? "psi" : "phi";
        char        cell_x[32], cell_y[32], cell_z[32];
        std::snprintf( cell_x, sizeof( cell_x ), "(%d,%d)", global_left_bc[0][c], global_right_bc[0][c] );
        std::snprintf( cell_y, sizeof( cell_y ), "(%d,%d)", global_left_bc[1][c], global_right_bc[1][c] );
        std::snprintf( cell_z, sizeof( cell_z ), "(%d,%d)", global_left_bc[2][c], global_right_bc[2][c] );
        log.info_f( "  %10s %14s %14s %14s", row_label, cell_x, cell_y, cell_z );
    }
    log.info( "" );
    log.info( "Output:" );
    log.info_f( "  Directory:     %s", output_dir.c_str() );
    log.info_f( "  Save coords:   %s", save_coords ? "yes" : "no" );
    log.info( "========================================" );
    log.info( "" );

    auto step  = grid_step_type::make_ones() / scalar( grid_size );

    // Automatic balanced decomposition for any power-of-two process count.
    if ( comm_world.num_procs < 1 || ( comm_world.num_procs & ( comm_world.num_procs - 1 ) ) != 0 )
    {
        log.error( "process count must be a power of two." );
        return 1;
    }

    big_idx_t dom_sz( grid_size, grid_size, grid_size );
    part_t    part( comm_world, dom_sz );

    // The balancer splits the global domain into congruent
    // power-of-two blocks and derives this rank's local BCs
    tests::balancer<dim, ord_t, big_ord_t, tensor_dim> bal;

    std::vector<big_rect_t> proc_rects;
    big_rect_t              my_own_glob_rect;
    int                     left_bc[3][2];
    int                     right_bc[3][2];
    periodic_flags_t        periodic_flags;
    try
    {
        bal.balance(
            dom_sz, comm_world.num_procs, comm_world.myid, global_left_bc, global_right_bc, proc_rects,
            my_own_glob_rect, left_bc, right_bc, periodic_flags );
    }
    catch ( const std::exception &e )
    {
        log.error_f( "domain decomposition failed: %s", e.what() );
        return 1;
    }
    part.proc_rects = proc_rects;

    tests::solution_writer<vec_ops_t, part_t, binary_file_t> writer( part, tensor_dim );

    rect_t my_own_loc_rect = rect_t( idx_nd_type::make_zero(), my_own_glob_rect.calc_size() );
    auto   range           = my_own_loc_rect.calc_size();

    auto cond = tests::boundary_cond<vec_ops_t>( left_bc, right_bc, gamma, cos_theta );

    // Distributor initialization: fills interior-interface halos and wraps the physical periodic
    // walls; halos at dirichlet walls are filled but ignored by the kernel.
    auto dist = std::make_shared<dist_t>();
    dist->init_for_tensors( tensor_dim, part, periodic_flags, stencil, max_stencil_order ); // mg stencil (restrictor/prolongator)

    auto op_dist = std::make_shared<dist_t>();
    op_dist->init_for_tensors( tensor_dim, part, periodic_flags, ord_t( 1 ), 1 ); // fast stencil (per-sweep halo)

    auto vspace = std::make_shared<vec_ops_t>( range, comm_world, false, stencil, max_stencil_order );

    vector_t solution, rhs;
    vspace->init_vector( solution );
    vspace->init_vector( rhs );
    vspace->assign_scalar( 0.0, rhs );

    // Initialize solution with a droplet block
    {
        vector_view_t solution_view( solution, false );

        scalar d = 1.0 / 4.0;
        for ( int i = 0; i < range[0]; i++ )
        {
            for ( int j = 0; j < range[1]; j++ )
            {
                for ( int k = 0; k < range[2]; k++ )
                {
                    scalar x = step[0] * ( 0.5 + i + my_own_glob_rect.i1[0] );
                    scalar y = step[1] * ( 0.5 + j + my_own_glob_rect.i1[1] );
                    scalar z = step[2] * ( 0.5 + k + my_own_glob_rect.i1[2] );

                    solution_view( i, j, k, 0 ) = 0.0;

                    if ( x > 0.5 - d && x < 0.5 + d && y > 0.5 - d && y < 0.5 + d && z < 2 * d )
                    {
                        solution_view( i, j, k, 1 ) = 0.9;
                    }
                    else
                    {
                        solution_view( i, j, k, 1 ) = -0.9;
                    }
                }
            }
        }

        solution_view.release();
    }

    auto time_derivative = std::make_shared<time_derivative_t>( vspace );
    time_derivative->set_dt_inf( dt_inf );
    time_derivative->set_previous_state( solution );

    tests::scheduler<scalar> dt_scheduler( dt_inf, /*success_threshold=*/10 );

    // Time-dependent operators (used for solving the time-dependent equation)
    auto cahn_hilliard_jacobi_op =
        std::make_shared<jacobi_op_t>( vspace, step, cond, op_dist, part, periodic_flags, dist, time_derivative );
    auto cahn_hilliard_op        = std::make_shared<cahn_hilliard_op_t>(
        vspace, step, cond, op_dist, rhs, cahn_hilliard_jacobi_op, time_derivative );

    mobility_t::params_hierarchy mobility_params;
    mobility_params.constant.D = D;
    mobility_t mobility( mobility_t::utils_hierarchy(), mobility_params );
    cahn_hilliard_op->set_mobility( mobility );
    cahn_hilliard_op->set_gamma( gamma );

    // Stationary operators (used for checking time convergence to stationary solution)
    auto time_derivative_stationary         = std::make_shared<time_derivative_t>( vspace );
    auto cahn_hilliard_jacobi_op_stationary =
        std::make_shared<jacobi_op_t>( vspace, step, cond, op_dist, part, periodic_flags, dist );
    auto cahn_hilliard_op_stationary        = std::make_shared<cahn_hilliard_op_t>(
        vspace, step, cond, op_dist, rhs, cahn_hilliard_jacobi_op_stationary, time_derivative_stationary );
    cahn_hilliard_op_stationary->set_mobility( mobility );
    cahn_hilliard_op_stationary->set_gamma( gamma );

    free_energy_t free_energy_calc( vspace, step, cond, op_dist, phobic_energy{}, cahn_hilliard_jacobi_op->get_gamma() );

    // Verify that F_stationary(initial) norm
    vector_t F_init;
    vspace->init_vector( F_init );
    time_derivative_stationary->set_previous_state( solution );
    cahn_hilliard_op_stationary->apply( solution, F_init );
    scalar F_init_norm = vspace->norm_l2( F_init );
    log.info_f( "||F_stationary(initial)||_2 = %le", static_cast<double>( F_init_norm ) );

    // Mask vector used to pull out the psi component of a global (MPI-reduced) sum via scalar_prod,
    // mirroring the trick free_energy_t uses to separate phobic/philic contributions.
    vector_t e_psi;
    vspace->init_vector( e_psi );
    {
        vector_view_t e_psi_view( e_psi, false );
        for ( int i = 0; i < range[0]; i++ )
        {
            for ( int j = 0; j < range[1]; j++ )
            {
                for ( int k = 0; k < range[2]; k++ )
                {
                    e_psi_view( i, j, k, 0 ) = scalar( 1 );
                    e_psi_view( i, j, k, 1 ) = scalar( 0 );
                }
            }
        }
        e_psi_view.release();
    }

    const scalar dV = step.components_prod();

    auto write_component_sums = [&]( int step_idx, const vector_t &x )
    {
        scalar sum_psi = vspace->scalar_prod( x, e_psi );
        scalar sum_phi = vspace->sum( x ) - sum_psi;
        log.info_f( "Component sums @ step %d: %le, %le", step_idx, static_cast<double>( sum_psi * dV ),
                   static_cast<double>( sum_phi * dV ) );
    };

    // Log initial free energy (step 0)
    auto energies_init = free_energy_calc.compute( solution );
    log.info_f( "  Phobic energy: %e", static_cast<double>( energies_init.phobic ) );
    log.info_f( "  Philic energy: %e", static_cast<double>( energies_init.philic ) );

    // Save initial approximation (index 0) if requested
    if ( save_coords )
    {
        std::string numerical_file = output_dir + "/solution/numerical_0.bin";
        writer.write( solution, numerical_file );
    }

    // Solve and measure time for each time step
    double       total_time_ms       = 0.0;
    unsigned int total_newton_iters  = 0;
    int          steps_completed     = 0;
    bool         stopped_by_time_tol = false;
    scalar       last_F_x_norm       = F_init_norm;

    auto newton_solver =
        std::make_shared<newton_solver_t>( newton_solver_t::utils_hierarchy( backend, vspace ), newton_params );

    int ts = 0;
    while ( ts < max_time_steps )
    {
        log.info( "" );
        log.info_f( "Time iteration #%d has started", ts + 1 );
        log.info( "" );

        vector_t backup_solution;
        vspace->init_vector( backup_solution );
        vspace->assign( solution, backup_solution );
        bool         step_accepted        = false;
        double       accepted_step_time   = 0.0;
        scalar       accepted_dt_inf      = scalar( 0 );
        unsigned int accepted_newton_iters = 0;
        int          attempt_idx          = 0;
        for ( attempt_idx = 1; attempt_idx <= DEFAULT_MAX_RETRIES + 1; ++attempt_idx )
        {
            const scalar current_dt_inf = dt_scheduler.get_dt_inf();
            time_derivative->set_dt_inf( current_dt_inf );

            log.info_f( "  dt_inf attempt %d: %e", attempt_idx, static_cast<double>( current_dt_inf ) );

            SCFD_PROFILING_TIC( "Solve" );
            const bool   converged    = newton_solver->solve( cahn_hilliard_op.get(), nullptr, nullptr, solution );
            const double attempt_time = current_prof::inst().toc( "Solve" );

            dt_scheduler.step( converged );

            if ( converged )
            {
                accepted_step_time    = attempt_time;
                accepted_dt_inf       = current_dt_inf;
                accepted_newton_iters = newton_solver->convergence_strategy()->get_number_of_iterations();
                step_accepted         = true;
                break;
            }

            // rollback state for the next attempt
            vspace->assign( backup_solution, solution );
        }

        if ( !step_accepted )
        {
            log.error_f( "Failed to take time step after %d attempts. Aborting.", DEFAULT_MAX_RETRIES + 1 );
            break;
        }

        total_time_ms += accepted_step_time;
        total_newton_iters += accepted_newton_iters;

        // Log dt_inf that this step converged with
        log.info_f( "  Accepted dt_inf: %e", static_cast<double>( accepted_dt_inf ) );

        // Compute stationary residual (to check time convergence)
        vector_t F_x;
        vspace->init_vector( F_x );
        time_derivative_stationary->set_previous_state( solution );
        cahn_hilliard_op_stationary->apply( solution, F_x );
        scalar F_x_norm = vspace->norm_l2( F_x );
        last_F_x_norm   = F_x_norm;

        // Track total amount of each component after this step
        write_component_sums( ts + 1, solution );

        // Compute and log the free energy for this step
        auto energies = free_energy_calc.compute( solution );

        // Compute norm of difference between solution and previous state
        vector_t previous_state;
        vspace->init_vector( previous_state );
        vspace->assign( time_derivative->get_previous_state(), previous_state );
        vector_t diff_prev;
        vspace->init_vector( diff_prev );
        vspace->assign_lin_comb( scalar( 1 ), solution, scalar( -1 ), previous_state, diff_prev );
        scalar diff_prev_norm = vspace->norm_l2( diff_prev );

        tests::step_report report;
        report.index         = ts + 1;
        report.newton_iters  = static_cast<int>( accepted_newton_iters );
        report.resid         = static_cast<double>( F_x_norm );
        report.step_norm     = static_cast<double>( diff_prev_norm );
        report.phobic_energy = static_cast<double>( energies.phobic );
        report.philic_energy = static_cast<double>( energies.philic );
        report.step_time_ms  = accepted_step_time;
        tests::log_step_report( log, report );

        steps_completed = ts + 1;

        // Update previous state before the next step
        time_derivative->set_previous_state( solution );

        // Save numerical solution at each step if requested
        if ( save_coords )
        {
            std::string numerical_file = output_dir + "/solution/numerical_" + std::to_string( ts + 1 ) + ".bin";
            writer.write( solution, numerical_file );
        }

        // Separate iterations with empty line
        if ( ts < max_time_steps - 1 )
        {
            log.info( "" );
        }

        ++ts;

        // Check for early termination based on ||solution - previous_state||
        if ( diff_prev_norm < time_tol )
        {
            stopped_by_time_tol = true;
            time_derivative->set_previous_state( solution );
            break;
        }
    }

    tests::final_report report;
    report.steps_completed  = steps_completed;
    report.steps_total      = max_time_steps;
    report.stop_reason      = stopped_by_time_tol ? "time_tol reached" : "max_time_steps reached";
    report.final_resid      = static_cast<double>( last_F_x_norm );
    report.avg_newton_iters = static_cast<double>( total_newton_iters ) / steps_completed;
    report.avg_step_time_ms = total_time_ms / steps_completed;
    report.total_time_ms    = total_time_ms;
    tests::log_final_report( log, report );

    if ( save_coords )
    {
        log.info( "" );
        log.info( "Saved solutions:" );
        log.info_f( "  Numerical: %s/solution/numerical_*.bin", output_dir.c_str() );
    }

#ifdef SCFD_ENABLE_PROFILING
    if ( verbose )
    {
        current_prof::inst().log_print( log );
    }
    log.set_verbosity( 1 );
    current_prof::inst().log_print_totals( log );
#endif

    return 0;
}
