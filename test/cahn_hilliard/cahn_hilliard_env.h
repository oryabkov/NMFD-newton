#ifndef __TESTS_CAHN_HILLIARD_ENV_H__
#define __TESTS_CAHN_HILLIARD_ENV_H__

#ifndef NMFD_ENABLE_NLOHMANN
#error "cahn_hilliard_env requires NMFD_ENABLE_NLOHMANN"
#endif

#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <nlohmann/json.hpp>

#include "common.h"
#include "include/domain.h"
#include "include/domain_distributor.h"
#include "include/domain_layout.h"

namespace tests
{

struct cahn_hilliard_run_options
{
    int         grid_size               = 32;
    std::string output_dir              = ".";
    std::string config_path;
    bool        save_coords             = false;
    bool        verbose                 = false;
    int         max_time_steps_override = 0;
};

class cahn_hilliard_env
{
public:
    static const int dim        = ::dim;
    static const int tensor_dim = ::tensor_dim;

    using scalar_type = ::scalar;
    using log_type    = ::log_t;

    using backend_type        = ::utils_backend_t;
    using comm_info_type      = ::comm_info_t;
    using vector_space_type   = ::vec_ops_t;
    using vector_space_ptr    = std::shared_ptr<vector_space_type>;
    using vector_type         = ::vector_t;
    using tensor_type         = ::tensor_t;
    using idx_nd_type         = ::idx_nd_type;
    using grid_step_type      = ::grid_step_type;
    using big_idx_type        = ::big_idx_t;
    using rect_type           = ::rect_t;
    using big_rect_type       = ::big_rect_t;
    using periodic_flags_type = ::periodic_flags_t;
    using base_dist_type      = ::dist_t;
    using dist_type           = tests::domain_distributor<base_dist_type, ::dist_for_each_t, ::dim>;
    using dist_ptr            = std::shared_ptr<dist_type>;
    using part_type           = ::part_t;

    template <class T>
    using binary_file_type = ::binary_file_t<T>;

    using writer_type = tests::solution_writer<vector_space_type, part_type, binary_file_type>;

    using phobic_energy = tests::potential_runtime<
        tests::double_well_potential<scalar_type>,
        tests::logarithmic_potential<scalar_type>,
        tests::zero_potential<scalar_type>>;
    using mobility_type = tests::mobility_runtime<tests::constant_mobility<scalar_type>, tests::parabolic_mobility<scalar_type>>;

    using boundary_cond_type        = tests::boundary_cond<vector_space_type>;
    using boundary_cond_params_type = typename boundary_cond_type::params_hierarchy;

    using domain_type        = tests::domain<vector_space_type>;
    using domain_params_type = typename domain_type::params_hierarchy;
    using domain_layout_type = tests::domain_layout<vector_space_type, part_type>;

    using droplet_ic_type       = tests::droplet_ic<vector_space_type>;
    using random_ic_type        = tests::random_ic<vector_space_type>;
    using initial_condition_type = tests::initial_condition_runtime<droplet_ic_type, random_ic_type>;
    using initial_condition_params_type = typename initial_condition_type::params_hierarchy;

    using time_derivative_type = tests::time_derivative<vector_space_type, tensor_type>;
    using time_derivative_ptr  = std::shared_ptr<time_derivative_type>;

    using scheduler_type        = tests::scheduler<scalar_type>;
    using scheduler_params_type = typename scheduler_type::params_hierarchy;

    using free_energy_type        = tests::free_energy<vector_space_type, phobic_energy, dist_type>;
    using free_energy_params_type = typename free_energy_type::params_hierarchy;

    using prolongator_type = tests::prolongator<vector_space_type, log_type, dist_type>;
    using restrictor_type  = tests::restrictor<vector_space_type, log_type, dist_type>;
    using jacobi_op_type = tests::jacobi_op<vector_space_type, log_type, phobic_energy, time_derivative_type, mobility_type, dist_type>;
    using jacobi_op_params_type = typename jacobi_op_type::params_hierarchy;
    using ident_op_type    = nmfd::preconditioners::dummy<vector_space_type, jacobi_op_type>;
    using smoother_type    = tests::jacobi_pre<vector_space_type, log_type, phobic_energy, time_derivative_type, mobility_type, dist_type>;
    using coarsening_type  = tests::coarsening<jacobi_op_type, log_type>;

    using mg_type =
        nmfd::preconditioners::mg<jacobi_op_type, restrictor_type, prolongator_type, smoother_type, ident_op_type, coarsening_type, log_type>;

    using precond_runtime_type = tests::preconditioner_runtime<mg_type, smoother_type>;
    using gmres_solver_type    = nmfd::solvers::gmres<vector_space_type, krylov_monitor_t, log_type, jacobi_op_type, precond_runtime_type>;
    using jacobi_solver_type   = nmfd::solvers::jacobi<vector_space_type, jacobi_op_type, precond_runtime_type, krylov_monitor_t, log_type>;
    using linsolver_runtime_type = nmfd::solvers::iter_solver_runtime<
        vector_space_type, krylov_monitor_t, log_type, jacobi_op_type, precond_runtime_type, gmres_solver_type, jacobi_solver_type>;

    using cahn_hilliard_op_type =
        tests::cahn_hilliard_op<vector_space_type, jacobi_op_type, log_type, phobic_energy, time_derivative_type, mobility_type, dist_type>;
    using cahn_hilliard_op_params_type = typename cahn_hilliard_op_type::params_hierarchy;
    using newton_iteration_type = nmfd::solvers::newton_iteration<vector_space_type, cahn_hilliard_op_type, linsolver_runtime_type>;
    using newton_solver_type    = nmfd::solvers::nonlinear_solver<vector_space_type, log_type, cahn_hilliard_op_type, newton_iteration_type>;
    using newton_params_type    = typename newton_solver_type::params_hierarchy;

public:
    cahn_hilliard_env(
        const nlohmann::json &config, const cahn_hilliard_run_options &run_options, comm_info_type comm_world, backend_type &backend
    )
        : backend_( backend ), log_( backend.log() ), comm_world_( comm_world ), run_( run_options )
    {
        build( config );
    }

    nlohmann::json resolved_config() const
    {
        nlohmann::json time = scheduler_params_.to_json();
        time["max_steps"]   = max_steps_;
        time["tol"]         = time_tol_;
        time["max_retries"] = max_retries_;

        nlohmann::json run = {
            { "config_source", run_.config_path },
            { "grid_size", run_.grid_size },
            { "output_dir", run_.output_dir },
            { "save_coords", run_.save_coords },
            { "verbose", run_.verbose },
            { "max_time_steps", max_time_steps_ }
        };

        nlohmann::json meta;
        meta["scalar_type"] = scalar_label_;
#ifdef SCFD_BACKEND_ENABLE_MPI
        meta["mpi"] = true;
#else
        meta["mpi"] = false;
#endif
        meta["num_procs"]  = comm_world_.num_procs;
        meta["tensor_dim"] = tensor_dim;
        meta["dofs"]       = total_dofs_;

        nlohmann::json problem = {
            { "physics", jacobi_params_.to_json() },
            { "initial_condition", ic_params_.to_json() },
            { "time", time }
        };
        nlohmann::json domains_json = nlohmann::json::array();
        for ( const auto &dom : layout_->get_effective_domains() )
            domains_json.push_back( dom.to_json() );
        problem["domains"] = domains_json;

        return { { "solver", newton_params_.to_json() },
                 { "problem", problem },
                 { "run", run },
                 { "meta", meta } };
    }

    void save_config() const
    {
        if ( comm_world_.myid != 0 )
            return;

        const std::string path = run_.output_dir + "/config.json";
        std::ofstream     out( path );
        if ( !out )
            throw std::runtime_error( "cannot write config file '" + path + "'" );

        out << resolved_config().dump( 2 ) << '\n';
        log_.info_f( "Saved full config: %s", path.c_str() );
    }

    int solve()
    {
        // Verify that F_stationary(initial) norm
        vector_type F_init;
        vspace_->init_vector( F_init );
        time_derivative_stationary_->set_previous_state( solution_ );
        ch_op_stationary_->apply( solution_, F_init );
        scalar_type F_init_norm = vspace_->norm_l2( F_init );
        log_.info_f( "||F_stationary(initial)||_2 = %le", static_cast<double>( F_init_norm ) );

        const scalar_type dV = step_.components_prod();

        auto write_component_sums = [&]( int step_idx, const vector_type &x )
        {
            scalar_type sum_psi = vspace_->scalar_prod( x, e_psi_ );
            scalar_type sum_phi = vspace_->sum( x ) - sum_psi;
            log_.info_f( "Component sums @ step %d: %le, %le", step_idx, static_cast<double>( sum_psi * dV ),
                         static_cast<double>( sum_phi * dV ) );
        };

        // Log initial free energy (step 0)
        auto energies_init = free_energy_->compute( solution_ );
        log_.info_f( "  Phobic energy: %e", static_cast<double>( energies_init.phobic ) );
        log_.info_f( "  Philic energy: %e", static_cast<double>( energies_init.philic ) );

        // Save initial approximation (index 0) if requested
        if ( run_.save_coords )
        {
            if ( writer_ )
            {
                std::string numerical_file = run_.output_dir + "/solution/numerical_0.bin";
                writer_->write( solution_, numerical_file );
            }
            else
            {
                // TODO(paraview): replace with the ParaView-oriented multi-domain writer.
                log_.info( "Multi-domain solution snapshots are not implemented yet (TODO: ParaView output)" );
            }
        }

        // Solve and measure time for each time step
        double       total_time_ms       = 0.0;
        unsigned int total_newton_iters  = 0;
        int          steps_completed     = 0;
        bool         stopped_by_time_tol = false;
        scalar_type  last_F_x_norm       = F_init_norm;

        int ts = 0;
        while ( ts < max_time_steps_ )
        {
            log_.info( "" );
            log_.info_f( "Time iteration #%d has started", ts + 1 );
            log_.info( "" );

            vector_type backup_solution;
            vspace_->init_vector( backup_solution );
            vspace_->assign( solution_, backup_solution );
            bool         step_accepted         = false;
            double       accepted_step_time    = 0.0;
            scalar_type  accepted_dt_inf       = scalar_type( 0 );
            unsigned int accepted_newton_iters = 0;
            int          attempt_idx           = 0;
            for ( attempt_idx = 1; attempt_idx <= max_retries_ + 1; ++attempt_idx )
            {
                const scalar_type current_dt_inf = scheduler_->get_dt_inf();
                time_derivative_->set_dt_inf( current_dt_inf );

                log_.info_f( "  dt_inf attempt %d: %e", attempt_idx, static_cast<double>( current_dt_inf ) );

                SCFD_PROFILING_TIC( "Solve" );
                const bool   converged    = newton_solver_->solve( ch_op_.get(), nullptr, nullptr, solution_ );
                const double attempt_time = current_prof::inst().toc( "Solve" );

                scheduler_->step( converged );

                if ( converged )
                {
                    accepted_step_time    = attempt_time;
                    accepted_dt_inf       = current_dt_inf;
                    accepted_newton_iters = newton_solver_->convergence_strategy()->get_number_of_iterations();
                    step_accepted         = true;
                    break;
                }

                // rollback state for the next attempt
                vspace_->assign( backup_solution, solution_ );
            }

            if ( !step_accepted )
            {
                log_.error_f( "Failed to take time step after %d attempts. Aborting.", max_retries_ + 1 );
                break;
            }

            total_time_ms += accepted_step_time;
            total_newton_iters += accepted_newton_iters;

            // Log dt_inf that this step converged with
            log_.info_f( "  Accepted dt_inf: %e", static_cast<double>( accepted_dt_inf ) );

            // Compute stationary residual (to check time convergence)
            vector_type F_x;
            vspace_->init_vector( F_x );
            time_derivative_stationary_->set_previous_state( solution_ );
            ch_op_stationary_->apply( solution_, F_x );
            scalar_type F_x_norm = vspace_->norm_l2( F_x );
            last_F_x_norm        = F_x_norm;

            // Track total amount of each component after this step
            write_component_sums( ts + 1, solution_ );

            // Compute and log the free energy for this step
            auto energies = free_energy_->compute( solution_ );

            // Compute norm of difference between solution and previous state
            vector_type previous_state;
            vspace_->init_vector( previous_state );
            vspace_->assign( time_derivative_->get_previous_state(), previous_state );
            vector_type diff_prev;
            vspace_->init_vector( diff_prev );
            vspace_->assign_lin_comb( scalar_type( 1 ), solution_, scalar_type( -1 ), previous_state, diff_prev );
            scalar_type diff_prev_norm = vspace_->norm_l2( diff_prev );

            tests::step_report report;
            report.index         = ts + 1;
            report.newton_iters  = static_cast<int>( accepted_newton_iters );
            report.resid         = static_cast<double>( F_x_norm );
            report.step_norm     = static_cast<double>( diff_prev_norm );
            report.phobic_energy = static_cast<double>( energies.phobic );
            report.philic_energy = static_cast<double>( energies.philic );
            report.step_time_ms  = accepted_step_time;
            tests::log_step_report( log_, report );

            steps_completed = ts + 1;

            // Update previous state before the next step
            time_derivative_->set_previous_state( solution_ );

            // Save numerical solution at each step if requested
            if ( run_.save_coords && writer_ )
            {
                std::string numerical_file = run_.output_dir + "/solution/numerical_" + std::to_string( ts + 1 ) + ".bin";
                writer_->write( solution_, numerical_file );
            }

            // Separate iterations with empty line
            if ( ts < max_time_steps_ - 1 )
            {
                log_.info( "" );
            }

            ++ts;

            // Check for early termination based on ||solution - previous_state||
            if ( diff_prev_norm < time_tol_ )
            {
                stopped_by_time_tol = true;
                time_derivative_->set_previous_state( solution_ );
                break;
            }
        }

        tests::final_report report;
        report.steps_completed  = steps_completed;
        report.steps_total      = max_time_steps_;
        report.stop_reason      = stopped_by_time_tol ? "time_tol reached" : "max_time_steps reached";
        report.final_resid      = static_cast<double>( last_F_x_norm );
        report.avg_newton_iters = static_cast<double>( total_newton_iters ) / steps_completed;
        report.avg_step_time_ms = total_time_ms / steps_completed;
        report.total_time_ms    = total_time_ms;
        tests::log_final_report( log_, report );

        if ( run_.save_coords && writer_ )
        {
            log_.info( "" );
            log_.info( "Saved solutions:" );
            log_.info_f( "  Numerical: %s/solution/numerical_*.bin", run_.output_dir.c_str() );
        }

#ifdef SCFD_ENABLE_PROFILING
        if ( run_.verbose )
        {
            current_prof::inst().log_print( log_ );
        }
        log_.set_verbosity( 1 );
        current_prof::inst().log_print_totals( log_ );
#endif

        return 0;
    }

private:
    void build( const nlohmann::json &config )
    {
        scalar_label_ = std::is_same<scalar_type, float>::value ? "float" : "double";
        time_tol_     = std::is_same<scalar_type, float>::value ? scalar_type( 5e-6f ) : scalar_type( 1e-10 );
        max_steps_    = 10;
        max_retries_  = 10;

        newton_params_.from_json( config.at( "solver" ) );
        if ( !config.contains( "problem" ) )
            throw std::runtime_error( "missing required 'problem' section" );
        const nlohmann::json &problem = config.at( "problem" );

        const nlohmann::json &physics = problem.at( "physics" );
        jacobi_params_.from_json( physics );
        ch_params_.from_json( physics );
        free_energy_params_.from_json( physics );

        ic_params_.from_json( problem.at( "initial_condition" ) );

        const nlohmann::json &time = problem.at( "time" );
        scheduler_params_.from_json( time );
        max_steps_   = time.value( "max_steps", max_steps_ );
        max_retries_ = time.value( "max_retries", max_retries_ );
        time_tol_    = time.value( "tol", time_tol_ );

        gamma_          = jacobi_params_.gamma;
        dt_inf_         = scheduler_params_.dt_inf;
        max_time_steps_ = ( run_.max_time_steps_override > 0 ) ? run_.max_time_steps_override : max_steps_;

        if ( !problem.contains( "domains" ) )
            throw std::runtime_error( "missing required 'problem.domains' section" );
        const nlohmann::json &domains_json = problem.at( "domains" );
        if ( !domains_json.is_array() || domains_json.empty() )
            throw std::runtime_error( "problem.domains must be a non-empty array" );

        std::vector<domain_type> domains;
        domains.reserve( domains_json.size() );
        for ( const auto &entry : domains_json )
        {
            domain_type dom;
            dom.get_params().from_json( entry );
            domains.push_back( dom );
        }

        layout_ = std::make_unique<domain_layout_type>( domains, comm_world_, gamma_ );
        step_   = layout_->get_step();
        range_  = layout_->get_local_range();
        part_   = layout_->get_partitioner();
        const periodic_flags_type &periodic_flags = layout_->get_periodic_flags();

        cond_ = boundary_cond_type( boundary_cond_type::utils_hierarchy(), layout_->get_local_bc_params() );

        // TODO(paraview): multi-domain output needs a ParaView-friendly writer; skip it for now.
        if ( !layout_->is_multi_domain() )
            writer_ = std::make_unique<writer_type>( part_, tensor_dim );

        total_dofs_ = layout_->get_total_cells() * static_cast<long long>( tensor_dim );

        // Distributor initialization: fills interior-interface halos and wraps the physical periodic
        // walls; halos at dirichlet walls are filled but ignored by the kernel.
        dist_ = std::make_shared<dist_type>();
        dist_->init_for_tensors( tensor_dim, part_, periodic_flags, stencil, max_stencil_order ); // mg stencil (restrictor/prolongator)

        op_dist_ = std::make_shared<dist_type>();
        op_dist_->init_for_tensors( tensor_dim, part_, periodic_flags, ord_t( 1 ), 1 ); // fast stencil (per-sweep halo)

        vspace_ = std::make_shared<vector_space_type>( range_, comm_world_, false, stencil, max_stencil_order );
        vspace_->init_vector( solution_ );
        vspace_->init_vector( rhs_ );
        vspace_->assign_scalar( 0.0, rhs_ );

        // Initialize the solution from the selected initial condition.
        {
            initial_condition_type::utils_hierarchy ic_utils;
            ic_utils.step   = step_;
            ic_utils.origin = layout_->get_physical_origin();
            const auto &local_offset = layout_->get_local_offset();
            for ( int a = 0; a < dim; ++a )
            {
                ic_utils.range[a]  = static_cast<int>( range_[a] );
                ic_utils.offset[a] = static_cast<int>( local_offset[a] );
            }
            initial_condition_type initial_condition( ic_utils, ic_params_ );
            initial_condition.fill( solution_ );
        }

        time_derivative_ = std::make_shared<time_derivative_type>(
            time_derivative_type::utils_hierarchy( vspace_ ), time_derivative_type::params_hierarchy() );
        time_derivative_->set_dt_inf( dt_inf_ );
        time_derivative_->set_previous_state( solution_ );

        scheduler_ = std::make_unique<scheduler_type>( scheduler_type::utils_hierarchy(), scheduler_params_ );

        // Time-dependent operators (used for solving the time-dependent equation)
        jacobi_op_ = std::make_shared<jacobi_op_type>(
            jacobi_op_type::utils_hierarchy( vspace_, step_, cond_, op_dist_, part_, periodic_flags, dist_, time_derivative_ ),
            jacobi_params_ );
        ch_op_ = std::make_shared<cahn_hilliard_op_type>(
            cahn_hilliard_op_type::utils_hierarchy( vspace_, step_, cond_, op_dist_, rhs_, jacobi_op_, time_derivative_ ),
            ch_params_ );

        // Stationary operators (used for checking time convergence to stationary solution)
        time_derivative_stationary_ = std::make_shared<time_derivative_type>(
            time_derivative_type::utils_hierarchy( vspace_ ), time_derivative_type::params_hierarchy() );
        jacobi_op_stationary_ = std::make_shared<jacobi_op_type>(
            jacobi_op_type::utils_hierarchy( vspace_, step_, cond_, op_dist_, part_, periodic_flags, dist_, time_derivative_stationary_ ),
            jacobi_params_ );
        ch_op_stationary_ = std::make_shared<cahn_hilliard_op_type>(
            cahn_hilliard_op_type::utils_hierarchy( vspace_, step_, cond_, op_dist_, rhs_, jacobi_op_stationary_, time_derivative_stationary_ ),
            ch_params_ );

        free_energy_ = std::make_unique<free_energy_type>(
            free_energy_type::utils_hierarchy( vspace_, step_, cond_, op_dist_ ), free_energy_params_ );

        // Mask vector used to pull out the psi component of a global (MPI-reduced) sum via scalar_prod,
        // mirroring the trick free_energy_t uses to separate phobic/philic contributions.
        vspace_->init_vector( e_psi_ );
        {
            typename vector_type::view_type e_psi_view( e_psi_, false );
            for ( int i = 0; i < range_[0]; i++ )
            {
                for ( int j = 0; j < range_[1]; j++ )
                {
                    for ( int k = 0; k < range_[2]; k++ )
                    {
                        e_psi_view( i, j, k, 0 ) = scalar_type( 1 );
                        e_psi_view( i, j, k, 1 ) = scalar_type( 0 );
                    }
                }
            }
            e_psi_view.release();
        }

        newton_solver_ = std::make_shared<newton_solver_type>(
            newton_solver_type::utils_hierarchy( backend_, vspace_ ), newton_params_ );
    }

    backend_type &             backend_;
    log_type &                 log_;
    comm_info_type             comm_world_;
    cahn_hilliard_run_options  run_;

    newton_params_type          newton_params_;
    jacobi_op_params_type       jacobi_params_;
    cahn_hilliard_op_params_type ch_params_;
    free_energy_params_type     free_energy_params_;
    initial_condition_params_type ic_params_;
    scheduler_params_type       scheduler_params_;

    std::unique_ptr<domain_layout_type> layout_;
    long long                   total_dofs_ = 0;

    scalar_type gamma_          = physics_defaults<scalar_type>::gamma;
    scalar_type dt_inf_         = scalar_type( 1 );
    scalar_type time_tol_       = std::is_same<scalar_type, float>::value ? scalar_type( 5e-6f ) : scalar_type( 1e-10 );
    int         max_steps_      = 10;
    int         max_retries_    = 10;
    int         max_time_steps_ = 10;
    std::string scalar_label_;

    grid_step_type      step_;
    idx_nd_type         range_;
    part_type           part_;
    boundary_cond_type  cond_;
    dist_ptr            dist_;
    dist_ptr            op_dist_;
    vector_space_ptr    vspace_;
    vector_type         solution_;
    vector_type         rhs_;
    vector_type         e_psi_;

    time_derivative_ptr           time_derivative_;
    time_derivative_ptr           time_derivative_stationary_;
    std::unique_ptr<scheduler_type> scheduler_;

    std::shared_ptr<jacobi_op_type>       jacobi_op_;
    std::shared_ptr<cahn_hilliard_op_type> ch_op_;
    std::shared_ptr<jacobi_op_type>       jacobi_op_stationary_;
    std::shared_ptr<cahn_hilliard_op_type> ch_op_stationary_;
    std::unique_ptr<free_energy_type>     free_energy_;
    std::unique_ptr<writer_type>          writer_;
    std::shared_ptr<newton_solver_type>   newton_solver_;
};

} // namespace tests

#endif // __TESTS_CAHN_HILLIARD_ENV_H__
