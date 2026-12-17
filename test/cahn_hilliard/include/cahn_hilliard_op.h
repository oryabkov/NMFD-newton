#ifndef __CAHN_HILLIARD_OP_H__
#define __CAHN_HILLIARD_OP_H__

#include "boundary.h" // for boundary conditions
#include "physics_defaults.h"
#include "kernels/cahn_hilliard_op.h"
#include "kernels/jacobi_op.h"
#include "kernels/mobility.h"
#include "kernels/phobic_energy.h"
#include "time_derivative.h"

#include <memory>
#include <string>
#include <scfd/static_vec/vec.h>
#include <scfd/utils/profiling.h>

#ifdef NMFD_ENABLE_NLOHMANN
#include <nlohmann/json.hpp>
#endif

namespace tests
{

template <
    class VectorSpace,
    class JacobiOperator,
    class Log,
    class PhobicEnergy,
    class TimeDerivative,
    class Mobility,
    class Distributor,
    /**********************************************/
    class Backend = typename VectorSpace::backend_type>
class cahn_hilliard_op
{
public:
    static const int dim        = VectorSpace::dim;
    static const int tensor_dim = VectorSpace::tensor_dim;

    using scalar_type        = typename VectorSpace::scalar_type;
    using tensor_type        = scfd::static_vec::vec<scalar_type, tensor_dim>;
    using vector_type        = typename VectorSpace::vector_type;
    using vector_space_type  = VectorSpace;
    using grid_step_type     = scfd::static_vec::vec<scalar_type, dim>;
    using boundary_cond_type = boundary_cond<vector_space_type>;
    using ordinal_type       = typename VectorSpace::ordinal_type;
    using dist_type          = Distributor;
    using dist_ptr           = std::shared_ptr<const dist_type>;

    using Ord = ordinal_type;

    using vector_space_ptr = std::shared_ptr<VectorSpace>;
    using idx_nd_type      = typename VectorSpace::idx_nd_type;

    using for_each_nd_type = typename Backend::template for_each_nd_type<dim>;

    using jacobi_operator_type = JacobiOperator;
    using jacobi_operator_ptr  = std::shared_ptr<JacobiOperator>;

    using time_derivative_ptr = std::shared_ptr<TimeDerivative>;

public: // Especially for SYCL
    using cahn_hilliard_kernel = kernels::cahn_hilliard_op_kernel<
        idx_nd_type,
        scalar_type,
        tensor_type,
        vector_type,
        grid_step_type,
        boundary_cond_type,
        PhobicEnergy,
        Mobility>;

public:
    cahn_hilliard_op(vector_space_ptr vspace, grid_step_type step, boundary_cond_type b_cond, dist_ptr dist, vector_type rhs, jacobi_operator_ptr jacobi_op, time_derivative_ptr time_derivative)
        : vspace_( std::move( vspace ) ), range_( vspace_->get_size() ), rhs_( std::move( rhs ) ), step_( step ), b_cond_( b_cond ), dist_( std::move( dist ) ), jacobi_op_( std::move( jacobi_op ) ),
          phobic_en_(), time_derivative_( std::move( time_derivative ) )
    {
        params_.gamma = physics_defaults<scalar_type>::gamma;
    }

    cahn_hilliard_op( idx_nd_type range, grid_step_type step, boundary_cond_type b_cond, dist_ptr dist, vector_type rhs, jacobi_operator_ptr jacobi_op )
        : cahn_hilliard_op(
              std::make_shared<vector_space_type>( range ), step, b_cond, std::move( dist ), std::move( rhs ), std::move( jacobi_op ), std::make_shared<TimeDerivative>( range )
          )
    {
    }

    cahn_hilliard_op( vector_space_ptr vspace, grid_step_type step, boundary_cond_type b_cond, dist_ptr dist, vector_type rhs, jacobi_operator_ptr jacobi_op )
        : cahn_hilliard_op( vspace, step, b_cond, std::move( dist ), std::move( rhs ), std::move( jacobi_op ), std::make_shared<TimeDerivative>( vspace ) )
    {
    }

    cahn_hilliard_op(
        const vector_space_type &vspace, grid_step_type step, boundary_cond_type b_cond, dist_ptr dist, vector_type rhs, jacobi_operator_ptr jacobi_op
    )
        : cahn_hilliard_op( vspace.get_size(), step, b_cond, std::move( dist ), std::move( rhs ), jacobi_op )
    {
    }

    cahn_hilliard_op(
        idx_nd_type         range,
        grid_step_type      step,
        boundary_cond_type  b_cond,
        dist_ptr            dist,
        vector_type         rhs,
        jacobi_operator_ptr jacobi_op,
        time_derivative_ptr time_derivative
    )
        : cahn_hilliard_op(
              std::make_shared<vector_space_type>( range ), step, b_cond, std::move( dist ), std::move( rhs ), std::move( jacobi_op ), std::move( time_derivative )
          )
    {
    }

    cahn_hilliard_op(
        const vector_space_type &vspace,
        grid_step_type           step,
        boundary_cond_type       b_cond,
        dist_ptr                 dist,
        vector_type              rhs,
        jacobi_operator_ptr      jacobi_op,
        time_derivative_ptr      time_derivative
    )
        : cahn_hilliard_op( vspace.get_size(), step, b_cond, std::move( dist ), std::move( rhs ), jacobi_op, time_derivative )
    {
    }

    struct params
    {
        scalar_type gamma = physics_defaults<scalar_type>::gamma;
        typename Mobility::params_hierarchy    mobility;
        typename PhobicEnergy::params_hierarchy potential;

        params( const std::string & = "", const std::string & = "" )
        {
        }
#ifdef NMFD_ENABLE_NLOHMANN
        void from_json( const nlohmann::json &j )
        {
            gamma = j.value( "gamma", gamma );
            if ( j.contains( "mobility" ) )
                mobility.from_json( j.at( "mobility" ) );
            if ( j.contains( "potential" ) )
                potential.from_json( j.at( "potential" ) );
        }
        nlohmann::json to_json() const
        {
            return { { "gamma", gamma }, { "mobility", mobility.to_json() }, { "potential", potential.to_json() } };
        }
#endif
    };
    using params_hierarchy = params;
    struct utils
    {
        vector_space_ptr    vspace;
        grid_step_type      step;
        boundary_cond_type  b_cond;
        dist_ptr            dist;
        vector_type         rhs;
        jacobi_operator_ptr jacobi_op;
        time_derivative_ptr time_derivative;

        utils() = default;
        utils( vector_space_ptr vspace_, grid_step_type step_, boundary_cond_type b_cond_, dist_ptr dist_,
               vector_type rhs_, jacobi_operator_ptr jacobi_op_, time_derivative_ptr time_derivative_ )
            : vspace( std::move( vspace_ ) ), step( step_ ), b_cond( b_cond_ ), dist( std::move( dist_ ) ),
              rhs( std::move( rhs_ ) ), jacobi_op( std::move( jacobi_op_ ) ),
              time_derivative( std::move( time_derivative_ ) )
        {
        }
    };
    using utils_hierarchy = utils;

    cahn_hilliard_op( const utils_hierarchy &utils, const params_hierarchy &prm = params_hierarchy() )
        : cahn_hilliard_op( utils.vspace, utils.step, utils.b_cond, utils.dist, utils.rhs, utils.jacobi_op,
                            utils.time_derivative )
    {
        mobility_  = Mobility( typename Mobility::utils_hierarchy(), prm.mobility );
        phobic_en_ = PhobicEnergy( typename PhobicEnergy::utils_hierarchy(), prm.potential );
        params_    = prm;
    }

    const vector_space_ptr &get_space() const noexcept
    {
        return vspace_;
    }

    idx_nd_type get_size() const noexcept
    {
        return range_;
    }
    grid_step_type get_h() const noexcept
    {
        return step_;
    }
    boundary_cond_type get_b_cond() const noexcept
    {
        return b_cond_;
    }

    void set_distributor( dist_ptr dist )
    {
        dist_ = std::move( dist );
    }

    const dist_ptr &get_distributor() const noexcept
    {
        return dist_;
    }

    const vector_space_ptr &get_dom_space() const noexcept
    {
        return vspace_;
    }
    const vector_space_ptr &get_im_space() const noexcept
    {
        return vspace_;
    }

    void apply( const vector_type &in, vector_type &out ) const
    {
        // Synchronized all data between processes between calling foreach
        {
            SCFD_PROFILING_SCOPED_TIC( "Comm::sync" );
            dist_->sync( in );
        }

        {
            SCFD_PROFILING_SCOPED_TIC( "Newton::residual" );
            for_each_nd_type for_each_nd_inst;
            for_each_nd_inst(
                cahn_hilliard_kernel{
                    in,
                    out,
                    range_,
                    step_,
                    b_cond_,
                    phobic_en_,
                    rhs_,
                    mobility_,
                    time_derivative_->get_previous_state(),
                    time_derivative_->get_dt_inf(),
                    params_.gamma
                },
                range_
            );
        }
    }

    void set_linearization_point( const vector_type &p )
    {
        jacobi_op_->set_linearization_point( p );
    }

    const jacobi_operator_ptr &get_jacobi_operator() const noexcept
    {
        return jacobi_op_;
    }

    scalar_type get_gamma() const noexcept
    {
        return params_.gamma;
    }
    Mobility get_mobility() const noexcept
    {
        return mobility_;
    }

    PhobicEnergy get_potential() const noexcept
    {
        return phobic_en_;
    }

private:
    vector_space_ptr   vspace_;
    idx_nd_type        range_;
    vector_type        rhs_;
    grid_step_type     step_;
    boundary_cond_type b_cond_;

    jacobi_operator_ptr jacobi_op_;
    PhobicEnergy        phobic_en_;
    Mobility            mobility_;
    params_hierarchy    params_;
    time_derivative_ptr time_derivative_;

    dist_ptr dist_;
};

} // namespace tests

#endif
