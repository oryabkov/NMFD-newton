#ifndef __JACOBI_OP_H__
#define __JACOBI_OP_H__

#include "boundary.h" // for boundary conditions
#include "physics_defaults.h"
#include "kernels/jacobi_op.h"
#include "kernels/mobility.h"

#include <memory>
#include <string>
#include <scfd/static_vec/vec.h>
#include <nmfd/detail/vector_wrap.h>
#include <scfd/utils/profiling.h>

#ifdef NMFD_ENABLE_NLOHMANN
#include <nlohmann/json.hpp>
#endif

namespace tests
{

template <
    class VectorSpace,
    class Log,
    class PhobicEnergy,
    class TimeDerivative,
    class Mobility,
    class Distributor,
    /**********************************************/
    class Backend = typename VectorSpace::backend_type>
class jacobi_op
{
public:
    static const int dim        = VectorSpace::dim;
    static const int tensor_dim = VectorSpace::tensor_dim;

    using scalar_type        = typename VectorSpace::scalar_type;
    using tensor_type        = scfd::static_vec::vec<scalar_type, tensor_dim>;
    using vector_type        = typename VectorSpace::vector_type;
    using vector_space_type  = VectorSpace;
    using grid_step_type     = scfd::static_vec::vec<scalar_type, dim>;
    using boundary_cond_type = boundary_cond<VectorSpace>;
    using ordinal_type       = typename VectorSpace::ordinal_type;
    using dist_type          = Distributor;
    using dist_ptr           = std::shared_ptr<const dist_type>;
    using part_type          = typename dist_type::rect_partitioner_t;
    using bool_vec_t         = typename dist_type::bool_vec_t;

    using Ord = ordinal_type;

    using vector_space_ptr = std::shared_ptr<VectorSpace>;
    using idx_nd_type      = typename VectorSpace::idx_nd_type;

    using for_each_nd_type = typename Backend::template for_each_nd_type<dim>;

    using time_derivative_ptr = std::shared_ptr<TimeDerivative>;

public: // Especially for SYCL
    using jacobi_op_kernel = kernels::jacobi_op_kernel<
        idx_nd_type,
        scalar_type,
        tensor_type,
        vector_type,
        grid_step_type,
        boundary_cond_type,
        PhobicEnergy,
        Mobility>;

public:
    jacobi_op( vector_space_ptr vspace, grid_step_type step, boundary_cond_type b_cond, dist_ptr dist,
               part_type part, bool_vec_t periodic_flags, dist_ptr mg_dist, time_derivative_ptr time_derivative )
        : vspace_( std::move( vspace ) ), range_( vspace_->get_size() ), step_( step ), b_cond_( b_cond ),
          lin_vector_wrap_( *vspace_ ), phobic_en_(), dist_( std::move(dist) ), time_derivative_( std::move( time_derivative ) ),
          part_( std::move( part ) ), periodic_flags_( periodic_flags ), mg_dist_( std::move( mg_dist ) )
    {
        params_.gamma = physics_defaults<scalar_type>::gamma;
        vspace_->assign_scalar( 0.0, *lin_vector_wrap_ );
    }

    jacobi_op( idx_nd_type range, grid_step_type step, boundary_cond_type b_cond, dist_ptr dist,
               part_type part, bool_vec_t periodic_flags, dist_ptr mg_dist )
        : jacobi_op(
              std::make_shared<vector_space_type>( range ), step, b_cond, dist, std::move( part ), periodic_flags,
              std::move( mg_dist ), std::make_shared<TimeDerivative>( range )
          )
    {
    }

    jacobi_op( idx_nd_type range, grid_step_type step, boundary_cond_type b_cond, dist_ptr dist,
               part_type part, bool_vec_t periodic_flags, dist_ptr mg_dist, time_derivative_ptr time_derivative )
        : jacobi_op(
              std::make_shared<vector_space_type>( range ), step, b_cond, std::move( dist ), std::move( part ),
              periodic_flags, std::move( mg_dist ), std::move( time_derivative )
          )
    {
    }

    jacobi_op( vector_space_ptr vspace, grid_step_type step, boundary_cond_type b_cond, dist_ptr dist,
               part_type part, bool_vec_t periodic_flags, dist_ptr mg_dist )
        : jacobi_op( vspace, step, b_cond, std::move( dist ), std::move( part ), periodic_flags, std::move( mg_dist ),
                     std::make_shared<TimeDerivative>( vspace ) )
    {
    }

    struct params
    {
        scalar_type gamma = physics_defaults<scalar_type>::gamma;
        typename Mobility::params_hierarchy   mobility;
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
        grid_step_type       step;
        boundary_cond_type   b_cond;
        dist_ptr             dist;
        part_type            part;
        bool_vec_t           periodic_flags;
        dist_ptr             mg_dist;
        time_derivative_ptr  time_derivative;

        utils() = default;
        utils( vector_space_ptr vspace_, grid_step_type step_, boundary_cond_type b_cond_, dist_ptr dist_,
               part_type part_, bool_vec_t periodic_flags_, dist_ptr mg_dist_, time_derivative_ptr time_derivative_ )
            : vspace( std::move( vspace_ ) ), step( step_ ), b_cond( b_cond_ ), dist( std::move( dist_ ) ),
              part( std::move( part_ ) ), periodic_flags( periodic_flags_ ), mg_dist( std::move( mg_dist_ ) ),
              time_derivative( std::move( time_derivative_ ) )
        {
        }
    };
    using utils_hierarchy = utils;

    jacobi_op( const utils_hierarchy &utils, const params_hierarchy &prm = params_hierarchy() )
        : jacobi_op( utils.vspace, utils.step, utils.b_cond, utils.dist, utils.part, utils.periodic_flags,
                     utils.mg_dist, utils.time_derivative )
    {
        mobility_  = Mobility( typename Mobility::utils_hierarchy(), prm.mobility );
        phobic_en_ = PhobicEnergy( typename PhobicEnergy::utils_hierarchy(), prm.potential );
        params_    = prm;
    }

    const params_hierarchy &get_params() const noexcept
    {
        return params_;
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

    void set_mobility( const Mobility &mobility )
    {
        mobility_ = mobility;
    }
    void set_potential( const PhobicEnergy &potential )
    {
        phobic_en_ = potential;
    }
    void set_gamma( scalar_type gamma )
    {
        params_.gamma = gamma;
    }

    void set_distributor( dist_ptr dist )
    {
        dist_ = std::move( dist );
    }

    const dist_ptr &get_distributor() const noexcept
    {
        return dist_;
    }

    const part_type &get_partitioner() const noexcept
    {
        return part_;
    }

    const bool_vec_t &get_periodic_flags() const noexcept
    {
        return periodic_flags_;
    }

    const dist_ptr &get_mg_distributor() const noexcept
    {
        return mg_dist_;
    }

    const vector_space_ptr &get_dom_space() const noexcept
    {
        return get_space();
    }
    const vector_space_ptr &get_im_space() const noexcept
    {
        return get_space();
    }

    void set_linearization_point( const vector_type &p )
    {
        vspace_->assign( p, *lin_vector_wrap_ );
        dist_->sync( *lin_vector_wrap_ );
    }

    vector_type get_lin_vector() const
    {
        return *lin_vector_wrap_;
    }

    const time_derivative_ptr &get_time_derivative() const noexcept
    {
        return time_derivative_;
    }

    void apply( const vector_type &in, vector_type &out ) const
    {
        // Synchronized all data between processes between calling foreach
        {
            SCFD_PROFILING_SCOPED_TIC( "Comm::sync" );
            dist_->sync( in );
        }

        {
            SCFD_PROFILING_SCOPED_TIC( "Operator::apply" );
            for_each_nd_type for_each_nd_inst;
            for_each_nd_inst(
                jacobi_op_kernel{
                    in,
                    out,
                    *lin_vector_wrap_,
                    range_,
                    step_,
                    b_cond_,
                    phobic_en_,
                    mobility_,
                    time_derivative_->get_dt_inf(),
                    params_.gamma
                },
                range_
            );
        }
    }

private:
    vector_space_ptr   vspace_;
    idx_nd_type        range_;
    grid_step_type     step_;
    boundary_cond_type b_cond_;

    using vector_wrap_t = nmfd::detail::vector_wrap<VectorSpace, true, true>;
    vector_wrap_t       lin_vector_wrap_;
    PhobicEnergy        phobic_en_;
    Mobility            mobility_;
    params_hierarchy    params_;
    time_derivative_ptr time_derivative_;

    dist_ptr dist_;
    part_type part_;
    bool_vec_t periodic_flags_;
    dist_ptr mg_dist_;
};

} // namespace tests

#endif
