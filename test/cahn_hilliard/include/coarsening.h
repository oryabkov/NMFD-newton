#ifndef __COARSENING_H__
#define __COARSENING_H__

#include <tuple>
#include <memory>
#include <string>

#include "restrictor.h"
#include "prolongator.h"

#include <scfd/communication/trivial_comm.h>
#include <scfd/communication/rect_partitioner.h>
#include <scfd/communication/rect_distributor.h>
#ifdef NMFD_ENABLE_NLOHMANN
#include <nlohmann/json.hpp>
#endif

namespace tests
{

template <class LinearOperator, class Log>
class coarsening
{
public:
    using operator_type     = LinearOperator;
    using vector_space_type = typename operator_type::vector_space_type;
    using vector_type       = typename vector_space_type::vector_type;
    using restrictor_type   = restrictor<vector_space_type, Log, typename LinearOperator::dist_type>;
    using prolongator_type  = prolongator<vector_space_type, Log, typename LinearOperator::dist_type>;

    using ordinal_type = typename vector_space_type::ordinal_type;
    using scalar_type  = typename vector_space_type::scalar_type;
    using grid_step_type = typename restrictor_type::grid_step_type;

    static const int dim        = operator_type::dim;
    static const int tensor_dim = operator_type::tensor_dim;

    using dist_type      = typename operator_type::dist_type;
    using dist_ptr       = typename operator_type::dist_ptr;
    using part_type      = typename dist_type::rect_partitioner_t;
    using comm_type      = typename dist_type::comm_type;
    using bool_vec_t     = typename dist_type::bool_vec_t;
    using big_ordinal_type = typename part_type::big_ordinal;

public:
    struct params
    {
        params( const std::string & = "", const std::string & = "" )
        {
        }
#ifdef NMFD_ENABLE_NLOHMANN
        void from_json( const nlohmann::json &j )
        {
        }
        nlohmann::json to_json() const
        {
            return nlohmann::json();
        }
#endif
    };
    using params_hierarchy = params;
    struct utils
    {
        utils() = default;
        template<class BackendT, class VecSpacePtr>
        utils( BackendT &, VecSpacePtr )
        {
        }
    };
    using utils_hierarchy = utils;

    coarsening( const utils_hierarchy &, const params_hierarchy & )
    {
    }

    std::tuple<std::shared_ptr<restrictor_type>, std::shared_ptr<prolongator_type>> next_level( const operator_type &op)
    {
        auto fine_step   = op.get_h();
        auto coarse_step = fine_step * scalar_type( 2 );

        // The restrictor reads the fine vectors, so it exchanges halos with the current level's
        // distributor. The prolongator reads the coarse ones and gets its distributor later, from
        // coarse_operator, once the coarse level exists.
        auto res = std::make_shared<restrictor_type>(
            op.get_size(), fine_step, op.get_b_cond(), op.get_partitioner().comm_info,
            op.get_mg_distributor(), op.get_space()->get_stencil(), op.get_space()->get_max_stencil_order() );
        auto pro = std::make_shared<prolongator_type>(
            op.get_size(), coarse_step, op.get_b_cond(), op.get_partitioner().comm_info,
            op.get_space()->get_stencil(), op.get_space()->get_max_stencil_order() );

        auto fine_lin = op.get_lin_vector();
        res->set_linearization_point( fine_lin );

        return std::make_tuple( res, pro );
    }

    std::shared_ptr<operator_type>
    coarse_operator( const operator_type &op, const restrictor_type &restrictor, prolongator_type &prolongator )
    {
        using Ord    = ordinal_type;
        using Scalar = scalar_type;

        auto coarse_size = op.get_size() / Ord{ 2 };
        auto coarse_h    = op.get_h() * Scalar{ 2 };

        scalar_type C = 4;
        Scalar max_h = coarse_h[0];
        for ( int i = 0; i < coarse_h.dim; ++i )
        {
            max_h = std::max(coarse_h[i], max_h);
        }
        // Scalar new_gamma = op.get_gamma();
        // Scalar new_gamma = 4 * op.get_gamma();
        Scalar new_gamma = std::max( op.get_gamma(), C*max_h*max_h );

        auto b_cond = op.get_b_cond();
        b_cond.set_gamma( new_gamma );

        // Go to the next level: halve this level's partitioner
        part_type coarse_part = op.get_partitioner();
        for ( int j = 0; j < dim; ++j )
        {
            if ( coarse_part.dom_size[j] % big_ordinal_type( 2 ) != 0 )
                throw std::runtime_error(
                    "coarsening: domain geometry is not dyadically aligned (dom_size must be even for MG)"
                );
            coarse_part.dom_size[j] /= big_ordinal_type( 2 );
        }
        for ( const auto &r : coarse_part.proc_rects )
        {
            for ( int j = 0; j < dim; ++j )
            {
                if ( r.i1[j] % big_ordinal_type( 2 ) != 0 || r.i2[j] % big_ordinal_type( 2 ) != 0 )
                    throw std::runtime_error(
                        "coarsening: domain geometry is not dyadically aligned (proc_rects must be even for MG)"
                    );
            }
        }
        for ( auto &r : coarse_part.proc_rects )
        {
            for ( int j = 0; j < dim; ++j )
            {
                r.i1[j] /= big_ordinal_type( 2 );
                r.i2[j] /= big_ordinal_type( 2 );
            }
        }

        auto coarse_dist = std::make_shared<dist_type>(); // stencil 2 / order dim, for the prolongator
        coarse_dist->init_for_tensors(
            tensor_dim, coarse_part, op.get_periodic_flags(), op.get_space()->get_stencil(),
            op.get_space()->get_max_stencil_order() );

        auto coarse_op_dist = std::make_shared<dist_type>(); // stencil 1 / order 1, for the coarse operator itself
        coarse_op_dist->init_for_tensors( tensor_dim, coarse_part, op.get_periodic_flags(), ordinal_type( 1 ), 1 );

        // Coarse vector space must carry the same stencil as the fine one
        auto coarse_vspace = std::make_shared<vector_space_type>(
            coarse_size, coarse_part.comm_info, false, op.get_space()->get_stencil(),
            op.get_space()->get_max_stencil_order() );

        auto coarse_op = std::make_shared<operator_type>(
            coarse_vspace, coarse_h, b_cond, coarse_op_dist, coarse_part, op.get_periodic_flags(),
            coarse_dist, op.get_time_derivative() );

        coarse_op->set_mobility( op.get_mobility() );
        coarse_op->set_potential( op.get_potential() );
        coarse_op->set_gamma( new_gamma );

        // Restrict the linearization point from fine to coarse level
        vector_type fine_vector = op.get_lin_vector();
        vector_type coarse_vector;
        coarse_vspace->init_vector( coarse_vector );
        restrictor.apply( fine_vector, coarse_vector, false );
        coarse_op->set_linearization_point( coarse_vector );

        // Set the prolongator's distributor, b_cond and linearization point (all coarse-level)
        prolongator.set_distributor( coarse_dist );
        prolongator.set_b_cond( b_cond );
        prolongator.set_linearization_point( coarse_vector );

        return coarse_op;
    }

    bool coarse_enough( const operator_type &op ) const
    {
        for ( const auto &r : op.get_partitioner().proc_rects )
        {
            for ( int j = 0; j < dim; ++j )
            {
                if ( r.i2[j] - r.i1[j] <= big_ordinal_type( 2 ) )
                    return true;
            }
        }
        return false;
    }
};

} // namespace tests

#endif
