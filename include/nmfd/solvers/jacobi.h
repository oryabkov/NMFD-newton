#ifndef __NMFD_SOLVERS_JACOBI_H__
#define __NMFD_SOLVERS_JACOBI_H__

#include "../detail/vector_wrap.h"
#include "iter_solver_base.h"

#include <memory>
#include <string>
#ifdef NMFD_ENABLE_NLOHMANN
#include <nlohmann/json.hpp>
#endif
#include <nmfd/detail/algo_hierarchy_creator.h>
#include <scfd/utils/profiling.h>
#include <scfd/utils/logged_obj_base.h>

namespace nmfd
{
namespace solvers
{

template <class VectorOp, class LaplaceOp, class Precond, class Monitor, class Log>
class jacobi : public iter_solver_base<VectorOp, Monitor, Log, LaplaceOp, Precond>
{
    using parent_t            = iter_solver_base<VectorOp, Monitor, Log, LaplaceOp, Precond>;
    using logged_obj_t        = typename parent_t::logged_obj_t;
    using logged_obj_params_t = typename parent_t::logged_obj_params_t;

public:
    using scalar_type = typename VectorOp::scalar_type;
    using vector_type = typename VectorOp::vector_type;
    using vector_space_type = VectorOp;

    using vector_operation_type = VectorOp;
    using laplace_operator_type = LaplaceOp;
    using preconditioner_type   = Precond;

    using log_type     = Log;
    using monitor_type = Monitor;

    using vector_operation_ptr = std::shared_ptr<VectorOp>;
    using laplace_operator_ptr = std::shared_ptr<LaplaceOp>;
    using preconditioner_ptr   = std::shared_ptr<Precond>;

    struct params : public logged_obj_params_t
    {
        typename monitor_type::params monitor;

        params(const std::string& log_prefix = "", const std::string& log_name = "jacobi::")
            : logged_obj_params_t(0, log_prefix + log_name),
              monitor(typename Monitor::params(this->log_msg_prefix)) // TODO
        {}
#ifdef NMFD_ENABLE_NLOHMANN
        void from_json(const nlohmann::json& j)
        {
            monitor.from_json(j.at("monitor"));
        }
        nlohmann::json to_json() const
        {
            return nlohmann::json{
                {"type", "jacobi"},
                {"monitor", monitor.to_json()}
            };
        }
#endif
    };
    struct utils
    {
        std::shared_ptr<vector_operation_type> vec_ops;
        Log *log;
        utils() = default;
        utils(std::shared_ptr<vector_operation_type> vec_ops_, Log *log_ = nullptr) :
            vec_ops(std::move(vec_ops_)), log(log_)
        {
        }
        template<class Backend>
        utils(Backend &backend, std::shared_ptr<vector_space_type>) : utils(nullptr, &backend.log())
        {
        }
    };
    NMFD_ALGO_HIERARCHY_TYPES_DEFINE( jacobi, Precond, preconditioner )

private:
    using vector_wrap_t = nmfd::detail::vector_wrap<VectorOp, true, true>;

    params                prms;
    mutable vector_wrap_t tmp_wrap_;

protected:
    using parent_t::monitor_;
    using parent_t::prec_;
    using parent_t::vec_ops_;

public:
    jacobi(
        vector_operation_ptr vec_ops,
        log_type*            log  = nullptr, // Not sure this is a good idea
        const params&        prm  = {},
        preconditioner_ptr   prec = nullptr
    )
        : parent_t{std::move(vec_ops), log, prm, prm.monitor, std::move(prec)},
          prms(prm),
          tmp_wrap_(*vec_ops_)
    {}

    jacobi(
        laplace_operator_ptr A,
        vector_operation_ptr vec_ops,
        log_type*            log  = nullptr, // Not sure this is a good idea
        const params&        prm  = {},
        preconditioner_ptr   prec = nullptr
    )
        : jacobi(vec_ops, log, prm, prec)
    {
        parent_t::set_operator(A);
    }

    jacobi(
        const utils_hierarchy& utils,
        const params_hierarchy& prm = params_hierarchy()
    )
        : jacobi(
              utils.vec_ops, utils.log, prm,
              nmfd::detail::algo_hierarchy_creator<preconditioner_type>::get(utils.preconditioner, prm.preconditioner)
          )
    {}

    bool
    solve(const laplace_operator_type& A, const vector_type& rhs, vector_type& x) const override
    {
        SCFD_PROFILING_SCOPED_TIC_PRINT( "Jacobi::solve", logged_obj_t::log_ );
        A.apply(x, *tmp_wrap_);
        vec_ops_->add_lin_comb(scalar_type{-1}, rhs, scalar_type{1}, *tmp_wrap_);
        // Now, tmp represents residual

        monitor_.start(rhs);
        while (!monitor_.check_finished(x, *tmp_wrap_))
        {
            ++monitor_;
            SCFD_PROFILING_SCOPED_TIC( "Jacobi::iteration" );
            // tmp := P(Ax - b);
            prec_->apply(*tmp_wrap_);
            // x   := x - P(Ax - b);
            vec_ops_->add_lin_comb(scalar_type{-1}, *tmp_wrap_, scalar_type{1}, x);
            // tmp := Laplace(x) = Ax;
            A.apply(x, *tmp_wrap_);
            // tmp := Ax - b;
            vec_ops_->add_lin_comb(scalar_type{-1}, rhs, scalar_type{1}, *tmp_wrap_);
        }

        auto res = monitor_.converged();
        if (!res)
        {
            logged_obj_t::error_f("solve: linear solver failed to converge");
        }

        return res;
    }

    bool solve(const vector_type& b, vector_type& x) const override
    {
        return solve(*parent_t::A_, b, x);
    }
};

} // namespace solvers
} // namespace nmfd

#endif
