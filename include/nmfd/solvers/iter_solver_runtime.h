// Copyright © 2020-2025 Ryabkov Oleg Igorevich, Evstigneev Nikolay Mikhaylovitch

// This file is part of NMFD.

// NMFD is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, version 2 only of the License.

// NMFD is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.

// You should have received a copy of the GNU General Public License
// along with NMFD.  If not, see <http://www.gnu.org/licenses/>.

#ifndef __NMFD_ITER_SOLVER_RUNTIME_H__
#define __NMFD_ITER_SOLVER_RUNTIME_H__

#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#ifdef NMFD_ENABLE_NLOHMANN
#include <nlohmann/json.hpp>
#endif
#include <nmfd/detail/algo_hierarchy_creator.h>
#include "iter_solver_base.h"

namespace nmfd
{
namespace solvers
{

/// Runtime dispatch over the concrete linear solvers: one child held behind iter_solver_base.
template
<
    class VectorOperations, class Monitor, class Log, class LinearOperator,
    class Preconditioner, class Gmres, class Jacobi
>
class iter_solver_runtime
{
public:
    using linsolver_base_t = iter_solver_base<VectorOperations,Monitor,Log,LinearOperator,Preconditioner>;
    using vector_type = typename VectorOperations::vector_type;
    using linear_operator_type = LinearOperator;

    static_assert(std::is_base_of<linsolver_base_t,Gmres>::value, "Gmres must implement iter_solver_base");
    static_assert(std::is_base_of<linsolver_base_t,Jacobi>::value, "Jacobi must implement iter_solver_base");

    struct params_hierarchy
    {
        std::string type;
        typename Gmres::params_hierarchy  gmres;
        typename Jacobi::params_hierarchy jacobi;

        params_hierarchy(const std::string &log_prefix = "", const std::string &log_name = "iter_solver_runtime::") :
            type("gmres"),
            gmres(log_prefix, log_name + "gmres::"),
            jacobi(log_prefix, log_name + "jacobi::")
        {
        }
#ifdef NMFD_ENABLE_NLOHMANN
        void from_json(const nlohmann::json &j)
        {
            type = j.value("type", type);
            if (type == "gmres")
                gmres.from_json(j);
            else if (type == "jacobi")
                jacobi.from_json(j);
            else
                throw std::runtime_error("iter_solver_runtime::wrong type: " + type);
        }
        nlohmann::json to_json() const
        {
            nlohmann::json j, j_type{{"type", type}};
            if (type == "gmres")
                j = gmres.to_json();
            else if (type == "jacobi")
                j = jacobi.to_json();
            else
                throw std::runtime_error("iter_solver_runtime::wrong type: " + type);
            j.insert(j_type.begin(), j_type.end());
            return j;
        }
#endif
    };
    /// gmres carries the widest utils subtree; jacobi takes the common fields out of it.
    using utils_hierarchy = typename Gmres::utils_hierarchy;

    iter_solver_runtime(
        const utils_hierarchy& utils,
        const params_hierarchy& prm = params_hierarchy()
    ) : type_(prm.type)
    {
        if (prm.type == "gmres")
        {
            solver_ = std::unique_ptr<linsolver_base_t>(new Gmres(utils,prm.gmres));
        }
        else if (prm.type == "jacobi")
        {
            typename Jacobi::utils_hierarchy jacobi_utils(utils.preconditioner,utils.vec_ops,utils.log);
            solver_ = std::unique_ptr<linsolver_base_t>(new Jacobi(jacobi_utils,prm.jacobi));
        }
        else
        {
            throw std::runtime_error("iter_solver_runtime::wrong type: " + prm.type);
        }
    }

    void set_operator(std::shared_ptr<const linear_operator_type> A)
    {
        solver_->set_operator(A);
    }

    bool solve(const vector_type &b, vector_type &x) const
    {
        return solver_->solve(b,x);
    }

    const std::string& type()const
    {
        return type_;
    }

private:
    std::string                       type_;
    std::unique_ptr<linsolver_base_t> solver_;
};

}
}

#endif
