#ifndef __PRECONDITIONER_RUNTIME_H__
#define __PRECONDITIONER_RUNTIME_H__

#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <nmfd/preconditioners/preconditioner_interface.h>
#ifdef NMFD_ENABLE_NLOHMANN
#include <nlohmann/json.hpp>
#endif

namespace tests
{

/// Runtime dispatch over the Cahn-Hilliard preconditioners: one child held behind preconditioner_interface.
template <class Mg, class Smoother>
class preconditioner_runtime
{
public:
    using vector_space_type          = typename Mg::vector_space_type;
    using vector_type                = typename vector_space_type::vector_type;
    using operator_type              = typename Mg::operator_type;
    using preconditioner_interface_t = nmfd::preconditioners::preconditioner_interface<vector_space_type, operator_type>;

    static_assert(
        std::is_base_of<preconditioner_interface_t, Mg>::value, "Mg must implement preconditioner_interface" );
    static_assert(
        std::is_base_of<preconditioner_interface_t, Smoother>::value, "Smoother must implement preconditioner_interface" );

    struct params_hierarchy
    {
        std::string                        type;
        typename Mg::params_hierarchy      mg;
        typename Smoother::params_hierarchy diag;

        params_hierarchy( const std::string &log_prefix = "", const std::string &log_name = "preconditioner_runtime::" ) :
            type( "mg" ),
            mg( log_prefix, log_name + "mg::" ),
            diag( log_prefix, log_name + "diag::" )
        {
        }
#ifdef NMFD_ENABLE_NLOHMANN
        void from_json( const nlohmann::json &j )
        {
            type = j.value( "type", type );
            if ( type == "mg" )
                mg.from_json( j );
            else if ( type == "diag" )
                diag.from_json( j );
            else
                throw std::runtime_error( "preconditioner_runtime::wrong type: " + type );
        }
        nlohmann::json to_json() const
        {
            nlohmann::json j, j_type{ { "type", type } };
            if ( type == "mg" )
                j = mg.to_json();
            else if ( type == "diag" )
                j = diag.to_json();
            else
                throw std::runtime_error( "preconditioner_runtime::wrong type: " + type );
            j.insert( j_type.begin(), j_type.end() );
            return j;
        }
#endif
    };
    using utils_hierarchy = typename Mg::utils_hierarchy;

    preconditioner_runtime( const utils_hierarchy &utils, const params_hierarchy &prm = params_hierarchy() ) :
        type_( prm.type )
    {
        if ( prm.type == "mg" )
        {
            prec_ = std::unique_ptr<preconditioner_interface_t>( new Mg( utils, prm.mg ) );
        }
        else if ( prm.type == "diag" )
        {
            // The point-wise smoother takes everything from the operator, which arrives
            // later through set_operator, so its utils subtree stays empty.
            prec_ = std::unique_ptr<preconditioner_interface_t>(
                new Smoother( typename Smoother::utils_hierarchy(), prm.diag ) );
        }
        else
        {
            throw std::runtime_error( "preconditioner_runtime::wrong type: " + prm.type );
        }
    }

    void set_operator( std::shared_ptr<const operator_type> op )
    {
        prec_->set_operator( op );
    }

    void apply( const vector_type &rhs, vector_type &x ) const
    {
        prec_->apply( rhs, x );
    }

    /// inplace version for preconditioner interface
    void apply( vector_type &x ) const
    {
        prec_->apply( x );
    }

    const std::string &type() const
    {
        return type_;
    }

private:
    std::string                                      type_;
    std::unique_ptr<preconditioner_interface_t> prec_;
};

} // namespace tests

#endif
