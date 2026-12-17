#ifndef __TIME_DERIVATIVE_H__
#define __TIME_DERIVATIVE_H__

#include <cmath>
#include <memory>
#include <string>
#include <scfd/utils/device_tag.h>
#include <scfd/static_vec/vec.h>
#include <nmfd/detail/vector_wrap.h>

#ifdef NMFD_ENABLE_NLOHMANN
#include <nlohmann/json.hpp>
#endif

#ifndef M_PI
#    define M_PI 3.14159265358979323846
#endif
#define PI M_PI

namespace tests
{

template <class VectorSpace, class TensorType>
class time_derivative
{
public:
    static const int dim        = VectorSpace::dim;
    static const int tensor_dim = VectorSpace::tensor_dim;

    using scalar_type       = typename VectorSpace::scalar_type;
    using tensor_type       = scfd::static_vec::vec<scalar_type, tensor_dim>;
    using vector_type       = typename VectorSpace::vector_type;
    using vector_space_type = VectorSpace;
    using vector_space_ptr  = std::shared_ptr<VectorSpace>;
    using idx_nd_type       = typename VectorSpace::idx_nd_type;

public:
    time_derivative( vector_space_ptr vspace )
        : vspace_( std::move( vspace ) ), previous_state_wrap_( *vspace_ )
    {
        vspace_->assign_scalar( 0.0, *previous_state_wrap_ );
    }

    time_derivative( idx_nd_type range ) : time_derivative( std::make_shared<vector_space_type>( range ) )
    {
    }

    struct params
    {
        params( const std::string & = "", const std::string & = "" )
        {
        }
#ifdef NMFD_ENABLE_NLOHMANN
        void from_json( const nlohmann::json & )
        {
        }
        nlohmann::json to_json() const
        {
            return nlohmann::json::object();
        }
#endif
    };
    using params_hierarchy = params;
    struct utils
    {
        vector_space_ptr vspace;
        explicit utils( vector_space_ptr vec_space ) : vspace( std::move( vec_space ) )
        {
        }

        template <class BackendT>
        utils( BackendT &, vector_space_ptr vec_space ) : vspace( std::move( vec_space ) )
        {
        }
    };
    using utils_hierarchy = utils;

    time_derivative( const utils_hierarchy &utils, const params_hierarchy & = params_hierarchy() )
        : time_derivative( utils.vspace )
    {
    }

    const vector_space_ptr &get_space() const noexcept
    {
        return vspace_;
    }

    vector_type get_previous_state() const
    {
        return *previous_state_wrap_;
    }

    void set_previous_state( const vector_type &state )
    {
        vspace_->assign( state, *previous_state_wrap_ );
    }

    scalar_type get_dt_inf() const
    {
        return dt_inf_;
    }

    void set_dt_inf( scalar_type dt_inf )
    {
        dt_inf_ = dt_inf;
    }


private:
    vector_space_ptr vspace_;
    scalar_type      dt_inf_ = scalar_type( 0.0 );

    using vector_wrap_t = nmfd::detail::vector_wrap<VectorSpace, true, true>;
    vector_wrap_t previous_state_wrap_;
};

} // namespace tests

#endif
