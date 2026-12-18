#ifndef __TESTS_CAHN_HILLIARD_SCHEDULER_H__
#define __TESTS_CAHN_HILLIARD_SCHEDULER_H__

#include <algorithm>
#include <stdexcept>
#include <string>

#ifdef NMFD_ENABLE_NLOHMANN
#include <nlohmann/json.hpp>
#endif

namespace tests
{

template <class Scalar>
class scheduler
{
public:
    using scalar_type = Scalar;

    scheduler() = delete;

    scheduler( scalar_type dt_inf_initial, int success_threshold = 10 )
        : dt_inf_( dt_inf_initial )
        , success_threshold_( std::max( 1, success_threshold ) )
    {
        if ( !( dt_inf_ > scalar_type( 0 ) ) )
        {
            throw std::invalid_argument( "scheduler: dt_inf_initial must be > 0" );
        }
    }

    struct params
    {
        scalar_type dt_inf             = scalar_type( 1.0 );
        int         success_threshold  = 10;

        params( const std::string & = "", const std::string & = "" )
        {
        }
#ifdef NMFD_ENABLE_NLOHMANN
        void from_json( const nlohmann::json &j )
        {
            dt_inf            = j.value( "dt_inf", dt_inf );
            success_threshold = j.value( "success_threshold", success_threshold );
        }
        nlohmann::json to_json() const
        {
            return { { "dt_inf", dt_inf }, { "success_threshold", success_threshold } };
        }
#endif
    };
    using params_hierarchy = params;
    struct utils
    {
        utils() = default;
        template <class BackendT, class VecSpacePtr>
        utils( BackendT &, VecSpacePtr )
        {
        }
    };
    using utils_hierarchy = utils;

    scheduler( const utils_hierarchy & = utils_hierarchy(), const params_hierarchy &prm = params_hierarchy() )
        : scheduler( prm.dt_inf, prm.success_threshold )
    {
    }

    scalar_type get_dt_inf() const noexcept
    {
        return dt_inf_;
    }

    int get_success_streak() const noexcept
    {
        return success_streak_;
    }

    int get_success_threshold() const noexcept
    {
        return success_threshold_;
    }

    void restore_state( scalar_type dt_inf, int success_streak )
    {
        if ( !( dt_inf > scalar_type( 0 ) ) )
            throw std::invalid_argument( "scheduler: dt_inf must be > 0" );
        if ( success_streak < 0 || success_streak >= success_threshold_ )
            throw std::invalid_argument( "scheduler: success_streak out of range" );
        dt_inf_         = dt_inf;
        success_streak_ = success_streak;
    }

    void step( bool successful ) noexcept
    {
        if ( successful )
        {
            ++success_streak_;
            if ( success_streak_ >= success_threshold_ )
            {
                dt_inf_ /= scalar_type( 2 );
                success_streak_ = 0;
            }
        }
        else
        {
            success_streak_ = 0;
            dt_inf_ *= scalar_type( 2 );
        }
    }

private:
    scalar_type dt_inf_;
    int         success_streak_     = 0;
    int         success_threshold_  = 5;
};

} // namespace tests

#endif
