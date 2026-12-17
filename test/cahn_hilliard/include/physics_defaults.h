#ifndef __TESTS_CAHN_HILLIARD_PHYSICS_DEFAULTS_H__
#define __TESTS_CAHN_HILLIARD_PHYSICS_DEFAULTS_H__

namespace tests
{


template <class Scalar>
struct physics_defaults
{
    static constexpr Scalar gamma     = Scalar( 1.0 ); // squared length of transition regions
    static constexpr Scalar D         = Scalar( 1.0 ); // diffusion coefficient
    static constexpr Scalar cos_theta = Scalar( 0.5 ); // cos of the equilibrium contact angle

    static constexpr Scalar omega     = Scalar( 3.0 ); // logarithmic potential stiffness
    static constexpr Scalar parabolic_offset = Scalar( 0.5 ); // parabolic mobility regularization
};

} // namespace tests

#endif // __TESTS_CAHN_HILLIARD_PHYSICS_DEFAULTS_H__
