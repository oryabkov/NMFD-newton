#ifndef __NMFD_DG_BASIS_MASS_MATRIX_H__
#define __NMFD_DG_BASIS_MASS_MATRIX_H__

#include <scfd/utils/device_tag.h>
#include <scfd/utils/scalar_traits.h>

namespace nmfd
{
namespace dg
{
namespace detail
{

/// Solves S x = rhs for a symmetric positive definite n x n block using Cholesky
/// factorization. a holds the matrix on entry (MaxN x MaxN, native 2D indexing) and
/// the lower triangular Cholesky factor on exit; rhs holds x on exit. n must be <= MaxN.
/// Native indexing of fixed-size arrays is required to keep values register-allocable
/// in CUDA device code. Intended for small element-local basis mass matrix blocks.
template <class T, int MaxN>
__DEVICE_TAG__ inline void cholesky_solve_spd( T a[MaxN][MaxN], T rhs[MaxN], const int n )
{
    using tr = scfd::utils::scalar_traits<T>;

#pragma unroll
    for ( int i = 0; i < n; ++i )
    {
#pragma unroll
        for ( int j = 0; j <= i; ++j )
        {
            T s = a[i][j];
#pragma unroll
            for ( int k = 0; k < j; ++k )
                s -= a[i][k] * a[j][k];
            if ( i == j )
                a[i][i] = tr::sqrt( s );
            else
                a[i][j] = s / a[j][j];
        }
    }

#pragma unroll
    for ( int i = 0; i < n; ++i )
    {
        T s = rhs[i];
#pragma unroll
        for ( int k = 0; k < i; ++k )
            s -= a[i][k] * rhs[k];
        rhs[i] = s;
    }

#pragma unroll
    for ( int i = n - 1; i >= 0; --i )
    {
        T s = rhs[i];
#pragma unroll
        for ( int k = i + 1; k < n; ++k )
            s -= a[k][i] * rhs[k];
        rhs[i] = s / a[i][i];
    }
}

}
}
}

#endif
