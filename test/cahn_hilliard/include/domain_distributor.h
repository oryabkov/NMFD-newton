#ifndef __TESTS_CAHN_HILLIARD_DOMAIN_DISTRIBUTOR_H__
#define __TESTS_CAHN_HILLIARD_DOMAIN_DISTRIBUTOR_H__

#include <memory>

#include <scfd/arrays/tensorN_array_nd.h>
#include <scfd/static_vec/rect.h>
#include <scfd/static_vec/vec.h>
#include <scfd/utils/device_tag.h>

namespace tests
{

namespace detail
{

template <class IdxND, class VectorType>
struct zero_halo_kernel
{
    VectorType v;
    IdxND       interior;
    int         tensor_dim;

    __DEVICE_TAG__ void operator()( const IdxND &idx ) const
    {
        bool inside = true;
        for ( int a = 0; a < IdxND::dim; ++a )
        {
            if ( idx[a] < 0 || idx[a] >= interior[a] )
            {
                inside = false;
                break;
            }
        }
        if ( inside )
            return;
        for ( int c = 0; c < tensor_dim; ++c )
            v( idx, c ) = typename VectorType::value_type( 0 );
    }
};

} // namespace detail


/// TEMPORARY STUB -- KNOWN INCORRECT PLACEHOLDER.
///
/// For a single rectangular domain every halo cell is either owned by a rank or belongs to
/// an exposed physical boundary that boundary_cond handles explicitly. In a composite
/// domain (T/L channel) re-entrant corners leave some halo cells outside the union: no rank
/// owns them. Zeroing the halo before the regular exchange only avoids reading stale memory
/// (which previously produced NaNs in MG); zero is NOT the correct value for hole cells.
/// It ignores the physical boundary conditions at re-entrant corners.
///
/// TODO: replace this hack with an active-cell mask and boundary-aware restrictor /
/// prolongator coefficients (recomputed locally from the Laplacian-based projector and BCs),
/// or with algebraic multigrid. Until then this wrapper is only a deterministic band-aid.
template <class BaseDistributor, class ForEach, int Dim>
class domain_distributor
{
public:
    using base_dist_type      = BaseDistributor;
    using rect_partitioner_t  = typename BaseDistributor::rect_partitioner_t;
    using comm_type           = typename BaseDistributor::comm_type;
    using bool_vec_t          = typename BaseDistributor::bool_vec_t;

    using ord_type            = typename rect_partitioner_t::ordinal;
    using big_ord_type        = typename rect_partitioner_t::big_ordinal;
    using ord_vec_t           = scfd::static_vec::vec<ord_type, Dim>;
    using ord_rect_t          = scfd::static_vec::rect<ord_type, Dim>;

    void init_for_tensors(
        ord_type tensor_max_dim, const rect_partitioner_t &partitioner, const bool_vec_t &periodic_flags,
        ord_type stencil_size, int stencil_max_order = 1
    )
    {
        const ord_vec_t stencil_sizes = ord_vec_t::make_ones() * stencil_size;
        init_for_tensors(
            tensor_max_dim, partitioner, periodic_flags, stencil_sizes, stencil_sizes, stencil_max_order
        );
    }

    void init_for_tensors(
        ord_type tensor_max_dim, const rect_partitioner_t &partitioner, const bool_vec_t &periodic_flags,
        ord_vec_t stencil_sizes, int stencil_max_order = 1
    )
    {
        init_for_tensors(
            tensor_max_dim, partitioner, periodic_flags, stencil_sizes, stencil_sizes, stencil_max_order
        );
    }

    void init_for_tensors(
        ord_type tensor_max_dim, const rect_partitioner_t &partitioner, const bool_vec_t &periodic_flags,
        ord_vec_t stencil_sizes_lower, ord_vec_t stencil_sizes_upper, int stencil_max_order = 1
    )
    {
        base_.init_for_tensors(
            tensor_max_dim, partitioner, periodic_flags, stencil_sizes_lower, stencil_sizes_upper, stencil_max_order
        );
        stencil_lower_ = stencil_sizes_lower;
        stencil_upper_ = stencil_sizes_upper;
        tensor_dim_    = tensor_max_dim;

        init_halo_geometry( partitioner );
    }

    void init(
        const rect_partitioner_t &partitioner, const bool_vec_t &periodic_flags, ord_type stencil_size,
        int stencil_max_order = 1
    )
    {
        const ord_vec_t stencil_sizes = ord_vec_t::make_ones() * stencil_size;
        base_.init( partitioner, periodic_flags, stencil_sizes, stencil_max_order );
        store_halo_geometry( partitioner, stencil_sizes, stencil_sizes, 1 );
    }

    void init(
        const rect_partitioner_t &partitioner, const bool_vec_t &periodic_flags, ord_vec_t stencil_sizes,
        int stencil_max_order = 1
    )
    {
        base_.init( partitioner, periodic_flags, stencil_sizes, stencil_max_order );
        store_halo_geometry( partitioner, stencil_sizes, stencil_sizes, 1 );
    }

    void init(
        const rect_partitioner_t &partitioner, const bool_vec_t &periodic_flags, ord_vec_t stencil_sizes_lower,
        ord_vec_t stencil_sizes_upper, int stencil_max_order = 1
    )
    {
        base_.init( partitioner, periodic_flags, stencil_sizes_lower, stencil_sizes_upper, stencil_max_order );
        store_halo_geometry( partitioner, stencil_sizes_lower, stencil_sizes_upper, 1 );
    }

    template <class Array>
    void sync( const Array &array ) const
    {
        if ( clear_halo_ )
        {
            ForEach for_each;
            for_each( detail::zero_halo_kernel<ord_vec_t, Array>{ array, local_range_, tensor_dim_ }, halo_rect_ );
            for_each.wait();
        }
        base_.sync( array );
    }

private:
    void init_halo_geometry( const rect_partitioner_t &partitioner )
    {
        const ord_vec_t local_size = partitioner.get_own_loc_rect().calc_size();
        for ( int a = 0; a < Dim; ++a )
        {
            local_range_[a] = local_size[a];
            halo_rect_.i1[a] = -stencil_lower_[a];
            halo_rect_.i2[a] = local_size[a] + stencil_upper_[a];
        }

        long long covered_cells = 0;
        for ( const auto &r : partitioner.proc_rects )
        {
            const auto sz = r.calc_size();
            long long  n  = 1;
            for ( int a = 0; a < Dim; ++a )
                n *= static_cast<long long>( sz[a] );
            covered_cells += n;
        }
        long long total_cells = 1;
        for ( int a = 0; a < Dim; ++a )
            total_cells *= static_cast<long long>( partitioner.dom_size[a] );
        clear_halo_ = ( covered_cells < total_cells );
    }

    void store_halo_geometry(
        const rect_partitioner_t &partitioner, const ord_vec_t &stencil_lower, const ord_vec_t &stencil_upper,
        ord_type tensor_max_dim
    )
    {
        stencil_lower_ = stencil_lower;
        stencil_upper_ = stencil_upper;
        tensor_dim_    = tensor_max_dim;
        init_halo_geometry( partitioner );
    }

    mutable BaseDistributor base_;
    ord_vec_t              stencil_lower_;
    ord_vec_t              stencil_upper_;
    ord_vec_t              local_range_;
    ord_rect_t             halo_rect_;
    ord_type               tensor_dim_ = 1;
    bool                   clear_halo_ = false;
};

} // namespace tests

#endif // __TESTS_CAHN_HILLIARD_DOMAIN_DISTRIBUTOR_H__
