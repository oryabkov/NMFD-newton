#ifndef __TESTS_CAHN_HILLIARD_DOMAIN_LAYOUT_H__
#define __TESTS_CAHN_HILLIARD_DOMAIN_LAYOUT_H__

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "balancer.h"
#include "domain.h"

namespace tests
{

template <class VectorSpace, class Partitioner>
class domain_layout
{
public:
    static const int dim        = VectorSpace::dim;
    static const int tensor_dim = VectorSpace::tensor_dim;

    using scalar_type      = typename VectorSpace::scalar_type;
    using domain_type      = domain<VectorSpace>;
    using domain_params    = typename domain_type::params_hierarchy;
    using boundary_cond_type = boundary_cond<VectorSpace>;
    using boundary_cond_params_type = typename boundary_cond_type::params_hierarchy;

    using part_type            = Partitioner;
    using ord_type             = typename part_type::ordinal;
    using big_ord_type         = typename part_type::big_ordinal;
    using comm_info_type       = typename part_type::comm_info_type;
    using big_idx_type         = typename part_type::big_ord_vec_t;
    using big_rect_type        = typename part_type::big_ord_rect_t;
    using periodic_flags_type  = scfd::static_vec::vec<bool, dim>;
    using idx_nd_type          = scfd::static_vec::vec<int, dim>;
    using grid_step_type       = scfd::static_vec::vec<scalar_type, dim>;
    using rect_type            = scfd::static_vec::rect<int, dim>;
    using balancer_type        = balancer<dim, ord_type, big_ord_type, tensor_dim, scalar_type>;

    domain_layout(
        const std::vector<domain_type> &domains, const comm_info_type &comm_info, scalar_type gamma
    )
        : comm_info_( comm_info ), gamma_( gamma ), physical_origin_( grid_step_type::make_zero() ),
          local_offset_( idx_nd_type::make_zero() )
    {
        if ( domains.empty() )
            throw std::runtime_error( "domain_layout: at least one domain is required" );

        for ( const auto &d : domains )
            validate_domain_basics( d );

        if ( domains.size() == 1 )
            build_single( domains[0] );
        else
            build_composite( domains );
    }

    bool is_multi_domain() const noexcept
    {
        return multi_domain_;
    }

    int get_num_domains() const noexcept
    {
        return static_cast<int>( effective_domains_.size() );
    }

    const part_type &get_partitioner() const noexcept
    {
        return part_;
    }

    const idx_nd_type &get_local_range() const noexcept
    {
        return local_range_;
    }

    const idx_nd_type &get_local_offset() const noexcept
    {
        return local_offset_;
    }

    const grid_step_type &get_step() const noexcept
    {
        return step_;
    }

    const grid_step_type &get_physical_origin() const noexcept
    {
        return physical_origin_;
    }

    const boundary_cond_params_type &get_local_bc_params() const noexcept
    {
        return local_bc_params_;
    }

    const periodic_flags_type &get_periodic_flags() const noexcept
    {
        return periodic_flags_;
    }

    const std::vector<domain_type> &get_effective_domains() const noexcept
    {
        return effective_domains_;
    }

    long long get_total_cells() const noexcept
    {
        return total_cells_;
    }

    const comm_info_type &get_comm_info() const noexcept
    {
        return comm_info_;
    }

private:
    static void validate_domain_basics( const domain_type &dom )
    {
        const auto &p = dom.get_params();
        for ( int a = 0; a < dim; ++a )
        {
            if ( p.n[a] <= 0 )
                throw std::runtime_error( "domain_layout: Nx, Ny, Nz must be positive" );
            if ( !( p.length[a] > scalar_type( 0 ) ) )
                throw std::runtime_error( "domain_layout: Lx, Ly, Lz must be positive" );
        }
    }

    static scalar_type tolerance()
    {
        return std::is_same<scalar_type, float>::value ? scalar_type( 1e-4 ) : scalar_type( 1e-9 );
    }

    static void copy_bc_tables(
        const boundary_cond_params_type &bc, int left[dim][tensor_dim], int right[dim][tensor_dim],
        scalar_type left_value[dim][tensor_dim], scalar_type right_value[dim][tensor_dim]
    )
    {
        for ( int a = 0; a < dim; ++a )
        {
            for ( int c = 0; c < tensor_dim; ++c )
            {
                left[a][c]        = bc.left[a][c];
                right[a][c]       = bc.right[a][c];
                left_value[a][c]  = bc.left_value[a][c];
                right_value[a][c] = bc.right_value[a][c];
            }
        }
    }

    void build_single( const domain_type &dom )
    {
        multi_domain_ = false;

        if ( comm_info_.num_procs < 1 || ( comm_info_.num_procs & ( comm_info_.num_procs - 1 ) ) != 0 )
            throw std::runtime_error( "process count must be a power of two." );

        step_ = dom.get_step();

        domain_type effective = dom;
        effective.get_boundary_conditions().gamma = gamma_;
        effective.get_boundary_conditions().validate_periodic_symmetry();

        const auto &p = effective.get_params();
        big_idx_type dom_sz(
            static_cast<big_ord_type>( p.n[0] ), static_cast<big_ord_type>( p.n[1] ),
            static_cast<big_ord_type>( p.n[2] )
        );

        part_.comm_info = comm_info_;
        part_.dom_size  = dom_sz;

        balancer_type bal;

        std::vector<big_rect_type> proc_rects;
        big_rect_type              my_own_glob_rect;
        int                        left_bc[dim][tensor_dim];
        int                        right_bc[dim][tensor_dim];
        scalar_type                left_value[dim][tensor_dim];
        scalar_type                right_value[dim][tensor_dim];
        periodic_flags_type        periodic_flags;
        int                        global_left[dim][tensor_dim];
        int                        global_right[dim][tensor_dim];
        scalar_type                global_left_value[dim][tensor_dim];
        scalar_type                global_right_value[dim][tensor_dim];
        copy_bc_tables(
            effective.get_boundary_conditions(), global_left, global_right, global_left_value, global_right_value
        );

        bal.balance(
            dom_sz, comm_info_.num_procs, comm_info_.myid, global_left, global_right, global_left_value,
            global_right_value, proc_rects, my_own_glob_rect, left_bc, right_bc, left_value, right_value,
            periodic_flags
        );
        part_.proc_rects = proc_rects;

        rect_type my_own_loc_rect = rect_type( idx_nd_type::make_zero(), my_own_glob_rect.calc_size() );
        local_range_              = my_own_loc_rect.calc_size();
        for ( int a = 0; a < dim; ++a )
            local_offset_[a] = static_cast<int>( my_own_glob_rect.i1[a] );

        periodic_flags_ = periodic_flags;
        physical_origin_ = p.origin;
        local_bc_params_ = boundary_cond_params_type(
            left_bc, right_bc, left_value, right_value, gamma_, p.boundary_conditions.cos_theta
        );

        effective_domains_.clear();
        effective_domains_.push_back( effective );
        total_cells_ = static_cast<long long>( p.n[0] ) * static_cast<long long>( p.n[1] ) *
                       static_cast<long long>( p.n[2] );
    }

    void build_composite( const std::vector<domain_type> &domains )
    {
        multi_domain_ = true;

#ifndef SCFD_BACKEND_ENABLE_MPI
        throw std::runtime_error( "domain_layout: multi-domain configuration requires an MPI build" );
#endif

        const int n_domains = static_cast<int>( domains.size() );
        if ( comm_info_.num_procs % n_domains != 0 )
            throw std::runtime_error(
                "domain_layout: multi-domain configuration requires num_procs to be a multiple of the number of domains"
            );

        const int ranks_per_domain = comm_info_.num_procs / n_domains;
        if ( ranks_per_domain < 1 || ( ranks_per_domain & ( ranks_per_domain - 1 ) ) != 0 )
            throw std::runtime_error(
                "domain_layout: multi-domain configuration requires num_procs = n_domains * 2^k"
            );

        step_ = domains[0].get_step();
        const scalar_type tol = tolerance();
        for ( size_t d = 1; d < domains.size(); ++d )
        {
            const grid_step_type h = domains[d].get_step();
            for ( int a = 0; a < dim; ++a )
            {
                const scalar_type scale = std::max( scalar_type( 1 ), std::max( std::abs( step_[a] ), std::abs( h[a] ) ) );
                if ( std::abs( h[a] - step_[a] ) > tol * scale )
                    throw std::runtime_error(
                        "domain_layout: all domains must share the same grid step (Lx/Nx, Ly/Ny, Lz/Nz)"
                    );
            }
        }

        grid_step_type min_origin = domains[0].get_origin();
        for ( const auto &dom : domains )
        {
            const auto o = dom.get_origin();
            for ( int a = 0; a < dim; ++a )
                min_origin[a] = std::min( min_origin[a], o[a] );
        }

        std::vector<idx_nd_type> offsets( domains.size() );
        std::vector<idx_nd_type> sizes( domains.size() );
        big_idx_type             bbox = big_idx_type::make_zero();
        for ( size_t d = 0; d < domains.size(); ++d )
        {
            const auto &p = domains[d].get_params();
            for ( int a = 0; a < dim; ++a )
            {
                const scalar_type delta = ( p.origin[a] - min_origin[a] ) / step_[a];
                const long long   rounded = static_cast<long long>( std::llround( static_cast<double>( delta ) ) );
                const scalar_type scale = std::max( scalar_type( 1 ), std::abs( delta ) );
                if ( std::abs( delta - static_cast<scalar_type>( rounded ) ) > tol * scale )
                    throw std::runtime_error(
                        "domain_layout: domain origin is not aligned with the common grid step"
                    );
                offsets[d][a] = static_cast<int>( rounded );
                sizes[d][a]   = p.n[a];
                bbox[a]       = std::max(
                    bbox[a], static_cast<big_ord_type>( rounded ) + static_cast<big_ord_type>( p.n[a] )
                );
            }
        }

        std::vector<long long> covered( domains.size() * dim * 2, 0 );
        for ( size_t d = 0; d < domains.size(); ++d )
        {
            for ( size_t e = d + 1; e < domains.size(); ++e )
            {
                bool volume_overlap = true;
                for ( int a = 0; a < dim; ++a )
                {
                    const long long lo = std::max(
                        static_cast<long long>( offsets[d][a] ), static_cast<long long>( offsets[e][a] )
                    );
                    const long long hi = std::min(
                        static_cast<long long>( offsets[d][a] ) + sizes[d][a],
                        static_cast<long long>( offsets[e][a] ) + sizes[e][a]
                    );
                    if ( hi <= lo )
                    {
                        volume_overlap = false;
                        break;
                    }
                }
                if ( volume_overlap )
                    throw std::runtime_error( "domain_layout: domains overlap" );

                for ( int a = 0; a < dim; ++a )
                {
                    const long long d_end = static_cast<long long>( offsets[d][a] ) + sizes[d][a];
                    const long long e_end = static_cast<long long>( offsets[e][a] ) + sizes[e][a];
                    const bool      d_before_e = ( d_end == static_cast<long long>( offsets[e][a] ) );
                    const bool      e_before_d = ( e_end == static_cast<long long>( offsets[d][a] ) );
                    if ( !d_before_e && !e_before_d )
                        continue;

                    long long patch_area = 1;
                    for ( int b = 0; b < dim; ++b )
                    {
                        if ( b == a )
                            continue;
                        const long long lo = std::max(
                            static_cast<long long>( offsets[d][b] ), static_cast<long long>( offsets[e][b] )
                        );
                        const long long hi = std::min(
                            static_cast<long long>( offsets[d][b] ) + sizes[d][b],
                            static_cast<long long>( offsets[e][b] ) + sizes[e][b]
                        );
                        const long long ov = hi - lo;
                        if ( ov <= 0 )
                        {
                            patch_area = 0;
                            break;
                        }
                        patch_area *= ov;
                    }
                    if ( patch_area <= 0 )
                        continue;

                    if ( d_before_e )
                    {
                        covered[( d * dim + a ) * 2 + 1] += patch_area;
                        covered[( e * dim + a ) * 2 + 0] += patch_area;
                    }
                    else
                    {
                        covered[( d * dim + a ) * 2 + 0] += patch_area;
                        covered[( e * dim + a ) * 2 + 1] += patch_area;
                    }
                }
            }
        }

        effective_domains_.clear();
        effective_domains_.reserve( domains.size() );
        total_cells_ = 0;
        for ( size_t d = 0; d < domains.size(); ++d )
        {
            domain_type effective = domains[d];
            effective.get_boundary_conditions().gamma = gamma_;
            const auto &bc = effective.get_boundary_conditions();

            for ( int a = 0; a < dim; ++a )
            {
                long long face_area = 1;
                for ( int b = 0; b < dim; ++b )
                {
                    if ( b != a )
                        face_area *= sizes[d][b];
                }
                for ( int side = 0; side < 2; ++side )
                {
                    const long long cov = covered[( d * dim + a ) * 2 + side];
                    if ( cov != 0 && cov != face_area )
                        throw std::runtime_error(
                            "domain_layout: partial face contact is not supported: every domain face must be "
                            "either fully exposed or fully covered by neighbouring domains"
                        );
                    const bool internal = ( cov == face_area );
                    for ( int c = 0; c < tensor_dim; ++c )
                    {
                        const int value = ( side == 0 ) ? bc.left[a][c] : bc.right[a][c];
                        if ( internal )
                        {
                            if ( side == 0 )
                            {
                                effective.get_boundary_conditions().left[a][c]       = 0;
                                effective.get_boundary_conditions().left_value[a][c] = scalar_type( 0 );
                            }
                            else
                            {
                                effective.get_boundary_conditions().right[a][c]       = 0;
                                effective.get_boundary_conditions().right_value[a][c] = scalar_type( 0 );
                            }
                        }
                        else if ( value == 0 )
                        {
                            throw std::runtime_error(
                                "domain_layout: periodic boundary conditions are not supported for multi-domain "
                                "configurations"
                            );
                        }
                    }
                }
            }

            effective_domains_.push_back( effective );
            total_cells_ += static_cast<long long>( effective.get_size()[0] ) *
                            static_cast<long long>( effective.get_size()[1] ) *
                            static_cast<long long>( effective.get_size()[2] );
        }

        part_.comm_info = comm_info_;
        part_.dom_size  = bbox;
        part_.proc_rects.resize( comm_info_.num_procs );

        const int my_domain     = comm_info_.myid / ranks_per_domain;
        const int my_local_rank = comm_info_.myid % ranks_per_domain;

        int           my_left_bc[dim][tensor_dim];
        int           my_right_bc[dim][tensor_dim];
        scalar_type   my_left_value[dim][tensor_dim]  = {};
        scalar_type   my_right_value[dim][tensor_dim] = {};
        big_rect_type my_mapped_rect;

        balancer_type bal;
        for ( int d = 0; d < n_domains; ++d )
        {
            const auto &eff = effective_domains_[d];
            big_idx_type dom_sz(
                static_cast<big_ord_type>( eff.get_size()[0] ),
                static_cast<big_ord_type>( eff.get_size()[1] ),
                static_cast<big_ord_type>( eff.get_size()[2] )
            );
            int         global_left[dim][tensor_dim];
            int         global_right[dim][tensor_dim];
            scalar_type global_left_value[dim][tensor_dim];
            scalar_type global_right_value[dim][tensor_dim];
            copy_bc_tables(
                eff.get_boundary_conditions(), global_left, global_right, global_left_value, global_right_value
            );

            for ( int p = 0; p < ranks_per_domain; ++p )
            {
                std::vector<big_rect_type> proc_rects;
                big_rect_type              my_block_rect;
                int                        left_bc[dim][tensor_dim];
                int                        right_bc[dim][tensor_dim];
                scalar_type                left_value[dim][tensor_dim];
                scalar_type                right_value[dim][tensor_dim];
                periodic_flags_type        block_periodic_flags;
                bal.balance(
                    dom_sz, ranks_per_domain, p, global_left, global_right, global_left_value,
                    global_right_value, proc_rects, my_block_rect, left_bc, right_bc, left_value,
                    right_value, block_periodic_flags
                );

                for ( int q = 0; q < ranks_per_domain; ++q )
                {
                    big_rect_type mapped = proc_rects[q];
                    for ( int a = 0; a < dim; ++a )
                    {
                        mapped.i1[a] += offsets[d][a];
                        mapped.i2[a] += offsets[d][a];
                    }
                    part_.proc_rects[d * ranks_per_domain + q] = mapped;
                    if ( d == my_domain && p == my_local_rank && q == my_local_rank )
                        my_mapped_rect = mapped;
                }

                if ( d == my_domain && p == my_local_rank )
                {
                    for ( int a = 0; a < dim; ++a )
                    {
                        for ( int c = 0; c < tensor_dim; ++c )
                        {
                            my_left_bc[a][c]     = left_bc[a][c];
                            my_right_bc[a][c]    = right_bc[a][c];
                            my_left_value[a][c]  = left_value[a][c];
                            my_right_value[a][c] = right_value[a][c];
                        }
                    }
                }
            }
        }

        const auto mapped_size = my_mapped_rect.calc_size();
        for ( int a = 0; a < dim; ++a )
        {
            local_range_[a]  = static_cast<int>( mapped_size[a] );
            local_offset_[a] = static_cast<int>( my_mapped_rect.i1[a] );
            periodic_flags_[a] = false;
        }

        physical_origin_ = min_origin;
        local_bc_params_ = boundary_cond_params_type(
            my_left_bc, my_right_bc, my_left_value, my_right_value, gamma_,
            effective_domains_[my_domain].get_boundary_conditions().cos_theta
        );
    }

    part_type                     part_;
    periodic_flags_type           periodic_flags_;
    idx_nd_type                   local_range_;
    idx_nd_type                   local_offset_;
    grid_step_type                step_;
    grid_step_type                physical_origin_;
    boundary_cond_params_type     local_bc_params_;
    std::vector<domain_type>      effective_domains_;
    comm_info_type                comm_info_;
    scalar_type                   gamma_;
    bool                          multi_domain_ = false;
    long long                     total_cells_ = 0;
};

} // namespace tests

#endif // __TESTS_CAHN_HILLIARD_DOMAIN_LAYOUT_H__
