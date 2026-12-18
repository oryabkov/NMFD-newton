#ifndef __TESTS_PARAVIEW_OUTPUT_H__
#define __TESTS_PARAVIEW_OUTPUT_H__

#include <array>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "output_config.h"
#include "output_io_common.h"
#include "vtk_image_writer.h"
#include "vtk_pvd_writer.h"

namespace tests
{

/**
 * Cahn-Hilliard frame writer for ParaView: one .vti per saved step plus a
 * frames.pvd collection sorted by absolute step number. Works for both a single
 * rectangular domain and composite domains (the global bounding box with an
 * extra UInt8 PointData mask; holes remain zero-filled).
 */
template <class VectorSpace, class Layout, class Part, template <class> class BinaryFile>
class paraview_output
{
public:
    using scalar_type = typename VectorSpace::scalar_type;
    using vector_type = typename VectorSpace::vector_type;
    using comm_type   = typename Part::comm_info_type;

    paraview_output(
        const Layout &layout, const Part &part, const std::string &output_dir,
        const paraview_output_options &options
    )
        : layout_( layout ), part_( part ), multi_domain_( layout.is_multi_domain() ),
          directory_( output_io_detail::resolve_path( output_dir, options.directory ) ),
          pvd_( output_io_detail::join_path( directory_, "frames.pvd" ), part.comm_info.myid == 0 )
    {
        if ( part_.comm_info.myid == 0 )
            output_io_detail::create_directories( directory_ );
        output_io_detail::barrier( part_.comm_info );
    }

    const std::string &directory() const noexcept
    {
        return directory_;
    }

    static std::string frame_name( long long step )
    {
        std::ostringstream name;
        name << "frame_" << std::setw( 6 ) << std::setfill( '0' ) << step << ".vti";
        return name.str();
    }

    std::string frame_path( long long step ) const
    {
        return output_io_detail::join_path( directory_, frame_name( step ) );
    }

    void write_frame( long long step, const vector_type &solution )
    {
        const auto loc_size = part_.get_own_loc_rect().calc_size();

        const std::array<long long, 3> global_dims = {
            static_cast<long long>( part_.dom_size[0] ),
            static_cast<long long>( part_.dom_size[1] ),
            static_cast<long long>( part_.dom_size[2] )
        };
        const std::array<long long, 3> local_offset = {
            static_cast<long long>( part_.get_own_rect().i1[0] ),
            static_cast<long long>( part_.get_own_rect().i1[1] ),
            static_cast<long long>( part_.get_own_rect().i1[2] )
        };
        const std::array<long long, 3> local_dims = {
            static_cast<long long>( loc_size[0] ),
            static_cast<long long>( loc_size[1] ),
            static_cast<long long>( loc_size[2] )
        };
        const auto physical_origin = layout_.get_physical_origin();
        const auto grid_step       = layout_.get_step();
        const std::array<double, 3> origin = {
            static_cast<double>( physical_origin[0] ),
            static_cast<double>( physical_origin[1] ),
            static_cast<double>( physical_origin[2] )
        };
        const std::array<double, 3> spacing = {
            static_cast<double>( grid_step[0] ),
            static_cast<double>( grid_step[1] ),
            static_cast<double>( grid_step[2] )
        };

        std::vector<vtk_field_desc> fields;
        fields.push_back( { "psi", vtk_data_type::float32, 1 } );
        fields.push_back( { "phi", vtk_data_type::float32, 1 } );
        if ( multi_domain_ )
            fields.push_back( { "mask", vtk_data_type::uint8, 1 } );

        const int loc_nx = static_cast<int>( loc_size[0] );
        typename vector_type::view_type view( solution, true );
        auto row_fill = [&]( int field_index, long long j, long long k, char *dst ) {
            if ( field_index == 0 || field_index == 1 )
            {
                float *out = reinterpret_cast<float *>( dst );
                for ( int i = 0; i < loc_nx; ++i )
                    out[i] = static_cast<float>(
                        view( i, static_cast<int>( j ), static_cast<int>( k ), field_index )
                    );
            }
            else
            {
                std::memset( dst, 1, static_cast<std::size_t>( loc_nx ) );
            }
        };

        write_vti_frame<BinaryFile>(
            part_.comm_info, frame_path( step ), global_dims, local_offset, local_dims, origin, spacing, fields,
            row_fill
        );
        view.release();

        if ( part_.comm_info.myid == 0 )
        {
            pvd_.add( static_cast<double>( step ), frame_name( step ) );
            pvd_.write();
        }
    }

private:
    const Layout &                       layout_;
    const Part &                         part_;
    bool                                 multi_domain_ = false;
    std::string                          directory_;
    vtk_pvd_writer                       pvd_;
};

} // namespace tests

#endif // __TESTS_PARAVIEW_OUTPUT_H__
