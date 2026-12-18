#ifndef __TESTS_VTK_IMAGE_WRITER_H__
#define __TESTS_VTK_IMAGE_WRITER_H__

#include <array>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "output_io_common.h"

namespace tests
{

enum class vtk_data_type
{
    float32,
    uint8
};

inline const char *vtk_data_type_name( vtk_data_type type )
{
    switch ( type )
    {
    case vtk_data_type::float32:
        return "Float32";
    case vtk_data_type::uint8:
        return "UInt8";
    }
    throw std::logic_error( "vtk_data_type_name: unknown type" );
}

inline std::size_t vtk_data_type_size( vtk_data_type type )
{
    switch ( type )
    {
    case vtk_data_type::float32:
        return 4;
    case vtk_data_type::uint8:
        return 1;
    }
    throw std::logic_error( "vtk_data_type_size: unknown type" );
}

struct vtk_field_desc
{
    std::string   name;
    vtk_data_type type       = vtk_data_type::float32;
    int           components = 1;
};

namespace vtk_image_detail
{

inline void checked_mul( unsigned long long &value, unsigned long long factor, const char *what )
{
    if ( factor != 0 && value > std::numeric_limits<unsigned long long>::max() / factor )
        throw std::runtime_error( std::string( "vtk_image_writer: size overflow for " ) + what );
    value *= factor;
}

inline void checked_add( unsigned long long &value, unsigned long long addend, const char *what )
{
    if ( value > std::numeric_limits<unsigned long long>::max() - addend )
        throw std::runtime_error( std::string( "vtk_image_writer: size overflow for " ) + what );
    value += addend;
}

} // namespace vtk_image_detail

/**
 * Writes a single VTK XML ImageData (.vti) frame using raw appended binary data.
 *
 * The file is written in parallel: rank 0 writes the XML header, array block
 * headers and footer; every rank writes its own local box rows at the
 * corresponding global byte offsets. The frame is first written to
 * <filename>.tmp and atomically renamed after all ranks complete.
 *
 * Data layout is [z][y][x] with x fastest; local boxes are described by
 * local_offset and local_dims within the global extents.
 *
 * fill_row is called as fill_row(field_index, local_j, local_k, char *dst)
 * and must fill one contiguous x-row (local_dims[0] * components * type_size bytes).
 */
template <template <class> class BinaryFile, class Comm, class RowFill>
void write_vti_frame(
    const Comm &comm, const std::string &filename, const std::array<long long, 3> &global_dims,
    const std::array<long long, 3> &local_offset, const std::array<long long, 3> &local_dims,
    const std::array<double, 3> &origin, const std::array<double, 3> &spacing,
    const std::vector<vtk_field_desc> &fields, RowFill &&fill_row
)
{
    using namespace vtk_image_detail;

    if ( fields.empty() )
        throw std::runtime_error( "vtk_image_writer: no fields to write" );
    for ( int a = 0; a < 3; ++a )
    {
        if ( global_dims[a] < 1 )
            throw std::runtime_error( "vtk_image_writer: global dimensions must be positive" );
        if ( local_offset[a] < 0 || local_dims[a] < 1 )
            throw std::runtime_error( "vtk_image_writer: invalid local box" );
        if ( local_offset[a] + local_dims[a] > global_dims[a] )
            throw std::runtime_error( "vtk_image_writer: local box exceeds global dimensions" );
    }

    unsigned long long point_count = 1;
    checked_mul( point_count, static_cast<unsigned long long>( global_dims[0] ), "points" );
    checked_mul( point_count, static_cast<unsigned long long>( global_dims[1] ), "points" );
    checked_mul( point_count, static_cast<unsigned long long>( global_dims[2] ), "points" );

    struct field_layout
    {
        vtk_field_desc desc;
        std::size_t    type_size = 0;
        unsigned long long data_bytes   = 0;
        unsigned long long block_offset = 0;
    };

    std::vector<field_layout> layouts;
    layouts.reserve( fields.size() );
    unsigned long long total_blocks_bytes = 0;
    for ( const auto &f : fields )
    {
        if ( f.components < 1 )
            throw std::runtime_error( "vtk_image_writer: field components must be >= 1" );
        field_layout l;
        l.desc      = f;
        l.type_size = vtk_data_type_size( f.type );
        unsigned long long bytes = point_count;
        checked_mul( bytes, static_cast<unsigned long long>( f.components ), f.name.c_str() );
        checked_mul( bytes, static_cast<unsigned long long>( l.type_size ), f.name.c_str() );
        l.data_bytes   = bytes;
        l.block_offset = total_blocks_bytes;
        checked_add( total_blocks_bytes, bytes, f.name.c_str() );
        checked_add( total_blocks_bytes, 8ULL, f.name.c_str() );
        layouts.push_back( l );
    }

    std::ostringstream xml;
    xml.imbue( std::locale::classic() );
    xml << "<VTKFile type=\"ImageData\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n";
    xml << "  <ImageData WholeExtent=\"0 " << ( global_dims[0] - 1 ) << " 0 " << ( global_dims[1] - 1 ) << " 0 "
        << ( global_dims[2] - 1 ) << "\" Origin=\"" << std::setprecision( 17 ) << origin[0] << " " << origin[1]
        << " " << origin[2] << "\" Spacing=\"" << spacing[0] << " " << spacing[1] << " " << spacing[2] << "\">\n";
    xml << "    <Piece Extent=\"0 " << ( global_dims[0] - 1 ) << " 0 " << ( global_dims[1] - 1 ) << " 0 "
        << ( global_dims[2] - 1 ) << "\">\n";
    xml << "      <PointData Scalars=\"" << fields.front().name << "\">\n";
    for ( const auto &l : layouts )
    {
        xml << "        <DataArray type=\"" << vtk_data_type_name( l.desc.type ) << "\" Name=\"" << l.desc.name
            << "\"";
        if ( l.desc.components > 1 )
            xml << " NumberOfComponents=\"" << l.desc.components << "\"";
        xml << " format=\"appended\" offset=\"" << l.block_offset << "\"/>\n";
    }
    xml << "      </PointData>\n";
    xml << "    </Piece>\n";
    xml << "  </ImageData>\n";
    xml << "  <AppendedData encoding=\"raw\">\n   _";
    const std::string prefix = xml.str();
    const std::string suffix = "\n  </AppendedData>\n</VTKFile>\n";
    const unsigned long long appended_base = prefix.size();

    unsigned long long total_size = appended_base;
    checked_add( total_size, total_blocks_bytes, "file size" );
    checked_add( total_size, suffix.size(), "file size" );

    for ( const auto &l : layouts )
    {
        const unsigned long long row_bytes = static_cast<unsigned long long>( local_dims[0] ) * l.type_size *
                                             static_cast<unsigned long long>( l.desc.components );
        if ( row_bytes > static_cast<unsigned long long>( std::numeric_limits<int>::max() ) )
            throw std::runtime_error( "vtk_image_writer: x-row is too large for a single write" );
    }

    const std::string tmp_path = filename + ".tmp";
    const std::string parent   = output_io_detail::parent_directory( filename );
    if ( comm.myid == 0 )
    {
        output_io_detail::create_directories( parent.empty() ? "." : parent );
        output_io_detail::remove_if_exists( tmp_path );
    }
    output_io_detail::barrier( comm );

    {
        BinaryFile<char> file( comm, tmp_path );
        file.size( static_cast<long long>( total_size ) );
        output_io_detail::barrier( comm );

        if ( comm.myid == 0 )
        {
            file.write_at( 0, prefix.data(), static_cast<int>( prefix.size() ) );
            for ( const auto &l : layouts )
            {
                const std::uint64_t block_bytes = static_cast<std::uint64_t>( l.data_bytes );
                file.write_at(
                    static_cast<long long>( appended_base + l.block_offset ),
                    reinterpret_cast<const char *>( &block_bytes ), static_cast<int>( sizeof( block_bytes ) )
                );
            }
            file.write_at(
                static_cast<long long>( appended_base + total_blocks_bytes ), suffix.data(),
                static_cast<int>( suffix.size() )
            );
        }
        output_io_detail::barrier( comm );

        std::vector<char> row_buffer( static_cast<std::size_t>( 0 ) );
        for ( std::size_t fi = 0; fi < layouts.size(); ++fi )
        {
            const auto &l          = layouts[fi];
            const int row_bytes = static_cast<int>(
                static_cast<unsigned long long>( local_dims[0] ) * l.type_size *
                static_cast<unsigned long long>( l.desc.components )
            );
            row_buffer.resize( static_cast<std::size_t>( row_bytes ) );
            const unsigned long long bytes_per_point =
                l.type_size * static_cast<unsigned long long>( l.desc.components );

            for ( long long k = 0; k < local_dims[2]; ++k )
            {
                const unsigned long long z = static_cast<unsigned long long>( local_offset[2] + k );
                for ( long long j = 0; j < local_dims[1]; ++j )
                {
                    const unsigned long long y = static_cast<unsigned long long>( local_offset[1] + j );
                    const unsigned long long x0 = static_cast<unsigned long long>( local_offset[0] );
                    fill_row( static_cast<int>( fi ), j, k, row_buffer.data() );

                    const unsigned long long global_row_point =
                        ( z * static_cast<unsigned long long>( global_dims[1] ) + y ) *
                            static_cast<unsigned long long>( global_dims[0] ) +
                        x0;
                    const unsigned long long data_offset = global_row_point * bytes_per_point;
                    const unsigned long long file_offset = appended_base + l.block_offset + 8ULL + data_offset;
                    file.write_at(
                        static_cast<long long>( file_offset ), row_buffer.data(), row_bytes
                    );
                }
            }
        }
        output_io_detail::barrier( comm );
    }

    output_io_detail::barrier( comm );
    if ( comm.myid == 0 )
        output_io_detail::rename_replace( tmp_path, filename );
    output_io_detail::barrier( comm );
}

} // namespace tests

#endif // __TESTS_VTK_IMAGE_WRITER_H__
