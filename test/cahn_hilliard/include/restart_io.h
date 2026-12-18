#ifndef __TESTS_RESTART_IO_H__
#define __TESTS_RESTART_IO_H__

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "output_io_common.h"

namespace tests
{

struct restart_header_info
{
    std::uint32_t version       = 0;
    std::uint32_t scalar_size   = 0;
    std::uint32_t tensor_dim    = 0;
    std::uint64_t nx            = 0;
    std::uint64_t ny            = 0;
    std::uint64_t nz            = 0;
    std::uint64_t json_size     = 0;
    std::uint64_t payload_size  = 0;
    std::uint64_t manifest_offset = 64;
    std::uint64_t payload_offset  = 64;
};

namespace restart_detail
{

constexpr std::size_t header_size = 64;
constexpr char        magic[8]    = { 'N', 'M', 'F', 'D', 'R', 'S', 'T', '1' };

inline void put_u32( char *p, std::uint32_t value )
{
    std::memcpy( p, &value, sizeof( value ) );
}

inline void put_u64( char *p, std::uint64_t value )
{
    std::memcpy( p, &value, sizeof( value ) );
}

inline std::uint32_t get_u32( const char *p )
{
    std::uint32_t value = 0;
    std::memcpy( &value, p, sizeof( value ) );
    return value;
}

inline std::uint64_t get_u64( const char *p )
{
    std::uint64_t value = 0;
    std::memcpy( &value, p, sizeof( value ) );
    return value;
}

inline void checked_mul( std::uint64_t &value, std::uint64_t factor, const char *what )
{
    if ( factor != 0 && value > std::numeric_limits<std::uint64_t>::max() / factor )
        throw std::runtime_error( std::string( "restart_io: size overflow for " ) + what );
    value *= factor;
}

inline void checked_add( std::uint64_t &value, std::uint64_t addend, const char *what )
{
    if ( value > std::numeric_limits<std::uint64_t>::max() - addend )
        throw std::runtime_error( std::string( "restart_io: size overflow for " ) + what );
    value += addend;
}

inline void read_exact( std::ifstream &in, char *dst, std::size_t n, const std::string &path )
{
    in.read( dst, static_cast<std::streamsize>( n ) );
    if ( static_cast<std::size_t>( in.gcount() ) != n )
        throw std::runtime_error( "restart_io: truncated file '" + path + "'" );
}

} // namespace restart_detail

inline restart_header_info parse_restart_header( const char *bytes )
{
    using namespace restart_detail;
    if ( std::memcmp( bytes, magic, sizeof( magic ) ) != 0 )
        throw std::runtime_error( "restart_io: bad magic in restart file" );

    restart_header_info info;
    info.version       = get_u32( bytes + 8 );
    info.scalar_size   = get_u32( bytes + 12 );
    info.tensor_dim    = get_u32( bytes + 16 );
    // bytes 20..23 are reserved
    info.nx            = get_u64( bytes + 24 );
    info.ny            = get_u64( bytes + 32 );
    info.nz            = get_u64( bytes + 40 );
    info.json_size     = get_u64( bytes + 48 );
    info.payload_size  = get_u64( bytes + 56 );
    info.manifest_offset = header_size;
    info.payload_offset  = header_size + info.json_size;
    if ( info.version != 1 )
        throw std::runtime_error( "restart_io: unsupported restart schema version " + std::to_string( info.version ) );
    return info;
}

inline restart_header_info read_restart_header( const std::string &path )
{
    using namespace restart_detail;
    std::ifstream in( path, std::ios::binary );
    if ( !in )
        throw std::runtime_error( "restart_io: cannot open restart file '" + path + "'" );

    char header_bytes[header_size];
    read_exact( in, header_bytes, header_size, path );
    restart_header_info info = parse_restart_header( header_bytes );

    std::error_code ec;
    const std::uint64_t file_size = static_cast<std::uint64_t>( std::filesystem::file_size( path, ec ) );
    if ( !ec )
    {
        std::uint64_t required = info.payload_offset;
        try
        {
            restart_detail::checked_add( required, info.payload_size, "file size" );
        }
        catch ( const std::exception &e )
        {
            throw std::runtime_error( "restart_io: " + std::string( e.what() ) );
        }
        if ( file_size < required )
            throw std::runtime_error( "restart_io: truncated restart file '" + path + "'" );
    }
    return info;
}

inline nlohmann::json read_restart_manifest( const std::string &path, const restart_header_info &info )
{
    std::ifstream in( path, std::ios::binary );
    if ( !in )
        throw std::runtime_error( "restart_io: cannot open restart file '" + path + "'" );
    in.seekg( static_cast<std::streamoff>( info.manifest_offset ), std::ios::beg );
    if ( !in )
        throw std::runtime_error( "restart_io: cannot seek to manifest in '" + path + "'" );
    std::string manifest_bytes( static_cast<std::size_t>( info.json_size ), '\0' );
    restart_detail::read_exact( in, manifest_bytes.data(), manifest_bytes.size(), path );
    try
    {
        return nlohmann::json::parse( manifest_bytes );
    }
    catch ( const std::exception &e )
    {
        throw std::runtime_error( "restart_io: invalid manifest JSON in '" + path + "': " + e.what() );
    }
}

/**
 * Writes a rolling restart file containing global-bbox arrays in [comp][z][y][x]
 * order (x fastest), in scalar_type precision. fill_row(comp, local_j, local_k, dst)
 * must fill local_dims[0] scalar values for the local x-row.
 */
template <class Scalar, class Part, template <class> class BinaryFile, class FillRow>
void write_restart_file(
    const std::string &path, const Part &part, int tensor_dim, const nlohmann::json &manifest, FillRow &&fill_row
)
{
    using namespace restart_detail;

    const auto &comm = part.comm_info;
    const auto  loc_rect = part.get_own_loc_rect();
    const auto  loc_size = loc_rect.calc_size();
    const auto  glob_rect = part.get_own_rect();

    const std::uint64_t nx = static_cast<std::uint64_t>( part.dom_size[0] );
    const std::uint64_t ny = static_cast<std::uint64_t>( part.dom_size[1] );
    const std::uint64_t nz = static_cast<std::uint64_t>( part.dom_size[2] );
    if ( nx < 1 || ny < 1 || nz < 1 || tensor_dim < 1 )
        throw std::runtime_error( "restart_io: invalid global dimensions or tensor_dim" );

    std::uint64_t point_count = 1;
    checked_mul( point_count, nx, "points" );
    checked_mul( point_count, ny, "points" );
    checked_mul( point_count, nz, "points" );
    std::uint64_t component_bytes = point_count;
    checked_mul( component_bytes, static_cast<std::uint64_t>( sizeof( Scalar ) ), "component_bytes" );
    std::uint64_t payload_size = component_bytes;
    checked_mul( payload_size, static_cast<std::uint64_t>( tensor_dim ), "payload_size" );

    const std::string manifest_bytes = manifest.dump( 2 );
    const std::uint64_t json_size    = static_cast<std::uint64_t>( manifest_bytes.size() );
    std::uint64_t       payload_offset = header_size;
    checked_add( payload_offset, json_size, "payload offset" );
    std::uint64_t total_size = payload_offset;
    checked_add( total_size, payload_size, "file size" );

    std::string header_block( static_cast<std::size_t>( header_size ), '\0' );
    std::memcpy( &header_block[0], restart_detail::magic, sizeof( restart_detail::magic ) );
    put_u32( &header_block[8], 1 );
    put_u32( &header_block[12], static_cast<std::uint32_t>( sizeof( Scalar ) ) );
    put_u32( &header_block[16], static_cast<std::uint32_t>( tensor_dim ) );
    put_u32( &header_block[20], 0 );
    put_u64( &header_block[24], nx );
    put_u64( &header_block[32], ny );
    put_u64( &header_block[40], nz );
    put_u64( &header_block[48], json_size );
    put_u64( &header_block[56], payload_size );
    header_block += manifest_bytes;

    const std::string tmp_path = path + ".tmp";
    const std::string parent   = output_io_detail::parent_directory( path );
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
            file.write_at( 0, header_block.data(), static_cast<int>( header_block.size() ) );
        output_io_detail::barrier( comm );

        const int row_bytes = static_cast<int>( loc_size[0] * sizeof( Scalar ) );
        if ( row_bytes > std::numeric_limits<int>::max() )
            throw std::runtime_error( "restart_io: local x-row is too large" );
        std::vector<Scalar> row( static_cast<std::size_t>( loc_size[0] ) );

        for ( int comp = 0; comp < tensor_dim; ++comp )
        {
            const std::uint64_t comp_offset =
                payload_offset + static_cast<std::uint64_t>( comp ) * component_bytes;
            for ( long long k = 0; k < loc_size[2]; ++k )
            {
                const std::uint64_t z = static_cast<std::uint64_t>( glob_rect.i1[2] + k );
                for ( long long j = 0; j < loc_size[1]; ++j )
                {
                    const std::uint64_t y  = static_cast<std::uint64_t>( glob_rect.i1[1] + j );
                    const std::uint64_t x0 = static_cast<std::uint64_t>( glob_rect.i1[0] );
                    fill_row( comp, j, k, row.data() );
                    const std::uint64_t point_index = ( z * ny + y ) * nx + x0;
                    const std::uint64_t offset = comp_offset + point_index * sizeof( Scalar );
                    file.write_at(
                        static_cast<long long>( offset ), reinterpret_cast<const char *>( row.data() ), row_bytes
                    );
                }
            }
        }
        output_io_detail::barrier( comm );
    }

    output_io_detail::barrier( comm );
    if ( comm.myid == 0 )
        output_io_detail::rename_replace( tmp_path, path );
    output_io_detail::barrier( comm );
}

/**
 * Reads local-box rows from the restart payload. Every rank uses its own local box
 * from the current partitioner, so the stored global arrays can be loaded with a
 * different number of MPI ranks. store_row(comp, local_j, local_k, src) receives
 * local_dims[0] scalar values of the local x-row.
 */
template <class Scalar, class Part, class StoreRow>
void read_restart_payload(
    const std::string &path, const restart_header_info &info, const Part &part, StoreRow &&store_row
)
{
    std::ifstream in( path, std::ios::binary );
    if ( !in )
        throw std::runtime_error( "restart_io: cannot open restart file '" + path + "'" );

    const auto loc_size  = part.get_own_loc_rect().calc_size();
    const auto glob_rect = part.get_own_rect();

    std::uint64_t point_count = 1;
    restart_detail::checked_mul( point_count, info.nx, "points" );
    restart_detail::checked_mul( point_count, info.ny, "points" );
    restart_detail::checked_mul( point_count, info.nz, "points" );
    std::uint64_t component_bytes = point_count;
    restart_detail::checked_mul( component_bytes, static_cast<std::uint64_t>( sizeof( Scalar ) ), "component_bytes" );

    const int row_bytes = static_cast<int>( loc_size[0] * sizeof( Scalar ) );
    if ( row_bytes > std::numeric_limits<int>::max() )
        throw std::runtime_error( "restart_io: local x-row is too large" );
    std::vector<Scalar> row( static_cast<std::size_t>( loc_size[0] ) );

    for ( int comp = 0; comp < static_cast<int>( info.tensor_dim ); ++comp )
    {
        const std::uint64_t comp_offset = info.payload_offset + static_cast<std::uint64_t>( comp ) * component_bytes;
        for ( long long k = 0; k < loc_size[2]; ++k )
        {
            const std::uint64_t z = static_cast<std::uint64_t>( glob_rect.i1[2] + k );
            for ( long long j = 0; j < loc_size[1]; ++j )
            {
                const std::uint64_t y  = static_cast<std::uint64_t>( glob_rect.i1[1] + j );
                const std::uint64_t x0 = static_cast<std::uint64_t>( glob_rect.i1[0] );
                const std::uint64_t point_index = ( z * info.ny + y ) * info.nx + x0;
                const std::uint64_t offset = comp_offset + point_index * sizeof( Scalar );
                in.seekg( static_cast<std::streamoff>( offset ), std::ios::beg );
                if ( !in )
                    throw std::runtime_error( "restart_io: cannot seek in '" + path + "'" );
                in.read( reinterpret_cast<char *>( row.data() ), row_bytes );
                if ( in.gcount() != row_bytes )
                    throw std::runtime_error( "restart_io: truncated payload in '" + path + "'" );
                store_row( comp, j, k, row.data() );
            }
        }
    }
}

} // namespace tests

#endif // __TESTS_RESTART_IO_H__
