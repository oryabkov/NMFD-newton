#ifndef __TESTS_OUTPUT_IO_COMMON_H__
#define __TESTS_OUTPUT_IO_COMMON_H__

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>

namespace tests
{
namespace output_io_detail
{

template <class Comm>
inline void barrier( const Comm &comm )
{
#ifdef SCFD_BACKEND_ENABLE_MPI
    comm.barrier();
#else
    (void)comm;
#endif
}

inline void create_directories( const std::string &dir )
{
    if ( dir.empty() )
        return;
    std::error_code ec;
    std::filesystem::create_directories( dir, ec );
    if ( ec )
        throw std::runtime_error( "cannot create directory '" + dir + "': " + ec.message() );
}

inline void remove_if_exists( const std::string &path )
{
    std::error_code ec;
    std::filesystem::remove( path, ec );
}

inline void rename_replace( const std::string &from, const std::string &to )
{
    if ( std::rename( from.c_str(), to.c_str() ) != 0 )
        throw std::runtime_error( "cannot rename '" + from + "' to '" + to + "': " + std::strerror( errno ) );
}

inline std::string join_path( const std::string &dir, const std::string &name )
{
    if ( dir.empty() )
        return name;
    return ( std::filesystem::path( dir ) / name ).string();
}

inline std::string resolve_path( const std::string &base_dir, const std::string &path )
{
    std::filesystem::path p( path );
    if ( p.is_absolute() )
        return p.string();
    return ( std::filesystem::path( base_dir ) / p ).string();
}

inline std::string parent_directory( const std::string &path )
{
    return std::filesystem::path( path ).parent_path().string();
}

} // namespace output_io_detail
} // namespace tests

#endif // __TESTS_OUTPUT_IO_COMMON_H__
