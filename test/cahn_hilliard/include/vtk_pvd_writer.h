#ifndef __TESTS_VTK_PVD_WRITER_H__
#define __TESTS_VTK_PVD_WRITER_H__

#include <algorithm>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "output_io_common.h"

namespace tests
{

/**
 * Minimal ParaView .pvd (VTK XML Collection) writer.
 *
 * Existing entries are loaded on construction (rank 0 only) so a restarted run
 * writing into the same output directory appends to the existing time series.
 * Entries are deduplicated by timestep and rewritten atomically.
 */
class vtk_pvd_writer
{
public:
    vtk_pvd_writer() = default;

    vtk_pvd_writer( const std::string &path, bool load_existing ) : path_( path )
    {
        if ( load_existing )
            load();
    }

    void add( double timestep, const std::string &file )
    {
        entries_.erase(
            std::remove_if(
                entries_.begin(), entries_.end(),
                [&]( const entry &e ) { return e.file == file || e.timestep == timestep; }
            ),
            entries_.end()
        );
        entries_.push_back( { timestep, file } );
    }

    void write() const
    {
        if ( path_.empty() )
            throw std::runtime_error( "vtk_pvd_writer: output path is empty" );

        std::vector<entry> sorted = entries_;
        std::sort(
            sorted.begin(), sorted.end(), []( const entry &a, const entry &b ) {
                if ( a.timestep != b.timestep )
                    return a.timestep < b.timestep;
                return a.file < b.file;
            }
        );

        const std::string parent = output_io_detail::parent_directory( path_ );
        if ( !parent.empty() )
            output_io_detail::create_directories( parent );

        const std::string tmp_path = path_ + ".tmp";
        {
            std::ofstream out( tmp_path, std::ios::binary | std::ios::trunc );
            if ( !out )
                throw std::runtime_error( "cannot write PVD file '" + tmp_path + "'" );
            out << "<?xml version=\"1.0\"?>\n";
            out << "<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\">\n";
            out << "  <Collection>\n";
            out << std::setprecision( 17 );
            for ( const auto &e : sorted )
                out << "    <DataSet timestep=\"" << e.timestep << "\" group=\"\" part=\"0\" file=\"" << e.file
                    << "\"/>\n";
            out << "  </Collection>\n";
            out << "</VTKFile>\n";
            out.close();
            if ( !out )
                throw std::runtime_error( "failed writing PVD file '" + tmp_path + "'" );
        }
        output_io_detail::rename_replace( tmp_path, path_ );
    }

private:
    struct entry
    {
        double      timestep = 0.0;
        std::string file;
    };

    static std::string read_attribute( const std::string &tag, const std::string &name )
    {
        const std::string needle = " " + name + "=\"";
        const std::size_t pos    = tag.find( needle );
        if ( pos == std::string::npos )
            return std::string();
        const std::size_t start = pos + needle.size();
        const std::size_t end   = tag.find( '"', start );
        if ( end == std::string::npos )
            return std::string();
        return tag.substr( start, end - start );
    }

    void load()
    {
        std::ifstream in( path_, std::ios::binary );
        if ( !in )
            return;
        const std::string text( ( std::istreambuf_iterator<char>( in ) ), std::istreambuf_iterator<char>() );
        std::size_t       pos = 0;
        while ( true )
        {
            pos = text.find( "<DataSet", pos );
            if ( pos == std::string::npos )
                break;
            const std::size_t end = text.find( '>', pos );
            if ( end == std::string::npos )
                break;
            const std::string tag = text.substr( pos, end - pos + 1 );
            const std::string ts  = read_attribute( tag, "timestep" );
            const std::string f   = read_attribute( tag, "file" );
            if ( !ts.empty() && !f.empty() )
            {
                try
                {
                    double value = std::stod( ts );
                    entries_.erase(
                        std::remove_if(
                            entries_.begin(), entries_.end(),
                            [&]( const entry &e ) { return e.file == f || e.timestep == value; }
                        ),
                        entries_.end()
                    );
                    entries_.push_back( { value, f } );
                }
                catch ( const std::exception & )
                {
                }
            }
            pos = end + 1;
        }
    }

    std::string        path_;
    std::vector<entry> entries_;
};

} // namespace tests

#endif // __TESTS_VTK_PVD_WRITER_H__
