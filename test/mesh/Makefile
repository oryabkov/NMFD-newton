-include ../common.mk

#NOTE target name intentionally has no .bin suffix (while binary itself keeps it):
#the target file never exists, so the rule always rebuilds. For header-only libs
#header dependencies can not be tracked, hence no stale-binary false positives
#and no need for make -B anymore.

all: test_gmsh_mesh_elem_reference

test: all
	./test_gmsh_mesh_elem_reference.bin

test_gmsh_mesh_elem_reference: test_gmsh_mesh_elem_reference.cpp
	$(HOSTCOMPILER) $(HOSTFLAGS) $(INCLUDE_ROOT) $(INCLUDE_LOCAL) $(INCLUDE_CONTRIB) test_gmsh_mesh_elem_reference.cpp -o test_gmsh_mesh_elem_reference.bin
