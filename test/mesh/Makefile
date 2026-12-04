-include ../common.mk

all: test_gmsh_mesh_elem_reference.bin

test:
	./test_gmsh_mesh_elem_reference.bin

test_gmsh_mesh_elem_reference.bin: test_gmsh_mesh_elem_reference.cpp
	$(HOSTCOMPILER) $(HOSTFLAGS) $(INCLUDE_ROOT) $(INCLUDE_LOCAL) $(INCLUDE_CONTRIB) test_gmsh_mesh_elem_reference.cpp -o test_gmsh_mesh_elem_reference.bin
