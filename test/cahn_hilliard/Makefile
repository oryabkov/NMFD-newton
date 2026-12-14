-include ../common.mk

EXTRA_FLAGS = -DSCFD_ARRAYS_ENABLE_INDEX_SHIFT=1

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

all: test_biharmonic test_stationary_cahn_hilliard test_time_cahn_hilliard cahn_hilliard

# ----- Biharmonic -----

test_biharmonic: test_biharmonic.cpp | $(BUILD_DIR)
	$(PLATFORMCXX) $(PLATFORMCXX_FLAGS) $(INCLUDE_CONTRIB) $(PLATFORM_INCLUDE) $(PLATFORM_DEFINE) $(PRECISION_DEFINE) $(PROFILE_DEFINE) $(NLOHMANN_DEFINE) $(NLOHMANN_INCLUDE) $(EXTRA_FLAGS) -c test_biharmonic.cpp -o $(BUILD_DIR)/test_biharmonic_$(PLATFORM_SUFFIX)_$(PRECISION_SUFFIX).o
	$(PLATFORMLINKER) $(BUILD_DIR)/test_biharmonic_$(PLATFORM_SUFFIX)_$(PRECISION_SUFFIX).o $(PLATFORMLINKER_FLAGS) $(NLOHMANN_DEFINE) $(NLOHMANN_INCLUDE) -o $(BUILD_DIR)/test_biharmonic_$(PLATFORM_SUFFIX)_$(PRECISION_SUFFIX).bin

test_biharmonic_mpi:
	$(MAKE) test_biharmonic PLATFORM_MPI=1

# ----- Stationary Cahn-Hilliard -----

test_stationary_cahn_hilliard: test_stationary_cahn_hilliard.cpp | $(BUILD_DIR)
	$(PLATFORMCXX) $(PLATFORMCXX_FLAGS) $(INCLUDE_CONTRIB) $(PLATFORM_INCLUDE) $(PLATFORM_DEFINE) $(PRECISION_DEFINE) $(PROFILE_DEFINE) $(NLOHMANN_DEFINE) $(NLOHMANN_INCLUDE) $(EXTRA_FLAGS) -c test_stationary_cahn_hilliard.cpp -o $(BUILD_DIR)/test_stationary_cahn_hilliard_$(PLATFORM_SUFFIX)_$(PRECISION_SUFFIX).o
	$(PLATFORMLINKER) $(BUILD_DIR)/test_stationary_cahn_hilliard_$(PLATFORM_SUFFIX)_$(PRECISION_SUFFIX).o $(PLATFORMLINKER_FLAGS) $(NLOHMANN_DEFINE) $(NLOHMANN_INCLUDE) -o $(BUILD_DIR)/test_stationary_cahn_hilliard_$(PLATFORM_SUFFIX)_$(PRECISION_SUFFIX).bin

test_stationary_cahn_hilliard_mpi:
	$(MAKE) test_stationary_cahn_hilliard PLATFORM_MPI=1


# ----- Time depentent Cahn-Hilliard -----

test_time_cahn_hilliard: test_time_cahn_hilliard.cpp | $(BUILD_DIR)
	$(PLATFORMCXX) $(PLATFORMCXX_FLAGS) $(INCLUDE_CONTRIB) $(PLATFORM_INCLUDE) $(PLATFORM_DEFINE) $(PRECISION_DEFINE) $(PROFILE_DEFINE) $(NLOHMANN_DEFINE) $(NLOHMANN_INCLUDE) $(EXTRA_FLAGS) -c test_time_cahn_hilliard.cpp -o $(BUILD_DIR)/test_time_cahn_hilliard_$(PLATFORM_SUFFIX)_$(PRECISION_SUFFIX).o
	$(PLATFORMLINKER) $(BUILD_DIR)/test_time_cahn_hilliard_$(PLATFORM_SUFFIX)_$(PRECISION_SUFFIX).o $(PLATFORMLINKER_FLAGS) $(NLOHMANN_DEFINE) $(NLOHMANN_INCLUDE) -o $(BUILD_DIR)/test_time_cahn_hilliard_$(PLATFORM_SUFFIX)_$(PRECISION_SUFFIX).bin

test_time_cahn_hilliard_mpi:
	$(MAKE) test_time_cahn_hilliard PLATFORM_MPI=1


# ----- Universal Cahn-Hilliard driver (JSON-config, in progress) -----

cahn_hilliard: cahn_hilliard.cpp | $(BUILD_DIR)
	$(PLATFORMCXX) $(PLATFORMCXX_FLAGS) $(INCLUDE_CONTRIB) $(PLATFORM_INCLUDE) $(PLATFORM_DEFINE) $(PRECISION_DEFINE) $(PROFILE_DEFINE) $(NLOHMANN_DEFINE) $(NLOHMANN_INCLUDE) $(EXTRA_FLAGS) -c cahn_hilliard.cpp -o $(BUILD_DIR)/cahn_hilliard_$(PLATFORM_SUFFIX)_$(PRECISION_SUFFIX).o
	$(PLATFORMLINKER) $(BUILD_DIR)/cahn_hilliard_$(PLATFORM_SUFFIX)_$(PRECISION_SUFFIX).o $(PLATFORMLINKER_FLAGS) $(NLOHMANN_DEFINE) $(NLOHMANN_INCLUDE) -o $(BUILD_DIR)/cahn_hilliard_$(PLATFORM_SUFFIX)_$(PRECISION_SUFFIX).bin

cahn_hilliard_mpi:
	$(MAKE) cahn_hilliard PLATFORM_MPI=1



