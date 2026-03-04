cmake_minimum_required(VERSION 3.14)
project(CoolBoxExperiments)

# Disable Fortran compiler search on Windows
if (WIN32)
    set(CMAKE_Fortran_COMPILER "")
    set(ENABLE_FORTRAN OFF)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find Eigen3
find_package(Eigen3 REQUIRED)

include(ExternalProject)


# --- CoolBox ML library (macOS ARM64, v1.0.33) ---
set(COOLBOX_ML_URL https://github.com/MeanderingAI/CoolBox/releases/download/v1.0.33/coolbox-ml-macos-arm64-v1.0.33.tar.gz)
set(COOLBOX_ML_DIR ${CMAKE_BINARY_DIR}/coolbox-ml-src)

ExternalProject_Add(
    coolbox_ml_ext
    URL ${COOLBOX_ML_URL}
    DOWNLOAD_DIR ${CMAKE_BINARY_DIR}
    SOURCE_DIR ${COOLBOX_ML_DIR}
    CONFIGURE_COMMAND ""
    BUILD_COMMAND ""
    INSTALL_COMMAND ""
)

# --- CoolBox Graphics library (macOS ARM64, v1.0.33) ---
set(COOLBOX_GFX_URL https://github.com/MeanderingAI/CoolBox/releases/download/v1.0.33/coolbox-graphics-macos-arm64-v1.0.33.tar.gz)
set(COOLBOX_GFX_DIR ${CMAKE_BINARY_DIR}/coolbox-gfx-src)

ExternalProject_Add(
    coolbox_gfx_ext
    URL ${COOLBOX_GFX_URL}
    DOWNLOAD_DIR ${CMAKE_BINARY_DIR}
    SOURCE_DIR ${COOLBOX_GFX_DIR}
    CONFIGURE_COMMAND ""
    BUILD_COMMAND ""
    INSTALL_COMMAND ""
)


set(COOLBOX_GFX_LIB_DIR ${COOLBOX_GFX_DIR}/build/_libraries/backages/GRAPHICS/charts)

# --- PCA Experiment ---
add_executable(pca_experiment pca_experiment/main.cpp)
add_dependencies(pca_experiment coolbox_ml_ext coolbox_gfx_ext)

target_include_directories(pca_experiment PRIVATE
    ${COOLBOX_ML_DIR}/_libraries/backages/ML/bayesian_network_ai/headers
    ${COOLBOX_ML_DIR}/_libraries/backages/ML/dimensionality_reduction/headers
    ${COOLBOX_GFX_DIR}/include/charts
    $<TARGET_PROPERTY:Eigen3::Eigen,INTERFACE_INCLUDE_DIRECTORIES>
)

target_link_libraries(pca_experiment PRIVATE
    ${COOLBOX_GFX_DIR}/lib/libcharts.dylib
)

set_target_properties(pca_experiment PROPERTIES
    BUILD_RPATH "${COOLBOX_GFX_LIB_DIR}"
    INSTALL_RPATH "${COOLBOX_GFX_LIB_DIR}"
)

# --- VAE Experiment ---
add_executable(vae_experiment vae_experiment/main.cpp)
add_dependencies(vae_experiment coolbox_ml_ext coolbox_gfx_ext)

target_include_directories(vae_experiment PRIVATE
    ${COOLBOX_ML_DIR}/include/bayesian_network_ai
    ${COOLBOX_ML_DIR}/include/vae
    ${COOLBOX_ML_DIR}/include/dimensionality_reduction
    ${COOLBOX_GFX_DIR}/include/charts
    $<TARGET_PROPERTY:Eigen3::Eigen,INTERFACE_INCLUDE_DIRECTORIES>
)

target_link_libraries(vae_experiment PRIVATE
    ${COOLBOX_GFX_DIR}/lib/libcharts.dylib
)

set_target_properties(vae_experiment PROPERTIES
    BUILD_RPATH "${COOLBOX_GFX_LIB_DIR}"
    INSTALL_RPATH "${COOLBOX_GFX_LIB_DIR}"
)

# --- Verification Experiment ---
add_executable(run_verification run_verification/main.cpp)
add_dependencies(run_verification coolbox_ml_ext coolbox_gfx_ext)

target_include_directories(run_verification PRIVATE
    ${COOLBOX_ML_DIR}/include/vae
    ${COOLBOX_ML_DIR}/include/bayesian_network_ai
    ${COOLBOX_ML_DIR}/include/dimensionality_reduction
    ${COOLBOX_GFX_DIR}/include/charts
    $<TARGET_PROPERTY:Eigen3::Eigen,INTERFACE_INCLUDE_DIRECTORIES>
)

target_link_libraries(run_verification PRIVATE
    ${COOLBOX_GFX_DIR}/lib/libcharts.dylib
)

set_target_properties(run_verification PROPERTIES
    BUILD_RPATH "${COOLBOX_GFX_LIB_DIR}"
    INSTALL_RPATH "${COOLBOX_GFX_LIB_DIR}"
)
