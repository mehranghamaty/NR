# Distributed under the OSI-approved BSD 3-Clause License.  See accompanying
# file LICENSE.rst or https://cmake.org/licensing for details.

cmake_minimum_required(VERSION ${CMAKE_VERSION}) # this file comes with cmake

# If CMAKE_DISABLE_SOURCE_CHANGES is set to true and the source directory is an
# existing directory in our source tree, calling file(MAKE_DIRECTORY) on it
# would cause a fatal error, even though it would be a no-op.
if(NOT EXISTS "/Users/mehranghamaty/Documents/GitHub/PCA_VAE/build/coolbox-ml-src")
  file(MAKE_DIRECTORY "/Users/mehranghamaty/Documents/GitHub/PCA_VAE/build/coolbox-ml-src")
endif()
file(MAKE_DIRECTORY
  "/Users/mehranghamaty/Documents/GitHub/PCA_VAE/build/coolbox_ml_ext-prefix/src/coolbox_ml_ext-build"
  "/Users/mehranghamaty/Documents/GitHub/PCA_VAE/build/coolbox_ml_ext-prefix"
  "/Users/mehranghamaty/Documents/GitHub/PCA_VAE/build/coolbox_ml_ext-prefix/tmp"
  "/Users/mehranghamaty/Documents/GitHub/PCA_VAE/build/coolbox_ml_ext-prefix/src/coolbox_ml_ext-stamp"
  "/Users/mehranghamaty/Documents/GitHub/PCA_VAE/build"
  "/Users/mehranghamaty/Documents/GitHub/PCA_VAE/build/coolbox_ml_ext-prefix/src/coolbox_ml_ext-stamp"
)

set(configSubDirs )
foreach(subDir IN LISTS configSubDirs)
    file(MAKE_DIRECTORY "/Users/mehranghamaty/Documents/GitHub/PCA_VAE/build/coolbox_ml_ext-prefix/src/coolbox_ml_ext-stamp/${subDir}")
endforeach()
if(cfgdir)
  file(MAKE_DIRECTORY "/Users/mehranghamaty/Documents/GitHub/PCA_VAE/build/coolbox_ml_ext-prefix/src/coolbox_ml_ext-stamp${cfgdir}") # cfgdir has leading slash
endif()
