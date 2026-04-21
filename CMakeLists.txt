cmake_minimum_required(VERSION 3.16)
project(KokkosMixedPrecisionTutorial)

find_package(Kokkos CONFIG REQUIRED)

if(Kokkos_FOUND)
add_executable(example example.cc)
target_link_libraries(example Kokkos::kokkos)
endif()
