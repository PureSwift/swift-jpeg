# The JPEG Swift library, shared or static as BUILD_SHARED_LIBS says, installed
# where the Swift resource directory keeps a system's libraries and modules.

option(BUILD_SHARED_LIBS "Build shared libraries" ON)

# Whole-module optimization for release builds, as for the C ABI's modules.
set(SWIFT_JPEG_COMPILATION_MODE $<IF:$<CONFIG:Release>,wholemodule,incremental>)

set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_Swift_MODULE_DIRECTORY ${CMAKE_BINARY_DIR}/swift)

# The Swift resource directory's name for the system: `linux`.
if(NOT SWIFT_SYSTEM_NAME)
    string(TOLOWER "${CMAKE_SYSTEM_NAME}" SWIFT_SYSTEM_NAME)
endif()

# The directory of the resource directory that holds modules for the target's
# architecture. When cross compiling, set this (or CMAKE_SYSTEM_PROCESSOR) to
# the target's.
if(NOT SWIFT_SYSTEM_ARCH)
    set(SWIFT_SYSTEM_ARCH "${CMAKE_SYSTEM_PROCESSOR}")
endif()

set(SWIFT_JPEG_INSTALL_LIBDIR "lib/swift/${SWIFT_SYSTEM_NAME}" CACHE STRING
    "Where libraries install, under the prefix")
set(SWIFT_JPEG_INSTALL_SWIFTMODULEDIR "${SWIFT_JPEG_INSTALL_LIBDIR}/${SWIFT_SYSTEM_ARCH}" CACHE STRING
    "Where Swift modules install, under the prefix")

file(GLOB_RECURSE sources CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/Sources/JPEG/*.swift)
add_library(JPEG ${sources})
set_target_properties(JPEG PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES ${CMAKE_Swift_MODULE_DIRECTORY}
    Swift_COMPILATION_MODE ${SWIFT_JPEG_COMPILATION_MODE})

# The upcoming feature Package.swift turns on for every target.
target_compile_options(JPEG PRIVATE
    "SHELL:-enable-upcoming-feature ExistentialAny")

install(TARGETS JPEG
    ARCHIVE DESTINATION ${SWIFT_JPEG_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${SWIFT_JPEG_INSTALL_LIBDIR}
    RUNTIME DESTINATION bin)
install(FILES
        ${CMAKE_Swift_MODULE_DIRECTORY}/JPEG.swiftmodule
        ${CMAKE_Swift_MODULE_DIRECTORY}/JPEG.swiftdoc
    DESTINATION ${SWIFT_JPEG_INSTALL_SWIFTMODULEDIR}
    OPTIONAL)
