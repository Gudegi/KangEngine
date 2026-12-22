# Keep the imported target local to this directory. Some OpenUSD packages
# create their own TBB::tbb for the classic runtime in the parent directory.
find_package(TBB 2021 CONFIG REQUIRED COMPONENTS tbb)
add_library(ke_onetbb INTERFACE)
target_link_libraries(ke_onetbb INTERFACE TBB::tbb)
