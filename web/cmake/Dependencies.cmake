# SOURCE_SUBDIR unused lets the viewer select portable sources directly.
include(FetchContent)

FetchContent_Declare(glm
    URL https://github.com/g-truc/glm/archive/refs/tags/1.0.3.tar.gz
    URL_HASH SHA512=0a490f0c79cd4a8ba54f37358f8917cef961dab9e61417c84ae0959c61bc860e5b83f4fb7f27169fb3d08eef1d84131bddde23d60876922310205c901b1273aa
    TIMEOUT 60
    SOURCE_SUBDIR unused
)

FetchContent_Declare(stb
    URL https://github.com/nothings/stb/archive/f75e8d1cad7d90d72ef7a4661f1b994ef78b4e31.tar.gz
    URL_HASH SHA512=4a733aefb816a366c999663e3d482144616721b26c321ee5dd0dce611a34050b6aef97d46bd2c4f8a9631d83b097491a7ce88607fd9493d880aaa94567a68cce
    TIMEOUT 60
    SOURCE_SUBDIR unused
)

FetchContent_Declare(mikktspace
    URL https://github.com/mmikk/MikkTSpace/archive/3e895b49d05ea07e4c2133156cfa94369e19e409.tar.gz
    URL_HASH SHA512=3ca433bd4efd0e048138f9efc5ba9021e4f3f78a535ea48733088ba5f43e60aad7f840f00e0597a0c053cda4776177bf6deb14cecf4d172b9b68acf00d5a1ca7
    TIMEOUT 60
    SOURCE_SUBDIR unused
)

FetchContent_Declare(imgui
    URL https://github.com/ocornut/imgui/archive/refs/tags/v1.91.9-docking.tar.gz
    URL_HASH SHA512=3a019533e638b2023e0c71d0455561ee9d589ff33b677c8135345e85c28edb7b83580271d49a787e0e838fd6217d1625baad65e6559ae7faec53f3a309917ecd
    TIMEOUT 60
    SOURCE_SUBDIR unused
)

FetchContent_Declare(imguizmo
    URL https://github.com/CedricGuillemet/ImGuizmo/archive/ba662b119d64f9ab700bb2cd7b2781f9044f5565.tar.gz
    URL_HASH SHA512=682d785b582379914d525985de3a0bc04932b4ed715607127b1803ffba4d9b85165255dca1c18d2fd0934bab43de5d6c9c2d9909ac84d0ddaea12dad1871bcf8
    TIMEOUT 60
    SOURCE_SUBDIR unused
)

FetchContent_Declare(tinyobj
    URL https://github.com/syoyo/tinyobjloader/archive/v2.0.0rc13.tar.gz
    URL_HASH SHA512=724f3974e03c0bbb2255da051a42bec26a91e490414c36bd4bd5dd18a511ba821148e996f9fa4eba6c4b3638d331281a248c530389e2a8bf679b7e81bb09a89b
    TIMEOUT 60
    SOURCE_SUBDIR unused
)

FetchContent_Declare(tinyxml
    URL https://github.com/leethomason/tinyxml2/archive/11.0.0.tar.gz
    URL_HASH SHA512=8a6ddd48c96bc4287437d5b5ca62c131c4416c57310b664c9088ca9c1ac9f4d43d16c1bad03f82dc5588d9486752f510d631609a3930f1d4243f12184ad1c5f9
    TIMEOUT 60
    SOURCE_SUBDIR unused
)

FetchContent_Declare(fmt
    URL https://github.com/fmtlib/fmt/archive/12.1.0.tar.gz
    URL_HASH SHA512=f0da82c545b01692e9fd30fdfb613dbb8dd9716983dcd0ff19ac2a8d36f74beb5540ef38072fdecc1e34191b3682a8542ecbf3a61ef287dbba0a2679d4e023f2
    TIMEOUT 60
    SOURCE_SUBDIR unused
)

FetchContent_Declare(eigen
    URL https://gitlab.com/libeigen/eigen/-/archive/5.0.1/eigen-5.0.1.tar.gz
    URL_HASH SHA512=b337d3bc38440db190a8f1fbc4eabc0098e69fcc95bfba195fe039ffb942cae2a7f0153f3094f35fa26325750d1c62e20cccaf916a41f5c7f248ec5e5d30a942
    TIMEOUT 60
    SOURCE_SUBDIR unused
)

FetchContent_Declare(yaml_cpp
    URL https://github.com/jbeder/yaml-cpp/archive/0.8.0.tar.gz
    URL_HASH SHA512=aae9d618f906117d620d63173e95572c738db518f4ff1901a06de2117d8deeb8045f554102ca0ba4735ac0c4d060153a938ef78da3e0da3406d27b8298e5f38e
    TIMEOUT 60
)

set(YAML_CPP_BUILD_TOOLS OFF CACHE BOOL "")
set(YAML_CPP_BUILD_TESTS OFF CACHE BOOL "")
set(YAML_CPP_INSTALL OFF CACHE BOOL "")

# Limit the CMake 4 policy override to yaml-cpp 0.8, which declares 3.4.
function(build_web_yaml_cpp)
    if(NOT DEFINED CMAKE_POLICY_VERSION_MINIMUM OR
       CMAKE_POLICY_VERSION_MINIMUM VERSION_LESS 3.10)
        set(CMAKE_POLICY_VERSION_MINIMUM 3.10)
    endif()
    FetchContent_MakeAvailable(yaml_cpp)
endfunction()

FetchContent_MakeAvailable(
    glm stb mikktspace imgui imguizmo tinyobj tinyxml fmt eigen
)
build_web_yaml_cpp()

# The scene loader reports YAML parse errors to the editor.
target_compile_options(yaml-cpp PRIVATE -fexceptions)
