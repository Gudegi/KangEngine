#pragma once

// Match scene resource names and file keys to the live material bindings.
#include "engine/graphics/material/material.hpp"
#include <type_traits>

namespace KE::Scene {

template <class T, class M>
using MaterialView = std::conditional_t<std::is_const_v<M>, const T, T>;

template <class M, class Visitor>
void visitMaterialTextures(M& material, Visitor visit) {
    if (auto* color =
            dynamic_cast<MaterialView<ColorMaterial, M>*>(&material)) {
        visit("base_color_texture", "baseColorTexture",
              color->baseColorTexture);
        visit("normal_texture", "normalTexture", color->normalTexture);
    } else if (auto* phong =
                   dynamic_cast<MaterialView<PhongMaterial, M>*>(&material)) {
        visit("diffuse_map", "diffuseMap", phong->diffuseMap);
        visit("specular_map", "specularMap", phong->specularMap);
        visit("alpha_map", "alphaMap", phong->alphaMap);
        visit("normal_map", "normalMap", phong->normalMap);
    } else if (auto* pbr =
                   dynamic_cast<MaterialView<PBRMaterial, M>*>(&material)) {
        visit("base_color_texture", "baseColorTexture", pbr->baseColorTexture);
        visit("normal_texture", "normalTexture", pbr->normalTexture);
        visit("metallic_roughness_texture", "metallicRoughnessTexture",
              pbr->metallicRoughnessTexture);
        visit("metallic_texture", "metallicTexture", pbr->metallicTexture);
        visit("roughness_texture", "roughnessTexture", pbr->roughnessTexture);
        visit("ao_texture", "aoTexture", pbr->aoTexture);
        visit("orm_texture", "ormTexture", pbr->ormTexture);
        visit("emissive_texture", "emissiveTexture", pbr->emissiveTexture);
        visit("opacity_texture", "opacityTexture", pbr->opacityTexture);
    }
}

} // namespace KE::Scene
