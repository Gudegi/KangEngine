// Map engine materials and texture bindings to USD Preview Surface networks.
#ifdef KANGENGINE_USE_USD
#include "usd_scene_data.hpp"
#include "usd_reader.hpp"

#include "engine/scene/io/scene_validation.hpp"
#include "engine/scene/render/scene_render_bridge.hpp"
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/shader.h>
#include <stb_image_write.h>
#include <fstream>
#include <iterator>

namespace KE::Scene::USDSceneIO {
using namespace pxr;
namespace fs = std::filesystem;
namespace {

template <class T>
T input(const UsdShadeShader& shader, const char* name, T fallback) {
    const auto port = shader.GetInput(TfToken(name));
    if (!port)
        return fallback;
    if (port.GetAttr().HasAuthoredConnections() ||
        port.GetAttr().GetNumTimeSamples())
        reject(shader.GetPrim(),
               std::string("unsupported connection or time samples on ") +
                   name);
    return value(port.GetAttr(), fallback);
}

UsdShadeShader connectedShader(const UsdShadeInput& port, const char* output) {
    const auto source = USDReader::connectedOutput(port);
    if (!source || source.GetAttr().GetName() != TfToken(output))
        reject(port.GetAttr().GetPrim(),
               "unsupported connection on " + port.GetBaseName().GetString());
    return UsdShadeShader(source.GetPrim());
}

bool readFlip(const UsdShadeShader& texture) {
    const auto st = texture.GetInput(TfToken("st"));
    if (!st)
        return true;
    auto reader = connectedShader(st, "outputs:result");
    bool flip = true;
    if (value(reader.GetIdAttr(), TfToken()) == TfToken("UsdTransform2d")) {
        if (input(reader, "scale", GfVec2f(1)) != GfVec2f(1, -1) ||
            input(reader, "translation", GfVec2f(0)) != GfVec2f(0, 1) ||
            input(reader, "rotation", 0.f) != 0 ||
            !reader.GetInput(TfToken("in")))
            reject(reader.GetPrim(), "unsupported UV transform");
        flip = false;
        reader =
            connectedShader(reader.GetInput(TfToken("in")), "outputs:result");
    }
    if (value(reader.GetIdAttr(), TfToken()) !=
        TfToken("UsdPrimvarReader_float2"))
        reject(reader.GetPrim(), "expected a float2 primvar reader");
    const auto var = reader.GetInput(TfToken("varname"));
    if (!var)
        reject(reader.GetPrim(), "missing UV primvar name");
    const auto sources = var.GetValueProducingAttributes();
    if (sources.size() != 1 || sources.front().GetNumTimeSamples())
        reject(reader.GetPrim(), "expected a static UV primvar name");
    const auto& name = sources.front();
    if (name.GetTypeName() == SdfValueTypeNames->Token
            ? value(name, TfToken()) != TfToken("st")
            : value(name, std::string()) != "st")
        reject(reader.GetPrim(), "expected st texture coordinates");
    return flip;
}

void checkInputs(const UsdShadeShader& shader,
                 std::initializer_list<TfToken> connections) {
    for (const auto& port : shader.GetInputs()) {
        const auto& attr = port.GetAttr();
        if (attr.GetNumTimeSamples() ||
            (attr.HasAuthoredConnections() &&
             std::find(connections.begin(), connections.end(),
                       port.GetBaseName()) == connections.end()))
            reject(shader.GetPrim(),
                   "unsupported input " + port.GetBaseName().GetString());
    }
}

ResourceHandle readTexture(Importer& reader,
                           const USDReader::PreviewTexture& map,
                           bool color = false) {
    const UsdShadeShader tex(map.source.GetPrim());
    checkInputs(tex, {TfToken("st")});
    const auto& space = map.colorSpace;
    if (space != TfToken("auto") && space != TfToken("sRGB") &&
        space != TfToken("raw"))
        reject(tex.GetPrim(), "unsupported color space " + space.GetString());
    for (const auto* axis : {"wrapS", "wrapT"}) {
        const auto wrap = input(tex, axis, TfToken("repeat"));
        if (wrap != TfToken("repeat") && wrap != TfToken("useMetadata"))
            reject(tex.GetPrim(),
                   "unsupported texture wrap " + wrap.GetString());
    }
    const bool srgb =
        space == TfToken("sRGB") || (color && space == TfToken("auto"));
    const bool flip = readFlip(tex);
    auto [it, inserted] =
        reader.textures.try_emplace(std::make_tuple(map.path, srgb, flip));
    if (inserted)
        it->second = reader.doc.resources.registerTextureSource(
            fs::path(map.path).filename().string(), {map.path, srgb, flip, {}});
    return it->second;
}

USDReader::PreviewTexture
inactiveTexture(const UsdShadeMaterial& material, const char* name,
                const USDReader::ReportIssue& report) {
    const auto inactive = material.GetOutput(TfToken(name));
    if (!inactive)
        return {};
    const auto attrs = inactive.GetValueProducingAttributes(true);
    if (attrs.size() != 1 || !attrs.front().GetPrim().IsA<UsdShadeShader>())
        reject(material.GetPrim(), std::string("invalid texture ") + name);
    return USDReader::readTextureOutput(UsdShadeOutput(attrs.front()), {},
                                        report);
}

void readOpacity(Importer& reader, const UsdShadeMaterial& material,
                 const UsdPrim& prim, const USDReader::PreviewSurface& surface,
                 MaterialBinding& binding,
                 const USDReader::ReportIssue& report) {
    if (surface.opacityThreshold > 0) {
        binding.mode = AlphaMode::Mask;
    } else if (surface.opacityMap.source || surface.opacity < 1) {
        binding.mode = AlphaMode::Blend;
    }
    if (prim.HasAttribute(TfToken("KE:alphaMode")))
        binding.mode = SceneValidation::parseAlphaMode(
            value(prim.GetAttribute(TfToken("KE:alphaMode")), std::string()));
    binding.cutoff =
        binding.mode == AlphaMode::Mask
            ? surface.opacityThreshold
            : value(prim.GetAttribute(TfToken("KE:alphaCutoff")), 0.5f);
    SceneValidation::checkAlphaCutoff(binding.cutoff,
                                      prim.GetPath().GetString());

    // An opaque material may keep an opacity map for a later mode change.
    const auto inactive =
        inactiveTexture(material, "KE:inactiveOpacity", report);
    if (inactive.source &&
        (surface.opacityMap.source || binding.mode != AlphaMode::Opaque ||
         inactive.channel != TfToken("r")))
        reject(prim, "invalid inactive opacity map");
    const auto& map = inactive.source ? inactive : surface.opacityMap;
    if (!map.source || map.channel == TfToken("a"))
        return;
    const auto model = binding.material->shadingModel();
    if (model == MaterialShadingModel::Color)
        reject(prim, "separate opacity map on Color material");
    const auto slot =
        model == MaterialShadingModel::Phong ? "alpha_map" : "opacity_texture";
    binding.material->textureResources[slot] = readTexture(reader, map);
}

std::unique_ptr<Material> readSurface(Importer& reader,
                                      const UsdShadeMaterial& material,
                                      MaterialBinding& binding) {
    const auto shader = material.ComputeSurfaceSource();
    if (!shader ||
        value(shader.GetIdAttr(), TfToken()) != TfToken("UsdPreviewSurface"))
        reject(material.GetPrim(), "expected UsdPreviewSurface");
    checkInputs(shader, {TfToken("diffuseColor"), TfToken("normal"),
                         TfToken("metallic"), TfToken("roughness"),
                         TfToken("emissiveColor"), TfToken("opacity"),
                         TfToken("occlusion"), TfToken("specularColor")});
    const auto report = [&](const std::string& message) {
        reject(shader.GetPrim(), message);
    };
    const auto surface = USDReader::readPreviewSurface(shader, {}, report);
    if (input(shader, "clearcoat", 0.f) != 0)
        reject(shader.GetPrim(), "unsupported clearcoat");
    if (input(shader, "displacement", 0.f) != 0)
        reject(shader.GetPrim(), "unsupported displacement");
    if (!surface.normalMap.source &&
        input(shader, "normal", GfVec3f(0, 0, 1)) != GfVec3f(0, 0, 1))
        reject(shader.GetPrim(), "unsupported normal");

    const auto prim = shader.GetPrim();
    const auto style = prim.GetAttribute(TfToken("KE:colorStyle"));
    const auto shininess = prim.GetAttribute(TfToken("KE:shininess"));
    const bool unlit = value(prim.GetAttribute(TfToken("KE:unlit")), false);
    if (style && shininess)
        reject(prim, "conflicting Color and Phong attributes");
    const bool specular = shininess || (style && unlit);
    if (surface.useSpecularWorkflow != (specular ? 1 : 0))
        reject(prim, "unsupported specular workflow");

    std::unique_ptr<Material> result;
    if (style)
        result = std::make_unique<ColorMaterial>(
            SceneValidation::parseColorStyle(value(style, std::string())));
    else if (shininess)
        result = std::make_unique<PhongMaterial>();
    else
        result = std::make_unique<PBRMaterial>();
    result->setUnlit(unlit);
    binding.material = result.get();
    readOpacity(reader, material, prim, surface, binding, report);

    auto& maps = result->textureResources;
    const auto bind = [&](const char* slot,
                          const USDReader::PreviewTexture& map,
                          bool color = false) {
        if (map.source)
            maps[slot] = readTexture(reader, map, color);
    };
    if (style) {
        const auto inactive =
            inactiveTexture(material, "KE:inactiveBaseColor", report);
        const auto& base = unlit ? surface.emissiveMap : surface.diffuseMap;
        if (inactive.source && base.source)
            reject(prim, "conflicting base color textures");
        bind("base_color_texture", inactive.source ? inactive : base, true);
        bind("normal_texture", surface.normalMap);
        return result;
    }
    if (shininess) {
        auto& phong = static_cast<PhongMaterial&>(*result);
        phong.ambient = vector(
            value(prim.GetAttribute(TfToken("KE:ambient")), GfVec3f(0.1f)));
        phong.diffuse = vector(unlit ? surface.emissive : surface.diffuse);
        phong.specular =
            vector(value(prim.GetAttribute(TfToken("KE:inactiveSpecular")),
                         surface.specular));
        phong.shininess = value(shininess, 32.f);
        bind("diffuse_map", unlit ? surface.emissiveMap : surface.diffuseMap,
             true);
        if (unlit)
            bind("specular_map",
                 inactiveTexture(material, "KE:inactiveSpecular", report),
                 true);
        else
            bind("specular_map", surface.specularMap, true);
        bind("normal_map", surface.normalMap);
        return result;
    }

    auto& pbr = static_cast<PBRMaterial&>(*result);
    bind("base_color_texture", surface.diffuseMap, true);
    bind("emissive_texture", surface.emissiveMap, true);
    bind("normal_texture", surface.normalMap);

    const auto ao = USDReader::readPreviewTexture(
        shader.GetInput(TfToken("occlusion")), {}, report);
    if (ao.source) {
        if (ao.channel != TfToken("r") || ao.scale[0] != 1 || ao.bias[0] != 0)
            reject(shader.GetPrim(), "expected unscaled red occlusion");
    } else if (input(shader, "occlusion", 1.f) != 1) {
        reject(shader.GetPrim(), "unsupported occlusion");
    }
    const bool orm =
        ao.source && surface.packedMetallicRoughness &&
        ao.source.GetPrim() == surface.roughnessMap.source.GetPrim();
    if (!orm)
        bind("ao_texture", ao);
    if (surface.packedMetallicRoughness) {
        const auto& roughness = surface.roughnessMap;
        const auto& metallic = surface.metallicMap;
        const auto handle = readTexture(reader, roughness);
        if (metallic.source &&
            metallic.source.GetPrim() != roughness.source.GetPrim() &&
            readTexture(reader, metallic) != handle)
            reject(shader.GetPrim(), "packed texture sampling differs");
        maps[orm ? "orm_texture" : "metallic_roughness_texture"] = handle;
    } else {
        bind("metallic_texture", surface.metallicMap);
        bind("roughness_texture", surface.roughnessMap);
    }

    pbr.baseColor = glm::vec4(
        vector(surface.diffuse),
        value(prim.GetAttribute(TfToken("KE:baseAlpha")), surface.opacity));
    pbr.metallic = surface.metallic;
    pbr.roughness = surface.roughness;
    const auto emission = vector(surface.emissive);
    pbr.emissiveStrength =
        value(prim.GetAttribute(TfToken("KE:emissiveStrength")), 1.f);
    if (pbr.emissiveStrength == 0 && emission == glm::vec3(0))
        pbr.emissiveColor = vector(value(
            prim.GetAttribute(TfToken("KE:inactiveEmission")), GfVec3f(0)));
    else {
        if (pbr.emissiveStrength == 0)
            pbr.emissiveStrength = 1;
        pbr.emissiveColor = emission / pbr.emissiveStrength;
    }
    return result;
}

} // namespace

// Stage portable image files once per source. The root layer is published last.
std::string Exporter::stageTexture(const TextureSourceResource& source) {
    SceneValidation::checkSampler(source);
    std::string bytes;
    std::string extension = ".png";
    if (source.path.empty()) {
        auto append = [](void* dest, void* data, int size) {
            static_cast<std::string*>(dest)->append(
                static_cast<const char*>(data), size);
        };
        if (!stbi_write_png_to_func(append, &bytes, source.width, source.height,
                                    source.channels, source.pixels.data(), 0))
            throw std::runtime_error("Cannot encode USD texture");
    } else {
        std::ifstream input(source.path, std::ios::binary | std::ios::ate);
        if (!input || input.tellg() <= 0)
            throw std::runtime_error("Cannot read texture " + source.path);
        bytes.resize(input.tellg());
        if (!input.seekg(0).read(bytes.data(), bytes.size()))
            throw std::runtime_error("Incomplete texture " + source.path);
        extension = fs::path(source.path).extension().string();
    }
    const auto path =
        fs::path("textures") /
        (std::to_string(std::hash<std::string>{}(bytes)) + extension);
    fs::create_directory(directory / "textures");
    if (fs::exists(directory / path)) {
        std::ifstream file(directory / path, std::ios::binary);
        using Bytes = std::istreambuf_iterator<char>;
        if (!file ||
            !std::equal(Bytes(file), Bytes{}, bytes.begin(), bytes.end()))
            throw std::runtime_error("Texture name conflict: " + path.string());
        return path.generic_string();
    }
    std::ofstream output(directory / path, std::ios::binary);
    output.write(bytes.data(), bytes.size());
    output.close();
    if (!output)
        throw std::runtime_error("Cannot write " + path.string());
    return path.generic_string();
}

namespace {

UsdShadeShader node(const UsdShadeMaterial& material, const char* name,
                    const char* id) {
    auto shader =
        UsdShadeShader::Define(material.GetPrim().GetStage(),
                               material.GetPath().AppendChild(TfToken(name)));
    shader.CreateIdAttr().Set(TfToken(id));
    return shader;
}

UsdShadeShader
writeTexture(Exporter& writer, const UsdShadeMaterial& material,
             const RenderTextureSources::mapped_type& imageSource,
             const char* name, const GfVec4f& scale, const UsdShadeOutput& st,
             UsdShadeOutput& flipped) {
    const auto& [handle, image] = imageSource;
    auto [it, inserted] = writer.textures.try_emplace(handle);
    if (inserted)
        it->second = writer.stageTexture(*image);
    if (!image->flip && !flipped) {
        auto flip = node(material, "FlipV", "UsdTransform2d");
        flip.CreateInput(TfToken("in"), SdfValueTypeNames->Float2)
            .ConnectToSource(st);
        flip.CreateInput(TfToken("scale"), SdfValueTypeNames->Float2)
            .Set(GfVec2f(1, -1));
        flip.CreateInput(TfToken("translation"), SdfValueTypeNames->Float2)
            .Set(GfVec2f(0, 1));
        flipped =
            flip.CreateOutput(TfToken("result"), SdfValueTypeNames->Float2);
    }
    auto tex = node(material, name, "UsdUVTexture");
    tex.CreateInput(TfToken("file"), SdfValueTypeNames->Asset)
        .Set(SdfAssetPath(it->second));
    tex.CreateInput(TfToken("st"), SdfValueTypeNames->Float2)
        .ConnectToSource(image->flip ? st : flipped);
    tex.CreateInput(TfToken("sourceColorSpace"), SdfValueTypeNames->Token)
        .Set(TfToken(image->srgb ? "sRGB" : "raw"));
    for (const auto* axis : {"wrapS", "wrapT"})
        tex.CreateInput(TfToken(axis), SdfValueTypeNames->Token)
            .Set(TfToken("repeat"));
    tex.CreateInput(TfToken("scale"), SdfValueTypeNames->Float4).Set(scale);
    return tex;
}

void writeSurface(Exporter& writer, const UsdShadeMaterial& material,
                  UsdShadeShader& shader, const Material& inputMaterial,
                  AlphaMode mode, float cutoff) {
    const auto source =
        SceneRenderBridge::materialSource(inputMaterial, &writer.resources);
    const auto& values = source.values;
    if (values.hasNativeTextures)
        reject(material.GetPrim(), "unresolved GPU texture");
    if (values.shadingModel == MaterialShadingModel::Custom)
        reject(material.GetPrim(), "unsupported material");
    const auto& maps = source.textures;
    const bool phong = values.shadingModel == MaterialShadingModel::Phong;
    const bool styled = values.shadingModel == MaterialShadingModel::Color;
    // Phong and Color have no emission channel of their own.
    const bool unlitColor = (styled || phong) && values.unlit;
    const auto baseSlot = phong ? "diffuse_map" : "base_color_texture";
    const auto normalSlot = phong ? "normal_map" : "normal_texture";
    const auto alphaSlot = phong ? "alpha_map" : "opacity_texture";
    const bool useBaseMap =
        !styled || unlitColor || values.colorStyle == ColorStyle::Textured;
    const bool orm = maps.count("orm_texture");
    const bool packed = orm || maps.count("metallic_roughness_texture");
    if ((orm && (maps.count("ao_texture") ||
                 maps.count("metallic_roughness_texture"))) ||
        (packed &&
         (maps.count("roughness_texture") || maps.count("metallic_texture"))))
        reject(material.GetPrim(), "overlapping packed and separate PBR maps");

    const auto color = values.baseColor;
    const auto emission = values.emissiveColor * values.emissiveStrength;
    const bool active = mode != AlphaMode::Opaque;
    auto diffuse =
        shader.CreateInput(TfToken("diffuseColor"), SdfValueTypeNames->Color3f);
    auto metallic =
        shader.CreateInput(TfToken("metallic"), SdfValueTypeNames->Float);
    auto roughness =
        shader.CreateInput(TfToken("roughness"), SdfValueTypeNames->Float);
    auto emissive = shader.CreateInput(TfToken("emissiveColor"),
                                       SdfValueTypeNames->Color3f);
    auto opacity =
        shader.CreateInput(TfToken("opacity"), SdfValueTypeNames->Float);
    diffuse.Set(unlitColor ? GfVec3f(0) : vector(glm::vec3(color)));
    metallic.Set(values.metallic);
    roughness.Set(phong
                      ? std::sqrt(2.f / (std::max(0.f, values.shininess) + 2.f))
                      : values.roughness);
    emissive.Set(vector(unlitColor ? glm::vec3(color) : emission));
    const auto prim = shader.GetPrim();
    if (values.unlit)
        custom(prim, "KE:unlit", SdfValueTypeNames->Bool, true);
    UsdShadeInput specular;
    if (phong || unlitColor) {
        shader
            .CreateInput(TfToken("useSpecularWorkflow"), SdfValueTypeNames->Int)
            .Set(1);
        specular = shader.CreateInput(TfToken("specularColor"),
                                      SdfValueTypeNames->Color3f);
        specular.Set(unlitColor ? GfVec3f(0) : vector(values.specular));
    }
    if (phong) {
        // Keep the original exponent alongside the preview's roughness
        // estimate.
        custom(prim, "KE:shininess", SdfValueTypeNames->Float,
               values.shininess);
        custom(prim, "KE:ambient", SdfValueTypeNames->Float3,
               vector(values.ambient));
        if (unlitColor)
            custom(prim, "KE:inactiveSpecular", SdfValueTypeNames->Color3f,
                   vector(values.specular));
    } else if (styled) {
        custom(prim, "KE:colorStyle", SdfValueTypeNames->String,
               std::string(SceneValidation::colorStyleName(values.colorStyle)));
        if (!useBaseMap || !maps.count(baseSlot)) {
            auto reader = node(material, "Color", "UsdPrimvarReader_float3");
            reader.CreateInput(TfToken("varname"), SdfValueTypeNames->String)
                .Set(std::string("displayColor"));
            reader.CreateInput(TfToken("fallback"), SdfValueTypeNames->Float3)
                .Set(GfVec3f(1));
            (unlitColor ? emissive : diffuse)
                .ConnectToSource(reader.CreateOutput(
                    TfToken("result"), SdfValueTypeNames->Float3));
        }
    } else {
        custom(prim, "KE:emissiveStrength", SdfValueTypeNames->Float,
               values.emissiveStrength);
        if (values.emissiveStrength == 0 &&
            values.emissiveColor != glm::vec3(0))
            custom(prim, "KE:inactiveEmission", SdfValueTypeNames->Float3,
                   vector(values.emissiveColor));
    }
    opacity.Set(active ? color.a : 1.f);
    if (!active && color.a != 1)
        custom(shader.GetPrim(), "KE:baseAlpha", SdfValueTypeNames->Float,
               color.a);
    if (mode == AlphaMode::Mask)
        shader
            .CreateInput(TfToken("opacityThreshold"), SdfValueTypeNames->Float)
            .Set(cutoff);
    else if (cutoff != 0.5f)
        custom(shader.GetPrim(), "KE:alphaCutoff", SdfValueTypeNames->Float,
               cutoff);
    if ((mode == AlphaMode::Mask && cutoff == 0) ||
        (mode == AlphaMode::Blend && color.a == 1 &&
         (!useBaseMap || !maps.count(baseSlot)) && !maps.count(alphaSlot)))
        custom(shader.GetPrim(), "KE:alphaMode", SdfValueTypeNames->String,
               std::string(SceneValidation::alphaModeName(mode)));
    if (maps.empty())
        return;

    // Share the UV reader and create at most one flipped coordinate stream.
    auto reader = node(material, "ST", "UsdPrimvarReader_float2");
    reader.CreateInput(TfToken("varname"), SdfValueTypeNames->String)
        .Set(std::string("st"));
    const auto st =
        reader.CreateOutput(TfToken("result"), SdfValueTypeNames->Float2);
    UsdShadeOutput flipped;
    const auto texture = [&](const char* slot, const char* name,
                             const GfVec4f& scale) {
        return writeTexture(writer, material, maps.at(slot), name, scale, st,
                            flipped);
    };
    const auto output = [](UsdShadeShader tex, const char* channel) {
        const TfToken token(channel);
        return tex.CreateOutput(token, token == TfToken("rgb")
                                           ? SdfValueTypeNames->Float3
                                           : SdfValueTypeNames->Float);
    };

    if (maps.count(baseSlot)) {
        const auto tex = texture(baseSlot, "BaseColor",
                                 GfVec4f(color.r, color.g, color.b, color.a));
        if (useBaseMap) {
            (unlitColor ? emissive : diffuse)
                .ConnectToSource(output(tex, "rgb"));
            if (active && !maps.count(alphaSlot))
                opacity.ConnectToSource(output(tex, "a"));
        } else {
            material
                .CreateOutput(TfToken("KE:inactiveBaseColor"),
                              SdfValueTypeNames->Color3f)
                .ConnectToSource(output(tex, "rgb"));
        }
    }
    if (phong && maps.count("specular_map")) {
        const auto s = values.specular;
        const auto rgb = output(
            texture("specular_map", "Specular", GfVec4f(s.r, s.g, s.b, 1)),
            "rgb");
        if (unlitColor)
            material
                .CreateOutput(TfToken("KE:inactiveSpecular"),
                              SdfValueTypeNames->Color3f)
                .ConnectToSource(rgb);
        else
            specular.ConnectToSource(rgb);
    }
    if (maps.count(normalSlot)) {
        auto tex = texture(normalSlot, "Normal", GfVec4f(2, 2, 2, 1));
        tex.CreateInput(TfToken("bias"), SdfValueTypeNames->Float4)
            .Set(GfVec4f(-1, -1, -1, 0));
        shader.CreateInput(TfToken("normal"), SdfValueTypeNames->Normal3f)
            .ConnectToSource(output(tex, "rgb"));
    }
    if (maps.count("emissive_texture")) {
        const auto tex =
            texture("emissive_texture", "Emissive",
                    GfVec4f(emission.r, emission.g, emission.b, 1));
        emissive.ConnectToSource(output(tex, "rgb"));
    }
    if (packed) {
        const auto tex =
            texture(orm ? "orm_texture" : "metallic_roughness_texture",
                    orm ? "ORM" : "MetallicRoughness",
                    GfVec4f(1, values.roughness, values.metallic, 1));
        metallic.ConnectToSource(output(tex, "b"));
        roughness.ConnectToSource(output(tex, "g"));
        if (orm)
            shader.CreateInput(TfToken("occlusion"), SdfValueTypeNames->Float)
                .ConnectToSource(output(tex, "r"));
    }
    if (maps.count("metallic_texture"))
        metallic.ConnectToSource(output(
            texture("metallic_texture", "Metallic", GfVec4f(values.metallic)),
            "r"));
    if (maps.count("roughness_texture"))
        roughness.ConnectToSource(
            output(texture("roughness_texture", "Roughness",
                           GfVec4f(values.roughness)),
                   "r"));
    if (maps.count("ao_texture"))
        shader.CreateInput(TfToken("occlusion"), SdfValueTypeNames->Float)
            .ConnectToSource(
                output(texture("ao_texture", "Occlusion", GfVec4f(1)), "r"));
    if (maps.count(alphaSlot)) {
        const auto red =
            output(texture(alphaSlot, "Opacity", GfVec4f(color.a)), "r");
        if (active)
            opacity.ConnectToSource(red);
        else
            material
                .CreateOutput(TfToken("KE:inactiveOpacity"),
                              SdfValueTypeNames->Float)
                .ConnectToSource(red);
    }
}

} // namespace

MaterialBinding Importer::readMaterial(const UsdPrim& source) {
    UsdRelationship relationship;
    const auto material =
        UsdShadeMaterialBindingAPI(source).ComputeBoundMaterial(
            UsdShadeTokens->allPurpose, &relationship);
    if (!material &&
        (relationship || source.HasRelationship(TfToken("material:binding"))))
        reject(source, "unresolved material binding");
    const auto key = material ? material.GetPath() : SdfPath();
    auto [it, inserted] = materials.try_emplace(key);
    if (!inserted)
        return it->second;

    auto owner = material ? readSurface(*this, material, it->second)
                          : std::make_unique<PBRMaterial>();
    it->second.material = owner.get();
    doc.resources.registerMaterial(
        material ? material.GetPrim().GetName().GetString() : "Default",
        owner.get());
    doc.materials.push_back(std::move(owner));
    return it->second;
}

void Exporter::bindMaterial(const SceneResourceManager::Entry& entry,
                            const UsdPrim& target, AlphaMode mode,
                            float cutoff) {
    auto [it, inserted] =
        materials.try_emplace(std::make_tuple(entry.handle, mode, cutoff));
    if (inserted) {
        it->second = SdfPath("/KangMaterials/Material_" +
                             std::to_string(materials.size()));
        const auto material = UsdShadeMaterial::Define(stage, it->second);
        auto shader = node(material, "Surface", "UsdPreviewSurface");
        material.CreateSurfaceOutput().ConnectToSource(
            shader.CreateOutput(TfToken("surface"), SdfValueTypeNames->Token));
        writeSurface(*this, material, shader, *entry.material, mode, cutoff);
    }
    if (!UsdShadeMaterialBindingAPI::Apply(target).Bind(
            UsdShadeMaterial::Get(stage, it->second)))
        reject(target, "cannot bind material");
}

} // namespace KE::Scene::USDSceneIO
#endif
