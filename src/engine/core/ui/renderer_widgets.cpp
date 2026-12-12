#include "renderer_widgets.hpp"
#include "imgui_rhi_renderer.hpp"
#include "engine/core/app/interaction_controller.hpp"
#include <IconsFontAwesome7.h>
#include "engine/graphics/renderer/renderer.hpp"
#include "engine/graphics/renderer/rasterizer.hpp"
#include "engine/graphics/renderer/selection_outline_processor.hpp"
#include <algorithm>
#include <map>

namespace KE::RendererWidgets {

void performance(Renderer& renderer, int& statistic, int& window,
                 const std::function<void()>& timingPlot,
                 const std::function<void()>& resourceUsage) {
    bool enabled = renderer.profilerEnabled();
    if (ImGui::Checkbox("Renderer Profiler", &enabled))
        renderer.setProfilerEnabled(enabled);
    const auto frame = renderer.latestFrameProfile();
    if (frame)
        timingPlot();
    else
        ImGui::TextDisabled(
            "Enable Renderer Profiler to collect frame timings.");
    if (resourceUsage)
        resourceUsage();
    if (frame && ImGui::CollapsingHeader("Profiler details")) {
        ImGui::Text("Capture %llu / frame %llu",
                    (unsigned long long)frame->captureId,
                    (unsigned long long)frame->frameIndex);
        ImGui::TextDisabled("RHI counters exclude ImGui");
        const auto& c = frame->counters;
        ImGui::Text("Draws: %llu  Instances: %llu  Triangles: %llu",
                    (unsigned long long)c.drawCalls,
                    (unsigned long long)c.instances,
                    (unsigned long long)c.triangles);
        ImGui::Text(
            "Upload: %llu bytes  Allocations: %llu",
            (unsigned long long)(c.bufferUploadBytes + c.textureUploadBytes),
            (unsigned long long)c.bufferAllocations);
        if (ImGui::TreeNode("Scope statistics")) {
            ImGui::Combo("Statistic", &statistic, "Mean\0Median\0p95\0Max\0");
            ImGui::SliderInt("Recent frames", &window, 1, 240);
            const auto summary = renderer.profileSummary(window);
            ImGui::Text("Capture %llu: %llu frames",
                        (unsigned long long)summary.captureId,
                        (unsigned long long)summary.frameCount);
            ImGui::TextDisabled("Per-frame inclusive sums; "
                                "absent/incomplete scopes excluded");
            if (ImGui::BeginTable("Scope summary", 5,
                                  ImGuiTableFlags_Borders |
                                      ImGuiTableFlags_RowBg)) {
                ImGui::TableSetupColumn("Scope");
                ImGui::TableSetupColumn("ms");
                ImGui::TableSetupColumn("Ready");
                ImGui::TableSetupColumn("Pending");
                ImGui::TableSetupColumn("Unavailable");
                ImGui::TableHeadersRow();
                for (const auto& scope : summary.scopes) {
                    const auto value = statistic == 1   ? scope.medianMs
                                       : statistic == 2 ? scope.p95Ms
                                       : statistic == 3 ? scope.maxMs
                                                        : scope.meanMs;
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn();
                    ImGui::Text("%s %s",
                                scope.domain ==
                                        Backend::ProfileTimingDomain::Cpu
                                    ? "CPU"
                                    : "GPU",
                                scope.path.c_str());
                    ImGui::TableNextColumn();
                    if (value)
                        ImGui::Text("%.3f", *value);
                    else
                        ImGui::TextUnformatted("--");
                    ImGui::TableNextColumn();
                    ImGui::Text("%llu", (unsigned long long)scope.readyFrames);
                    ImGui::TableNextColumn();
                    ImGui::Text("%llu",
                                (unsigned long long)scope.pendingFrames);
                    ImGui::TableNextColumn();
                    ImGui::Text("%llu",
                                (unsigned long long)scope.unavailableFrames);
                }
                ImGui::EndTable();
            }
            ImGui::TreePop();
        }
        if (ImGui::TreeNode("CPU scopes (inclusive)")) {
            ImGui::TextDisabled("Latest frame: total per name / calls; "
                                "expand for individual calls");
            ImGui::TextDisabled(
                "Inclusive times overlap; do not sum different scopes");
            std::map<std::string, std::vector<const Backend::ProfileSample*>>
                groups;
            for (const auto& sample : frame->samples)
                if (sample.domain == Backend::ProfileTimingDomain::Cpu)
                    groups[sample.path].push_back(&sample);
            for (const auto& [path, samples] : groups) {
                double totalMs = 0;
                bool complete = frame->droppedSamples == 0;
                for (const auto* sample : samples) {
                    if (sample->available() && sample->durationMs)
                        totalMs += *sample->durationMs;
                    else
                        complete = false;
                }
                // The path, rather than changing timings/counts, owns the
                // ImGui ID so expansion survives subsequent frames.
                const bool expanded =
                    complete
                        ? ImGui::TreeNodeEx(
                              path.c_str(), ImGuiTreeNodeFlags_None,
                              "%s: %.3f ms (%zu calls)", path.c_str(), totalMs,
                              samples.size())
                        : ImGui::TreeNodeEx(path.c_str(),
                                            ImGuiTreeNodeFlags_None,
                                            "%s: total unavailable (%zu calls)",
                                            path.c_str(), samples.size());
                if (!expanded)
                    continue;
                if (frame->droppedSamples)
                    ImGui::TextDisabled(
                        "Capture overflow: some calls may be missing");
                for (const auto* sample : samples) {
                    const char* parent = "root";
                    if (sample->parentSampleId &&
                        *sample->parentSampleId < frame->samples.size())
                        parent = frame->samples[*sample->parentSampleId]
                                     .path.c_str();
                    if (sample->available() && sample->durationMs)
                        ImGui::Text("#%llu: %.3f ms (in %s)",
                                    (unsigned long long)sample->sampleId,
                                    *sample->durationMs, parent);
                    else
                        ImGui::TextDisabled(
                            "#%llu: %s (in %s)",
                            (unsigned long long)sample->sampleId,
                            sample->status ==
                                    Backend::ProfileSampleStatus::Pending
                                ? "pending"
                                : "unavailable",
                            parent);
                }
                ImGui::TreePop();
            }
            ImGui::TreePop();
        }
        const auto capabilities = renderer.profilerCapabilities();
        if (!capabilities.passTimestamps) {
            ImGui::TextDisabled("GPU pass timing unavailable");
        } else if (ImGui::TreeNode("GPU timings (inclusive)")) {
            const auto history = renderer.frameProfileHistory();
            auto found = std::find_if(
                history.rbegin(), history.rend(), [&](const auto& f) {
                    return f->captureId == frame->captureId && f->finalized &&
                           std::any_of(
                               f->samples.begin(), f->samples.end(),
                               [](const auto& sample) {
                                   return sample.domain ==
                                              Backend::ProfileTimingDomain::
                                                  Gpu &&
                                          sample.available();
                               });
                });
            if (found == history.rend())
                ImGui::TextUnformatted("Waiting for GPU results");
            else {
                ImGui::Text("Measured frame %llu",
                            (unsigned long long)(*found)->frameIndex);
                if ((*found)->gpuLatencyFrames)
                    ImGui::Text("Result delay: %u frames",
                                *(*found)->gpuLatencyFrames);
                else
                    ImGui::TextDisabled("Some GPU scopes unavailable");
                for (const auto& sample : (*found)->samples)
                    if (sample.domain == Backend::ProfileTimingDomain::Gpu &&
                        sample.available())
                        ImGui::Text("%s: %.3f ms", sample.path.c_str(),
                                    *sample.durationMs);
            }
            if (capabilities.externalTimestamps)
                ImGui::TextDisabled(
                    "Frame: GL interval before swap, includes idle gaps");
            else
                ImGui::TextDisabled("Whole-frame/UI/native timing unavailable");
            ImGui::TextDisabled(
                "Excludes present/CUDA timing; do not sum scopes");
            ImGui::TreePop();
        }
    }
}

void debug(Renderer& renderer, bool topDown, bool* wireframe,
           const std::function<void()>& interaction,
           const std::function<void()>& lighting) {
    constexpr ImGuiTreeNodeFlags defaultOpen = ImGuiTreeNodeFlags_DefaultOpen;
    constexpr float minControlRatio = 0.48f;
    constexpr float labelWidthEm = 10.5f;
    RendererSettings& rendererSettings = renderer.settings();
    const float available = ImGui::GetContentRegionAvail().x;
    ImGui::PushItemWidth(
        std::max(available * minControlRatio,
                 available - ImGui::GetFontSize() * labelWidthEm));
    Rasterizer* rasterizer = renderer.rasterizer();
    if (ImGui::CollapsingHeader("Controls", defaultOpen)) {
        if (wireframe && renderer.capabilities().wireframe)
            ImGui::Checkbox("Wireframe", wireframe);
        ImGui::SeparatorText("Background");
        auto background = rendererSettings.background;
        const ImGuiColorEditFlags colorFlags =
            rasterizer ? ImGuiColorEditFlags_None : ImGuiColorEditFlags_NoAlpha;
        bool groundChanged = ImGui::Checkbox("Show Grid", &background.showGrid);
        groundChanged |= ImGui::ColorEdit4("Grid Color",
                                           &background.gridColor.x, colorFlags);
        if (ImGui::ColorEdit4("Background Color", &background.backgroundColor.x,
                              colorFlags))
            renderer.setBackgroundColor(background.backgroundColor);
        groundChanged |= ImGui::ColorEdit4(
            "Checker A", &background.checkerColor1.x, colorFlags);
        groundChanged |= ImGui::ColorEdit4(
            "Checker B", &background.checkerColor2.x, colorFlags);
        if (rasterizer) {
            const char* groundShadingLabels[] = {"Phong", "PBR"};
            int groundShading = static_cast<int>(background.groundShadingModel);
            if (ImGui::Combo("Ground Shading", &groundShading,
                             groundShadingLabels, 2)) {
                background.groundShadingModel =
                    static_cast<GroundShadingModel>(groundShading);
                groundChanged = true;
            }
        }
        groundChanged |= ImGui::SliderFloat(
            "Ground Metallic", &background.groundMetallic, 0.0f, 1.0f);
        groundChanged |= ImGui::SliderFloat(
            "Ground Roughness", &background.groundRoughness, 0.04f, 1.0f);
        groundChanged |= ImGui::DragFloat("Grid Scale", &background.gridScale,
                                          0.05f, 0.05f, 20.0f);
        groundChanged |=
            ImGui::DragFloat("Grid Line Width", &background.gridLineWidth,
                             0.001f, 0.001f, 0.49f);
        if (rasterizer)
            groundChanged |= ImGui::SliderFloat(
                "Grid Emission", &background.gridEmission, 0.0f, 2.0f);
        if (groundChanged)
            renderer.setGroundStyle(background);

        interaction();
    }

    if (ImGui::CollapsingHeader("Exposure", defaultOpen)) {
        float exposure = rendererSettings.exposure;
        if (ImGui::SliderFloat("Linear Exposure", &exposure, 0.0f, 5.0f))
            renderer.setExposure(exposure);
    }

    if (rasterizer && ImGui::CollapsingHeader("Post Processing", defaultOpen)) {
        ImGui::SliderFloat("Gamma Correction", &rendererSettings.gamma, 0.f,
                           5.f);
        const char* toneMapLabels[] = {"None", "Reinhard Simple", "Exponential",
                                       "ACES Narkowicz", "ACES Hill"};
        int toneMapMode = static_cast<int>(rendererSettings.toneMapMode);
        if (ImGui::Combo("Tone Mapping", &toneMapMode, toneMapLabels, 5)) {
            rendererSettings.toneMapMode =
                static_cast<ToneMapMode>(toneMapMode);
        }
        if (rendererSettings.toneMapMode != ToneMapMode::None) {
            ImGui::SliderFloat("Tone Map Exposure",
                               &rendererSettings.toneMapExposure, 0.f, 5.f);
        }
        ImGui::Checkbox("Bloom", &rendererSettings.bloom.enabled);
        if (rendererSettings.bloom.enabled) {
            ImGui::SliderFloat("Bloom Threshold",
                               &rendererSettings.bloom.threshold, 0.0f, 10.0f);
            ImGui::SliderFloat("Bloom Intensity",
                               &rendererSettings.bloom.intensity, 0.0f, 2.0f);
            ImGui::SliderInt("Bloom Iterations",
                             &rendererSettings.bloom.iterations, 0, 16);
            ImGui::SliderInt("Bloom Downsample",
                             &rendererSettings.bloom.downsample, 1, 8);
        }
    }

    if (renderer.capabilities().selectionOutline &&
        ImGui::CollapsingHeader("Selection")) {
        if (SelectionOutlineProcessor* outline = renderer.selectionOutline()) {
            SelectionOutlineConfig& config = outline->config();
            ImGui::Checkbox("Selection Outline", &config.enabled);
            float outlineColor[4] = {config.color.r, config.color.g,
                                     config.color.b, config.color.a};
            if (ImGui::ColorEdit4("Selection Outline Color", outlineColor)) {
                config.color = glm::vec4(outlineColor[0], outlineColor[1],
                                         outlineColor[2], outlineColor[3]);
            }
            ImGui::SliderFloat("Selection Outline Radius", &config.radius, 1.0f,
                               8.0f, "%.1f px");
        }
    }

    lighting();

    if (rasterizer && ImGui::CollapsingHeader("Shadows")) {
        float distance = rasterizer->getShadowDistance();
        if (ImGui::SliderFloat("Shadow Distance", &distance, 0.0f, 300.0f)) {
            rasterizer->setShadowDistance(distance);
        }
        ImGui::SetItemTooltip("Set to zero to disable shadows.");
        int pcfSamples = rasterizer->getShadowPcfSamples();
        if (ImGui::SliderInt("Shadow PCF Samples", &pcfSamples, 1, 16)) {
            rasterizer->setShadowPcfSamples(pcfSamples);
        }

        bool useCsm = rasterizer->getUseCsm();
        if (ImGui::Checkbox("Use CSM", &useCsm)) {
            rasterizer->setUseCsm(useCsm);
        }
        if (useCsm) {
            int cascadeCount = rasterizer->getCascadeCount();
            if (ImGui::SliderInt("CSM Cascade Count", &cascadeCount, 1,
                                 Rasterizer::MaxShadowCascades)) {
                rasterizer->setCascadeCount(cascadeCount);
            }
            float cascadeLambda = rasterizer->getCascadeLambda();
            if (ImGui::SliderFloat("CSM Cascade Lambda", &cascadeLambda, 0.0f,
                                   1.0f)) {
                rasterizer->setCascadeLambda(cascadeLambda);
            }
            bool useTightShadowFit = rasterizer->getUseTightShadowFit();
            if (ImGui::Checkbox("Tight Shadow Fit", &useTightShadowFit)) {
                rasterizer->setUseTightShadowFit(useTightShadowFit);
            }
            bool debugCascadeTint = rasterizer->getDebugCsmCascadeTint();
            if (ImGui::Checkbox("Debug CSM Cascade Tint", &debugCascadeTint)) {
                rasterizer->setDebugCsmCascadeTint(debugCascadeTint);
            }
        }
    }

    ImGui::PopItemWidth();
    if (!rasterizer)
        return;

    if (ImGui::CollapsingHeader("Diagnostics")) {
        bool frustumCulling = rasterizer->isFrustumCullingEnabled();
        if (ImGui::Checkbox("Frustum Culling", &frustumCulling)) {
            rasterizer->setFrustumCullingEnabled(frustumCulling);
        }
        bool debugRenderAABB = rasterizer->getDebugRenderAABB();
        if (ImGui::Checkbox("Show Render AABB", &debugRenderAABB)) {
            rasterizer->setDebugRenderAABB(debugRenderAABB);
        }
        if (frustumCulling) {
            // Batch = one instancer/draw group. Instance = one transform inside
            // that batch, culled by its world AABB.
            ImGui::Text("Culled Batches %d / %d",
                        rasterizer->getCullingCulledBatches(),
                        rasterizer->getCullingTotalBatches());
            ImGui::Text("Culled Instances %d / %d",
                        rasterizer->getCullingCulledInstances(),
                        rasterizer->getCullingTotalInstances());
        }
    }

    if (ImGui::CollapsingHeader("Shadow Map Preview")) {
        if (rasterizer->getUseCsm()) {
            const int cascadeCount = rasterizer->getCascadeCount();
            ImGui::Text("CSM Shadow Maps");
            if (ImGui::BeginTable("CSMShadowMapPreview", 2)) {
                for (int i = 0; i < cascadeCount; ++i) {
                    auto* cascadeFbo = rasterizer->getCascadeShadowFbo(i);
                    if (!cascadeFbo)
                        continue;
                    auto* depthTex = cascadeFbo->getDepthTexture();
                    if (!depthTex)
                        continue;
                    ImGui::TableNextColumn();
                    ImGui::Text("Cascade %d %dx%d", i, depthTex->getWidth(),
                                depthTex->getHeight());
                    const float side = ImGui::GetContentRegionAvail().x;
                    ImGui::Image(
                        ImGuiRhiRenderer::current().textureId(depthTex),
                        ImVec2(side, side), ImVec2(0, topDown ? 0 : 1),
                        ImVec2(1, topDown ? 1 : 0));
                }
                ImGui::EndTable();
            }
        } else {
            auto* shadowFbo = rasterizer->getShadowFbo();
            if (shadowFbo) {
                auto* depthTex = shadowFbo->getDepthTexture();
                if (depthTex) {
                    ImGui::Text("Shadow Map %dx%d", depthTex->getWidth(),
                                depthTex->getHeight());
                    ImGui::Image(
                        ImGuiRhiRenderer::current().textureId(depthTex),
                        ImVec2(128, 128), ImVec2(0, topDown ? 0 : 1),
                        ImVec2(1, topDown ? 1 : 0));
                }
            }
        }
    }
}

void viewport(Backend::Texture* texture, bool topDown, ImVec2& contentMin,
              ImVec2& contentSize, ImVec2& imageMin, ImVec2& imageSize) {
    contentMin = ImGui::GetCursorScreenPos();
    contentSize = ImGui::GetContentRegionAvail();

    const ImVec2 max(contentMin.x + contentSize.x,
                     contentMin.y + contentSize.y);
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    drawList->AddRectFilled(contentMin, max,
                            ImGui::GetColorU32(ImGuiCol_WindowBg));
    drawList->AddRect(contentMin, max, ImGui::GetColorU32(ImGuiCol_Border));

    imageMin = contentMin;
    imageSize = contentSize;
    if (texture && texture->getWidth() > 0 && texture->getHeight() > 0 &&
        contentSize.x > 1.0f && contentSize.y > 1.0f) {
        const float textureAspect = static_cast<float>(texture->getWidth()) /
                                    static_cast<float>(texture->getHeight());
        const float panelAspect = contentSize.x / contentSize.y;
        if (panelAspect > textureAspect) {
            imageSize.y = contentSize.y;
            imageSize.x = imageSize.y * textureAspect;
            imageMin.x += (contentSize.x - imageSize.x) * 0.5f;
        } else {
            imageSize.x = contentSize.x;
            imageSize.y = imageSize.x / textureAspect;
            imageMin.y += (contentSize.y - imageSize.y) * 0.5f;
        }

        ImGui::SetCursorScreenPos(imageMin);
        ImGui::Image(ImGuiRhiRenderer::current().textureId(texture), imageSize,
                     topDown ? ImVec2(0, 0) : ImVec2(0, 1),
                     topDown ? ImVec2(1, 1) : ImVec2(1, 0));
    }

    ImGui::SetCursorScreenPos(contentMin);
    const ImVec2 buttonSize(std::max(contentSize.x, 1.0f),
                            std::max(contentSize.y, 1.0f));
    ImGui::Dummy(buttonSize);
}

InteractionMode viewportToolbox(ImVec2 origin, ImVec2 size,
                                InteractionMode mode, ViewportTools enabled,
                                const char* cameraLabel) {
    const ImGuiStyle& style = ImGui::GetStyle();
    const float margin = style.ItemSpacing.x;
    const float side = ImGui::GetFrameHeight() + style.FramePadding.x * 2.0f;
    const ImVec2 toolboxSize(side + style.WindowPadding.x * 2.0f,
                             side * 3 + style.ItemSpacing.y * 2 +
                                 style.WindowPadding.y * 2);
    if (toolboxSize.x + margin * 2 > size.x ||
        toolboxSize.y + margin * 2 > size.y)
        return mode;

    const ImVec2 pos(origin.x + margin, origin.y + margin);
    ImGui::SetCursorScreenPos(pos);
    ImGui::PushStyleColor(ImGuiCol_ChildBg,
                          ImGui::GetStyleColorVec4(ImGuiCol_WindowBg));
    if (ImGui::BeginChild("ViewportToolbox", toolboxSize,
                          ImGuiChildFlags_Borders,
                          ImGuiWindowFlags_NoScrollbar |
                              ImGuiWindowFlags_NoScrollWithMouse)) {
        auto button = [&](const char* label, const char* tooltip,
                          InteractionMode value, bool available) {
            ImGui::BeginDisabled(!available);
            const auto color =
                mode == value ? ImGuiCol_HeaderHovered : ImGuiCol_ChildBg;
            ImGui::PushStyleColor(ImGuiCol_Button,
                                  ImGui::GetStyleColorVec4(color));
            if (ImGui::Button(label, ImVec2(side, side)))
                mode = value;
            ImGui::PopStyleColor();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort))
                ImGui::SetTooltip("%s", tooltip);
            ImGui::EndDisabled();
        };
        button(ICON_FA_ARROW_POINTER "##InspectMode", "Inspect",
               InteractionMode::Inspect, enabled.inspect);
        button(ICON_FA_UP_DOWN_LEFT_RIGHT "##EditMode", "Edit Transform",
               InteractionMode::Edit, enabled.edit);
        button(ICON_FA_HAND_FIST "##ForceMode", "Apply Force",
               InteractionMode::Force, enabled.force);
    }
    ImGui::EndChild();
    ImGui::PopStyleColor();

    const float labelX = pos.x + toolboxSize.x + style.ItemSpacing.x;
    if (cameraLabel && labelX + ImGui::CalcTextSize(cameraLabel).x + margin <=
                           origin.x + size.x) {
        ImGui::SetCursorScreenPos(ImVec2(labelX, pos.y + style.FramePadding.y));
        ImGui::TextDisabled("%s", cameraLabel);
    }
    return mode;
}

} // namespace KE::RendererWidgets
