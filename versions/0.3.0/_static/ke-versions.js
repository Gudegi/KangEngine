// The candidate packer supplies the available editions and their page sets.
const editions = {"links": [{"label": "Stable v0.5.1", "pages": ["api/adapters.html", "api/animation.html", "api/app_controls.html", "api/asset.html", "api/coordinates.html", "api/exports.html", "api/geometry.html", "api/index.html", "api/material.html", "api/motion.html", "api/motion_data.html", "api/native_physics.html", "api/physics.html", "api/python.html", "api/rendering.html", "api/scene.html", "api/simulation.html", "api/tasks.html", "api/terrain.html", "api/utils.html", "api/visual.html", "examples/index.html", "genindex.html", "guide/API_OVERVIEW.html", "guide/CHANGELOG.html", "guide/KELAB.html", "guide/MIMICKIT.html", "guide/NEWTON.html", "guide/OVRTX.html", "guide/advanced/BUILD_FROM_SOURCE.html", "guide/advanced/CUSTOM_GRAPHICS_PIPELINES.html", "guide/advanced/INDEX.html", "guide/advanced/PHYSX_GPU.html", "guide/advanced/RUNTIME_ARCHITECTURE.html", "guide/advanced/WEBGPU.html", "guide/animation/ARTICULATION_MOTION.html", "guide/animation/FOOT_CONTACT.html", "guide/animation/INDEX.html", "guide/animation/LOAD_MOTION.html", "guide/animation/MOTION_MATCHING.html", "guide/animation/RETARGETING.html", "guide/animation/SMPL.html", "guide/animation/VISUALS.html", "guide/getting_started/FIRST_SCENE.html", "guide/getting_started/FIRST_SIMULATION.html", "guide/getting_started/HELLO_APP.html", "guide/getting_started/INSTALLATION.html", "guide/getting_started/SUPPORT.html", "guide/getting_started/VERIFY_INSTALLATION.html", "guide/getting_started/index.html", "guide/index.html", "guide/integrations/INDEX.html", "guide/integrations/MCP.html", "guide/integrations/mcp/REFERENCE.html", "guide/integrations/mcp/SCENARIOS.html", "guide/integrations/mcp/WORKFLOWS.html", "guide/scene_rendering/BROWSER_SCENE.html", "guide/scene_rendering/CAMERA_VIEWER.html", "guide/scene_rendering/DEBUG_VISUALIZATION.html", "guide/scene_rendering/INDEX.html", "guide/scene_rendering/KSCENE.html", "guide/scene_rendering/LIGHTING.html", "guide/scene_rendering/LOAD_ASSETS.html", "guide/scene_rendering/MATERIALS_TEXTURES.html", "guide/scene_rendering/VIDEO_RECORDING.html", "guide/simulation/ARTICULATION.html", "guide/simulation/ARTICULATION_BUILDER.html", "guide/simulation/COLLISION_MATERIALS.html", "guide/simulation/COLLISION_SHAPES.html", "guide/simulation/CONTACT_SENSORS.html", "guide/simulation/D6_JOINTS.html", "guide/simulation/DOF_CONTROL.html", "guide/simulation/FIXED_TIMESTEP.html", "guide/simulation/INDEX.html", "guide/simulation/MASS_PROPERTIES.html", "guide/simulation/MULTI_ENV.html", "guide/simulation/PROCEDURAL_TERRAIN.html", "guide/simulation/RIGID_BODIES.html", "guide/simulation/RUN_MODES.html", "guide/simulation/STATE_AND_RESET.html", "guide/simulation/VISUALIZATION.html", "guide/tools/CONVEX_DECOMPOSITION.html", "guide/tools/EDITOR_ADDONS.html", "guide/tools/EDITOR_PROJECT_DATA.html", "guide/tools/INDEX.html", "guide/tools/SCENE_EDITOR.html", "guide/tools/editor/GRAPH_EDITOR.html", "guide/tools/editor/MOTION_EDITING.html", "guide/tools/editor/MOTION_VIEWER.html", "guide/tools/editor/OUTPUT.html", "guide/tools/editor/PHYSICS_PREVIEW.html", "guide/tools/editor/PROJECTS.html", "guide/tools/editor/SCENE_EDITING.html", "guide/tools/editor/SHORTCUTS.html", "guide/tools/editor/TIMELINE.html", "guide/troubleshooting/BLANK_VIEWPORT.html", "guide/troubleshooting/BROWSER_DEMO.html", "guide/troubleshooting/EDITOR_RECOVERY.html", "guide/troubleshooting/FBX_SCALE.html", "guide/troubleshooting/INDEX.html", "guide/troubleshooting/NO_MATCHING_DISTRIBUTION.html", "guide/troubleshooting/RESET_POSITION.html", "guide/utils/BATCH_FSM.html", "guide/utils/INDEX.html", "index.html", "py-modindex.html", "search.html"], "prefix": "../../"}, {"label": "Development v0.5.1", "pages": ["api/adapters.html", "api/animation.html", "api/app_controls.html", "api/asset.html", "api/coordinates.html", "api/exports.html", "api/geometry.html", "api/index.html", "api/material.html", "api/motion.html", "api/motion_data.html", "api/native_physics.html", "api/physics.html", "api/python.html", "api/rendering.html", "api/scene.html", "api/simulation.html", "api/tasks.html", "api/terrain.html", "api/utils.html", "api/visual.html", "examples/index.html", "genindex.html", "guide/API_OVERVIEW.html", "guide/CHANGELOG.html", "guide/KELAB.html", "guide/MIMICKIT.html", "guide/NEWTON.html", "guide/OVRTX.html", "guide/advanced/BUILD_FROM_SOURCE.html", "guide/advanced/CUSTOM_GRAPHICS_PIPELINES.html", "guide/advanced/INDEX.html", "guide/advanced/PHYSX_GPU.html", "guide/advanced/RUNTIME_ARCHITECTURE.html", "guide/advanced/WEBGPU.html", "guide/animation/ARTICULATION_MOTION.html", "guide/animation/FOOT_CONTACT.html", "guide/animation/INDEX.html", "guide/animation/LOAD_MOTION.html", "guide/animation/MOTION_MATCHING.html", "guide/animation/RETARGETING.html", "guide/animation/SMPL.html", "guide/animation/VISUALS.html", "guide/getting_started/FIRST_SCENE.html", "guide/getting_started/FIRST_SIMULATION.html", "guide/getting_started/HELLO_APP.html", "guide/getting_started/INSTALLATION.html", "guide/getting_started/SUPPORT.html", "guide/getting_started/VERIFY_INSTALLATION.html", "guide/getting_started/index.html", "guide/index.html", "guide/integrations/INDEX.html", "guide/integrations/MCP.html", "guide/integrations/mcp/REFERENCE.html", "guide/integrations/mcp/SCENARIOS.html", "guide/integrations/mcp/WORKFLOWS.html", "guide/scene_rendering/BROWSER_SCENE.html", "guide/scene_rendering/CAMERA_VIEWER.html", "guide/scene_rendering/DEBUG_VISUALIZATION.html", "guide/scene_rendering/INDEX.html", "guide/scene_rendering/KSCENE.html", "guide/scene_rendering/LIGHTING.html", "guide/scene_rendering/LOAD_ASSETS.html", "guide/scene_rendering/MATERIALS_TEXTURES.html", "guide/scene_rendering/VIDEO_RECORDING.html", "guide/simulation/ARTICULATION.html", "guide/simulation/ARTICULATION_BUILDER.html", "guide/simulation/COLLISION_MATERIALS.html", "guide/simulation/COLLISION_SHAPES.html", "guide/simulation/CONTACT_SENSORS.html", "guide/simulation/D6_JOINTS.html", "guide/simulation/DOF_CONTROL.html", "guide/simulation/FIXED_TIMESTEP.html", "guide/simulation/INDEX.html", "guide/simulation/MASS_PROPERTIES.html", "guide/simulation/MULTI_ENV.html", "guide/simulation/PROCEDURAL_TERRAIN.html", "guide/simulation/RIGID_BODIES.html", "guide/simulation/RUN_MODES.html", "guide/simulation/STATE_AND_RESET.html", "guide/simulation/VISUALIZATION.html", "guide/tools/CONVEX_DECOMPOSITION.html", "guide/tools/EDITOR_ADDONS.html", "guide/tools/EDITOR_PROJECT_DATA.html", "guide/tools/INDEX.html", "guide/tools/SCENE_EDITOR.html", "guide/tools/editor/GRAPH_EDITOR.html", "guide/tools/editor/MOTION_EDITING.html", "guide/tools/editor/MOTION_VIEWER.html", "guide/tools/editor/OUTPUT.html", "guide/tools/editor/PHYSICS_PREVIEW.html", "guide/tools/editor/PROJECTS.html", "guide/tools/editor/SCENE_EDITING.html", "guide/tools/editor/SHORTCUTS.html", "guide/tools/editor/TIMELINE.html", "guide/troubleshooting/BLANK_VIEWPORT.html", "guide/troubleshooting/BROWSER_DEMO.html", "guide/troubleshooting/EDITOR_RECOVERY.html", "guide/troubleshooting/FBX_SCALE.html", "guide/troubleshooting/INDEX.html", "guide/troubleshooting/NO_MATCHING_DISTRIBUTION.html", "guide/troubleshooting/RESET_POSITION.html", "guide/utils/BATCH_FSM.html", "guide/utils/INDEX.html", "index.html", "py-modindex.html", "search.html"], "prefix": "../../dev/"}, {"label": "Archive v0.5.0", "pages": ["api/adapters.html", "api/animation.html", "api/app_controls.html", "api/asset.html", "api/coordinates.html", "api/exports.html", "api/geometry.html", "api/index.html", "api/material.html", "api/motion.html", "api/motion_data.html", "api/native_physics.html", "api/physics.html", "api/python.html", "api/rendering.html", "api/scene.html", "api/simulation.html", "api/tasks.html", "api/terrain.html", "api/utils.html", "api/visual.html", "examples/index.html", "genindex.html", "guide/API_OVERVIEW.html", "guide/CHANGELOG.html", "guide/KELAB.html", "guide/KELAB_BENCHMARKS.html", "guide/MIMICKIT.html", "guide/NEWTON.html", "guide/OVRTX.html", "guide/advanced/BUILD_FROM_SOURCE.html", "guide/advanced/CUSTOM_GRAPHICS_PIPELINES.html", "guide/advanced/INDEX.html", "guide/advanced/PHYSX_GPU.html", "guide/advanced/RUNTIME_ARCHITECTURE.html", "guide/advanced/WEBGPU.html", "guide/animation/ARTICULATION_MOTION.html", "guide/animation/FOOT_CONTACT.html", "guide/animation/INDEX.html", "guide/animation/LOAD_MOTION.html", "guide/animation/MOTION_MATCHING.html", "guide/animation/RETARGETING.html", "guide/animation/SMPL.html", "guide/animation/VISUALS.html", "guide/getting_started/FIRST_SCENE.html", "guide/getting_started/FIRST_SIMULATION.html", "guide/getting_started/HELLO_APP.html", "guide/getting_started/INSTALLATION.html", "guide/getting_started/SUPPORT.html", "guide/getting_started/VERIFY_INSTALLATION.html", "guide/getting_started/index.html", "guide/index.html", "guide/integrations/INDEX.html", "guide/integrations/MCP.html", "guide/integrations/mcp/REFERENCE.html", "guide/integrations/mcp/SCENARIOS.html", "guide/integrations/mcp/WORKFLOWS.html", "guide/scene_rendering/BROWSER_SCENE.html", "guide/scene_rendering/CAMERA_VIEWER.html", "guide/scene_rendering/DEBUG_VISUALIZATION.html", "guide/scene_rendering/INDEX.html", "guide/scene_rendering/LIGHTING.html", "guide/scene_rendering/LOAD_ASSETS.html", "guide/scene_rendering/MATERIALS_TEXTURES.html", "guide/scene_rendering/VIDEO_RECORDING.html", "guide/simulation/ARTICULATION.html", "guide/simulation/ARTICULATION_BUILDER.html", "guide/simulation/COLLISION_MATERIALS.html", "guide/simulation/COLLISION_SHAPES.html", "guide/simulation/CONTACT_SENSORS.html", "guide/simulation/D6_JOINTS.html", "guide/simulation/DOF_CONTROL.html", "guide/simulation/FIXED_TIMESTEP.html", "guide/simulation/INDEX.html", "guide/simulation/MASS_PROPERTIES.html", "guide/simulation/MULTI_ENV.html", "guide/simulation/PROCEDURAL_TERRAIN.html", "guide/simulation/RIGID_BODIES.html", "guide/simulation/RUN_MODES.html", "guide/simulation/STATE_AND_RESET.html", "guide/simulation/VISUALIZATION.html", "guide/tools/CONVEX_DECOMPOSITION.html", "guide/tools/EDITOR_ADDONS.html", "guide/tools/EDITOR_PROJECT_DATA.html", "guide/tools/INDEX.html", "guide/tools/SCENE_EDITOR.html", "guide/tools/editor/GRAPH_EDITOR.html", "guide/tools/editor/MOTION_EDITING.html", "guide/tools/editor/MOTION_VIEWER.html", "guide/tools/editor/OUTPUT.html", "guide/tools/editor/PHYSICS_PREVIEW.html", "guide/tools/editor/PROJECTS.html", "guide/tools/editor/SCENE_EDITING.html", "guide/tools/editor/SHORTCUTS.html", "guide/tools/editor/TIMELINE.html", "guide/troubleshooting/BLANK_VIEWPORT.html", "guide/troubleshooting/BROWSER_DEMO.html", "guide/troubleshooting/EDITOR_RECOVERY.html", "guide/troubleshooting/FBX_SCALE.html", "guide/troubleshooting/INDEX.html", "guide/troubleshooting/NO_MATCHING_DISTRIBUTION.html", "guide/troubleshooting/RESET_POSITION.html", "guide/utils/BATCH_FSM.html", "guide/utils/INDEX.html", "index.html", "py-modindex.html", "search.html"], "prefix": "../0.5.0/"}], "channel": "Archive"};
const versionMenu = document.querySelector(".ke-version");
if (versionMenu) {
  if (editions.channel) {
    versionMenu.querySelector(".ke-version-channel").textContent = editions.channel;
  }

  const closeOutside = event => {
    if (versionMenu.open && !versionMenu.contains(event.target)) versionMenu.open = false;
  };
  document.addEventListener("click", closeOutside);
  document.addEventListener("focusin", closeOutside);
  document.addEventListener("keydown", event => {
    if (versionMenu.open && event.key === "Escape") {
      versionMenu.open = false;
      versionMenu.querySelector("summary").focus();
    }
  });

  const directory = new URL(versionMenu.dataset.root, location.href);
  const path = versionMenu.dataset.path;
  const links = document.querySelector("#ke-versions");
  const sectionLinks = [];
  for (const edition of editions.links) {
    const available = edition.pages.includes(path);
    const link = document.createElement("a");
    const page = available ? path : "index.html?missing=1";
    const target = new URL(edition.prefix + page, directory);
    if (available && path === "search.html") target.search = location.search;
    link.href = target.href;
    link.textContent = edition.label;
    if (available) sectionLinks.push(link);
    else link.textContent += " (contents)";
    links.append(link);
  }

  // Keep section links current even when the reader follows an in-page link.
  const notice = document.createElement("p");
  notice.id = "ke-version-note";
  notice.setAttribute("role", "status");
  const syncSection = () => {
    for (const link of sectionLinks) link.hash = location.hash;
    notice.remove();
    const id = decodeURIComponent(location.hash.slice(1));
    const target = document.getElementById(id);
    if (new URLSearchParams(location.search).has("missing")) {
      notice.textContent = "That page is unavailable in this edition. Choose a topic below.";
    } else if (id && !target) {
      notice.textContent = "This section is unavailable in this edition. Check the contents or switch versions.";
    } else {
      const details = target?.closest("details");
      if (details) {
        details.open = true;
        target.scrollIntoView();
      }
      const definition = target?.closest("dt.sig");
      if (definition && definition.id !== id) {
        if (id.includes("ForceSensor") || id.endsWith(".add_force_sensor")) {
          notice.textContent = "Use add_contact_sensor() and read data.normal_force or normal_impulse for the old normal-only result. Net force and impulse include friction by default.";
        } else if (id.includes("VertexColorMaterial")) {
          notice.textContent = "VertexColorMaterial is now ColorMaterial.";
        } else {
          return;
        }
        definition.nextElementSibling.prepend(notice);
        definition.scrollIntoView();
      }
      return;
    }
    document.querySelector("article").prepend(notice);
  };
  syncSection();
  window.addEventListener("hashchange", syncSection);
}
