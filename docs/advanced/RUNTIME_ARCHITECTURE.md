# Runtime Architecture

KangEngine has two paths for updating rendered objects. They differ in **who
owns the transform state and how changes reach the renderer**. Both paths can
coexist in one scene.

| What you need | Choose | Start with |
| --- | --- | --- |
| Build a scene and edit individual objects or parent-child groups. | **SceneGraph** | `app.scene.add_mesh()` — [First Scene](../getting_started/FIRST_SCENE.md). |
| Display pose arrays produced by simulation, animation, or another application. | **ExternalBuffer** | `SimWorldVisualizer.add()` for simulation, or `RigidVisual.apply_pose()` for supplied poses — [Visualization](../simulation/VISUALIZATION.md). |

Start with SceneGraph unless another system already manages the poses. Simulation
can also use `SimWorldVisualizer.add_scene_graph()` when individual scene prims
are needed for inspection.

```mermaid
%%{init: {"theme": "base", "htmlLabels": false, "themeVariables": {"primaryColor": "#ffffff", "primaryTextColor": "#274237", "primaryBorderColor": "#325546", "lineColor": "#7fb39c", "clusterBkg": "#eaf0ed", "clusterBorder": "#9bc6b4", "titleColor": "#274237"}}}%%
flowchart TB
    subgraph SG[SceneGraph]
        PRIM["Prim owns local transforms"]
        WORLD["Resolve hierarchy → world transforms"]
        PRIM --> WORLD
    end
    subgraph EB[ExternalBuffer]
        SOURCE["External data producer owns poses"]
        BUFFER["Supply world-transform buffer"]
        SOURCE --> BUFFER
    end
    WORLD --> RENDER[Renderer]
    BUFFER --> RENDER

    style RENDER fill:#325546,stroke:#9bc6b4,color:#ffffff
```

## Scene track (SceneGraph)

Use scene prims for authored objects, paths, hierarchy, transforms, materials,
selection, and editor interaction. Edit a Prim through the scene API or gizmo;
its hierarchy determines the world transform used for rendering.

## External state track (ExternalBuffer)

Use ExternalBuffer when transforms are managed outside scene prims. Supply
CPU or GPU world-transform buffers without updating each object's Prim.

Inspired by **data-oriented design (DOD)**, this path organizes transform
updates around arrays processed in batches rather than individual scene-object
edits. The producer owns the state; rendering consumes the supplied buffers.

Typical sources include:

- Robot and rigid-body poses computed by a physics engine.
- Crowd poses computed by an external animation system.
- Pose arrays read from files or received over a network.
- Instance transforms computed directly by the application.

Picking is supported; edits go to the state owner. For example, a physics
adapter forwards force or reset commands to the simulator. Gizmos do not
overwrite external poses. Both tracks can share meshes and materials and use
instanced rendering.

## Cost of synchronizing many poses

SceneGraph applies one Python setter per object; ExternalBuffer supplies one
precomputed CPU pose array. Both render identical images with matching draw
counts. The right panel makes no pose updates.

![Frame interval with all poses updated and with no updates](../images/architecture/scenegraph_vs_externalbuffer.png)

Lower is better; the panels use different vertical scales. Points show the
median of five run averages; bars show their full range. RTX 4090 / i7-13700K,
Native WebGPU (Vulkan), 960 × 640, headless; 80 warm-up and 320 measured frames.

Timing includes Python updates, rendering, and one final readback amortized
over the measured frames. Physics and pose generation are excluded. This
compares CPU pose-delivery workflows, not general renderer or GPU simulation
performance.
