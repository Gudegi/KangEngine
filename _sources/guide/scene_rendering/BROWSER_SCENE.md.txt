---
myst:
  heading_anchors: 3
---

```{include} ../../../../docs/scene_rendering/BROWSER_SCENE.md
:end-before: <!-- Scene demo -->
```

```{raw} html
<div id="kang-scene-section" hidden>
<p>Try the recording without installing anything. Click <strong>Start interactive demo</strong>,
then focus the viewer and press <strong>Space</strong> to play or pause.
Drag to orbit and scroll to zoom. If the timeline is hidden, open the
standalone viewer in a wider window.</p>
<p><button type="button" onclick="const frame = document.getElementById('kang-scene-demo'); frame.src = frame.dataset.src; frame.hidden = false; this.hidden = true;">Start interactive demo</button>
<a href="../../demos/scene/" target="_blank" rel="noopener">Open standalone viewer</a></p>
<iframe id="kang-scene-demo" title="KangEngine recorded scene viewer"
        data-src="../../demos/scene/" hidden width="100%" height="640"
        style="border: 0" loading="lazy"></iframe>
</div>
```

```{include} ../../../../docs/scene_rendering/BROWSER_SCENE.md
:start-after: <!-- Scene demo -->
:end-before: <!-- Physics demo -->
```

```{raw} html
<div id="kang-physics-section" hidden>
<p><button type="button" onclick="const frame = document.getElementById('kang-physics-demo'); frame.src = frame.dataset.src; frame.hidden = false; this.hidden = true;">Start physics demo</button>
<a href="../../demos/rigid-body/" target="_blank" rel="noopener">Open standalone physics demo</a></p>
<iframe id="kang-physics-demo" title="KangEngine CPU PhysX simulation"
        data-src="../../demos/rigid-body/" hidden width="100%" height="640"
        style="border: 0" loading="lazy"></iframe>
</div>
```

```{include} ../../../../docs/scene_rendering/BROWSER_SCENE.md
:start-after: <!-- Physics demo -->
```
