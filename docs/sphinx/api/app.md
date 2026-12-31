# Application

Application lifecycle, camera access, and viewport interaction.

The App advances [asynchronous imports](asset.rst) as it draws frames
and cancels unfinished jobs on close. Use textures only while the App is open.

Use `app.debug.overlay`, `app.debug.geometry`, `app.debug.world_text`, and
`app.debug.screen_text` for debug visualization. These reference existing
helpers; only `geometry` creates SceneGraph objects.

```{eval-rst}
.. autoclass:: kangengine.app.DebugContext
   :members:
```

```{eval-rst}
.. currentmodule:: kangengine

.. autoclass:: App

.. automethod:: App.raycast

.. automethod:: App.set_simulation_hotkeys_enabled

.. automethod:: App.read_rgb_pixels

.. automethod:: App.should_close

.. automethod:: App.update_and_draw

.. autoclass:: SimulationTimingConfig
   :members:

.. autoclass:: SceneContext

.. autoclass:: DebugGeometry

.. autoclass:: DebugOverlay

.. autoclass:: WorldText

.. autoclass:: ScreenText

.. autoclass:: RenderablePrimView

.. autoclass:: RayPickResult
```

## Customize viewport input

Set `app.camera_keyboard_enabled = False` to reserve WASD for your application.
To change one action, register a callback that returns `True` for the actions
it handles. For example, keep the camera target fixed during right drags
while allowing the other navigation controls.

```python
def lock_look(action: str, x: float, y: float) -> bool:
    return action == "look"


app.set_camera_input_callback(callback=lock_look)
```

Pass `callback=None` to restore default behavior. This callback runs on the
App thread for native windows and `viewer="web"`. The standalone WebAssembly
viewer and `viewer="scene"` handle camera input in the browser.

## ke.imgui

Small Dear ImGui binding for application panels and controls. Access these
functions through `ke.imgui`.

```{eval-rst}
.. automodule:: kangengine.imgui
   :members:
   :imported-members:
   :member-order: alphabetical
   :undoc-members:
```

## ke.keys

Keyboard constants accepted by the `App` input helpers. Access them through
`ke.keys`, for example `ke.keys.ESCAPE`, `ke.keys.SPACE`, or `ke.keys.A`.

```{eval-rst}
.. automodule:: kangengine.keys
   :members:
   :imported-members:
   :member-order: alphabetical
   :undoc-members:
```
