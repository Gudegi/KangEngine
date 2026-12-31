# Render output

Choose **Rendering** after opening a scene. Frame the subject, then check the camera and output dimensions before saving.

![Rendering workspace showing the sample scene and camera controls](../../images/editor/output.png)

**1. Inspect the camera frame.** Compare the saved PNG with the framed area at the selected resolution.

## Frame and save a render

In **Rendering**, find **Output** and **Settings** above **Camera View**
and **Result** on the left. Reopen panels from **View**. Menus and older
layouts use **Render Output**, **Render Settings**, and **Render Result**.

1. In **Output**, choose a folder, a base name without the extension,
   and an image size. **Custom** accepts 2 to 8192 pixels per dimension.
2. In **Camera View**, select **Viewport Camera** or a scene camera.
   If the panel is short, open **Framing...** for the camera controls.
   **Match output** fits the preview to the chosen aspect ratio. **Lock view**
   holds the shot while you move around the scene. **Thirds** draws preview
   guides that stay out of the saved image.
3. To keep a viewpoint in the scene, use **New from View**. For an existing
   camera, use **Inspect** to edit the lens or **Apply Viewport Camera** in
   **Inspector** to copy the current viewport position, orientation, and lens.
4. In **Settings**, choose a shadow and bloom quality preset, then
   adjust exposure, tone mapping, gamma, shadows, and background. Edit lights
   and materials in **Inspector**. Use **View → Renderer Debug** for culling,
   bounding boxes, draw calls, and GPU statistics.
5. Return to **Output** and choose **Save PNG**. The camera image
   excludes debug drawing, IK handles and motion trails unless you enable
   **Include debug**. If the name is
   taken, the editor adds a number and shows the saved path.

The editor renders directly at the selected size, even when the viewport
is smaller. Enable **Transparent PNG** to remove the background and skybox
from stills and numbered PNGs. Scene geometry such as a floor stays visible.
This setting leaves the viewport and live recordings unchanged.

With a motion loaded, choose **PNG Sequence** and use **Save frame** to save
the current timeline frame, for example `walk_000045.png`. This saves one
frame per click. MP4 export requires even dimensions. If either dimension
is odd, the panel shows **PNG Sequence** until both are even again.

![Camera PNG showing the ball above three blocks without editor panels](../../images/editor/render.png)

**2. Open the saved image.** With the Ball Drop camera at Full HD, expect
a 1920 × 1080 file with the same framing and no selection outline.

### Render a motion

1. Load a motion and optionally set a loop with **Timeline → Range**. In **Output**,
   choose **MP4** or **PNG Sequence** and set the output **FPS**.
2. Under **Frame range**, check **Range**. The default follows the loop
   range when one is set and uses **Full Motion** otherwise. Choose **Custom**
   to enter **Start** and **End** without changing the playback loop.
3. Set **Step** to the interval between source frames. With a range of 45–50
   and a step of 2, the editor saves frames 45, 47, and 49. Check the frame
   count, duration, and playback speed before choosing **Render Animation**
   at the top of **Output**.

If MP4 playback would be faster or slower than the source, choose
**Match source speed** below **Render Animation** to set the output FPS
to the source FPS divided by **Step**. For a 30 FPS clip with a step of 2,
this sets the output to 15 FPS. Live recording shares this FPS setting.

The editor applies each pose and saves it before advancing. You can start
while paused. A low display FPS limit slows the export without dropping
frames. At 60 FPS, frames 0–300 with a step of 1 produce 301 frames and
about 5.02 seconds of video. PNG files keep the source frame numbers in
a separate folder, for example `walk/walk_000045.png`.

The editor reserves a name when the export starts. If a file or another
export already uses that name, the editor adds a number. Before marking
an MP4 complete, it reads the video back to check the frame count. This
last step can take time for long clips.

Use **Cancel** or **Esc** to stop. The editor returns to the original time
and playback state after completion, cancellation, or a save error. Incomplete
files and folders keep a `.partial` marker. When previewing an IK result,
choose only frames that have been solved. For live physics, use live recording.

### Compare saved renders

Select **Result** beside **Camera View** to inspect the last successful
camera export. A still shows the saved PNG. An animation shows the last frame
written to the sequence or encoded in the MP4. The frame number refers to the
source timeline. The editor loads the image when you view it.

Render the same frame of the same motion again and switch between **A Latest**
and **B Previous** to compare changes. A narrow panel shows **A** and **B**.
You can also compare two stills.
Keep each file at its original path until you view it. If you move a file,
restore it and choose **Retry**.

Use the wheel or **+** and **−** to zoom, drag to pan, and choose **Fit** to
reset the view. Both results share the zoom and position, even when their
aspect ratios differ.
These controls leave the scene camera and timeline unchanged.

Use **Copy Path** or **Open Folder** for the selected file. Cancelled or
failed exports and live recordings leave the comparison intact. Opening a
different scene clears both previews.

### Record live video

Toggle MP4 recording with **Live recording**, the **Recording** panel,
or **Shift+T**. Press **T** for a screenshot.

The viewport scales down to fit the selected size without upscaling.
Check dimensions above the start button. Select **MP4** to adjust quality.

The output FPS sets video playback timing independently of **Settings →
Preferences → Display → FPS limit**. Neither setting changes the source
motion rate or physics time step.
