// TileCamera is shared by the surface and forward vertex stages.
#ifdef KE_SKYBOX
#define aCameraRow float(gl_InstanceID)
#else
layout(location = 12) in float aCameraRow;
#endif
#import "tile_camera_data.glsl"
flat out vec4 vBounds;
flat out float vTile;

void projectTile() {
    vec4 tile = cameras[int(aCameraRow)].tile;
    gl_Position.xy = gl_Position.xy * tile.xy + gl_Position.w * tile.zw;
    vBounds = cameras[int(aCameraRow)].bounds;
    vTile = aCameraRow;
}
