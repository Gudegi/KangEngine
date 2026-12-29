#version 410 core
#import "shadow_clip.glsl"
void main() {
#ifdef KE_TILED
    clipShadowTile();
#endif
}
