#version 410 core
uniform sampler2D ke_g1_b0;
in vec2 texCoord;
in vec4 vertexColor;
out vec4 outColor;
void main() {
#ifdef KE_DEPTH
    ivec2 size = textureSize(ke_g1_b0, 0);
    float depth =
        texelFetch(ke_g1_b0,
                   clamp(ivec2(texCoord * vec2(size)), ivec2(0), size - 1), 0)
            .r;
    outColor = vertexColor * vec4(vec3(depth), 1.0);
#else
    outColor = vertexColor * texture(ke_g1_b0, texCoord);
#endif
}
