#import "common/fullscreen.wgsl"
#import "common/post_single_input.wgsl"

// Narkowicz ACES approximation and Stephen Hill/MJP BakingLab fitted ACES,
// with the same coefficients and attribution as tone_map.fs.
fn acesNarkowicz(x: vec3f) -> vec3f {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14),
                 vec3f(0), vec3f(1));
}

fn acesFitted(input: vec3f) -> vec3f {
    let inputMat =
        mat3x3f(vec3f(.59719, .07600, .02840), vec3f(.35458, .90834, .13383),
                vec3f(.04823, .01566, .83777));
    let outputMat = mat3x3f(vec3f(1.60475, -.10208, -.00327),
                            vec3f(-.53108, 1.10813, -.07276),
                            vec3f(-.07367, -.00605, 1.07602));
    let v = inputMat * input;
    let a = v * (v + .0245786) - .000090537;
    let b = v * (.983729 * v + .4329510) + .238081;
    return clamp(outputMat * (a / b), vec3f(0), vec3f(1));
}

@fragment fn fs(input: Vertex) -> @location(0) vec4f {
    let color = textureSample(source, sourceSampler, input.uv);
    var mapped = color.rgb * params.w;
    switch i32(params.y) {
        case 1: {
            mapped *= params.z;
            mapped /= mapped + vec3f(1);
        }
        case 2: {
            mapped = vec3f(1) - exp(-mapped * params.z);
        }
        case 3: {
            mapped = acesNarkowicz(mapped * params.z);
        }
        case 4: {
            mapped = acesFitted(mapped * params.z);
        }
        default: {
        }
    }
    return vec4f(pow(max(mapped, vec3f(0)), vec3f(1.0 / params.x)), color.a);
}
