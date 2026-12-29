fn attenuation(distance: f32, range: f32) -> f32 {
    let f = clamp(1.0 - distance / max(range, .0001), 0.0, 1.0);
    return f * f / max(distance * distance, 1.0);
}

fn evaluateWeighted(
    n: vec3f,
    v: vec3f,
    l: vec3f,
    radiance: vec3f,
    albedo: vec3f,
    metallic: f32,
    roughness: f32,
    factors: vec2f
) -> vec3f {
    let h = normalize(v + l);
    let nv = max(dot(n, v), 0.0);
    let nl = max(dot(n, l), 0.0);
    let f0 = mix(vec3f(.04), albedo, metallic);
    let f = f0 + (1.0 - f0) * pow(clamp(1.0 - dot(h, v), 0.0, 1.0), 5.0);
    let k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
    let g = nv / max(nv * (1.0 - k) + k, .000001) * nl /
            max(nl * (1.0 - k) + k, .000001);
    let a2 = pow(roughness, 4.0);
    let nh = max(dot(n, h), 0.0);
    let d = nh * nh * (a2 - 1.0) + 1.0;
    let specular = (a2 / max(3.14159265 * d * d, .000001)) * g * f /
                   max(4.0 * nv * nl, .000001);
    return ((1.0 - f) * (1.0 - metallic) * albedo / 3.14159265 * factors.x +
            specular * factors.y) *
           radiance * nl;
}

fn evaluate(
    n: vec3f,
    v: vec3f,
    l: vec3f,
    radiance: vec3f,
    albedo: vec3f,
    metallic: f32,
    roughness: f32
) -> vec3f {
    return evaluateWeighted(n, v, l, radiance, albedo, metallic, roughness,
                            vec2f(1));
}

// Match rect_lighting.glsl's 4x4 Gauss-Legendre area integration.
fn rectLighting(
    n: vec3f,
    v: vec3f,
    position: vec3f,
    albedo: vec3f,
    metallic: f32,
    roughness: f32
) -> vec3f {
    let nodes = array<f32, 4>(-.861136312, -.339981044, .339981044, .861136312);
    let weights = array<f32, 4>(.347854845, .652145155, .652145155, .347854845);
    var result = vec3f(0);
    for (var i = 0; i < min(lights.counts.z, 16); i++) {
        let ex = lightInView(lights.rectEdgeX[i].xyz, 0.0);
        let ey = lightInView(lights.rectEdgeY[i].xyz, 0.0);
        let areaNormal = cross(ey, ex) * lights.rectCenter[i].w;
        let area = length(areaNormal);
        if (area < 1e-10 || dot(lights.rectRadiance[i].rgb, vec3f(1)) <= 0.0) {
            continue;
        }
        let normal = areaNormal / area;
        if (dot(normal, position - lightInView(lights.rectCenter[i].xyz, 1.0)) <= 0.0) {
            continue;
        }
        for (var x = 0; x < 4; x++) {
            for (var y = 0; y < 4; y++) {
                let d = lightInView(lights.rectCenter[i].xyz, 1.0) +
                        .5 * (ex * nodes[x] + ey * nodes[y]) - position;
                let distanceSquared = max(dot(d, d), 1e-8);
                let l = d * inverseSqrt(distanceSquared);
                if (dot(n, l) <= 0.0) {
                    continue;
                }
                let solidAngle = area * .25 * weights[x] * weights[y] *
                                 max(dot(normal, -l), 0.0) / distanceSquared;
                result += evaluateWeighted(
                    n, v, l, lights.rectRadiance[i].rgb * solidAngle, albedo,
                    metallic, roughness,
                    vec2f(lights.rectEdgeX[i].w, lights.rectEdgeY[i].w));
            }
        }
    }
    return result;
}

fn directLighting(
    input: Vertex,
    n: vec3f,
    albedo: vec3f,
    metallic: f32,
    roughness: f32,
    shadowValue: f32
) -> vec3f {
    let v = normalize(-input.viewPosition);
    var direct = (1.0 - shadowValue) *
                 evaluate(n, v, normalize(lightInView(lights.direction.xyz, 0.0)),
                          lights.color.rgb, albedo, metallic, roughness);
    for (var i = 0; i < min(lights.counts.x, 4); i++) {
        let d = lightInView(lights.pointPositionRange[i].xyz, 1.0) - input.viewPosition;
        let len = length(d);
        direct += evaluate(n, v, d / max(len, .0001),
                           lights.pointColor[i].rgb *
                               attenuation(len, lights.pointPositionRange[i].w),
                           albedo, metallic, roughness);
    }
    for (var i = 0; i < min(lights.counts.y, 2); i++) {
        let d = lightInView(lights.spotPositionRange[i].xyz, 1.0) - input.viewPosition;
        let len = length(d);
        let l = d / max(len, .0001);
        let cone = smoothstep(
            lights.spotColorOuter[i].w, lights.spotDirectionInner[i].w,
            dot(-l, normalize(lightInView(lights.spotDirectionInner[i].xyz, 0.0))));
        direct += evaluate(n, v, l,
                           lights.spotColorOuter[i].rgb * cone *
                               attenuation(len, lights.spotPositionRange[i].w),
                           albedo, metallic, roughness);
    }
    return direct +
           rectLighting(n, v, input.viewPosition, albedo, metallic, roughness);
}
