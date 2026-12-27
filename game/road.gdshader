// Track surface on top of main.gd's vertex colours: asphalt grain and bumps, gravel grain, and a wet road
// that turns into a mirror in the puddles when wet > 0. The mesh has no UVs, so textures use world position.
shader_type spatial;
render_mode cull_disabled;

uniform sampler2D grain : repeat_enable, filter_linear_mipmap;
uniform float wet : hint_range(0.0, 1.0) = 0.0;
varying vec3 wp;

void vertex() {
	wp = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}

void fragment() {
	vec3 c = pow(COLOR.rgb, vec3(2.2));   // main.gd's colours are sRGB
	float sat = max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
	float road = step(sat, 0.02) * step(c.g, 0.08);          // dark grey = asphalt
	float gravel = step(0.1, sat) * step(c.b, 0.25) * step(c.r, 0.4);
	float fine = texture(grain, wp.xz * 1.7).r;
	float mid = texture(grain, wp.xz * 0.11).r;
	float puddle = smoothstep(0.63, 0.7, texture(grain, wp.xz * 0.013).r);
	ALBEDO = c * mix(1.0, mix(0.75, 1.25, fine) * mix(0.9, 1.1, mid), road + gravel);
	float r = mix(0.6, 0.88, max(road, gravel));
	float w = wet * (1.0 - gravel);
	ROUGHNESS = mix(r, mix(0.02, 0.0, puddle), w);   // wet asphalt is nearly a mirror, puddles fully
	ALBEDO *= mix(1.0, mix(0.35, 0.15, puddle), w);   // dark base so the reflection shows
	// bumps from the grain's slope, only on flat ground (not the barrier faces)
	vec3 n = (INV_VIEW_MATRIX * vec4(NORMAL, 0.0)).xyz;
	if (n.y > 0.9) {
		float e = 0.01;
		float dx = texture(grain, (wp.xz + vec2(e, 0.0)) * 1.7).r - fine;
		float dz = texture(grain, (wp.xz + vec2(0.0, e)) * 1.7).r - fine;
		float k = (road * 0.8 + gravel * 2.0) * (1.0 - w * mix(0.7, 1.0, puddle));
		NORMAL = normalize((VIEW_MATRIX * vec4(normalize(vec3(-dx * k, e * 40.0, -dz * k)), 0.0)).xyz);
	}
}
