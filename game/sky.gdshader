// Sky with clouds. steps > 0 = volumetric cumulus raymarched through a slab 1500-2800 m up (drawn at quarter
// resolution): flat bases, billowing tops, self-shadowing, a silver lining towards the sun and a bluish ambient.
// steps = 0 = one flat noise layer for weak machines. cover and dark go up with rain.
shader_type sky;
render_mode use_quarter_res_pass;

uniform sampler3D noise : repeat_enable, filter_linear;     // smooth fbm: where clouds are
uniform sampler3D detail : repeat_enable, filter_linear;    // cellular: the billows that eat into their edges
uniform int steps = 24;
uniform float cover : hint_range(0.0, 1.0) = 0.45;
uniform float dark : hint_range(0.0, 1.0) = 0.0;
uniform vec3 zenith : source_color = vec3(0.22, 0.42, 0.78);
uniform vec3 horizon : source_color = vec3(0.68, 0.8, 0.93);

const float BASE = 1500.0;
const float TOP = 2800.0;

float dens(vec3 p, bool fine) {
	float h = clamp((p.y - BASE) / (TOP - BASE), 0.0, 1.0);
	float shape = smoothstep(0.0, 0.08, h) * smoothstep(1.0, 0.35, h);   // flat bottom, rounded top
	float d = texture(noise, p * 0.00018).r * shape - (1.0 - cover);
	if (fine && d > 0.0) d -= (1.0 - texture(detail, p * 0.0012).r) * 0.25 * (1.0 - h * 0.5);
	return clamp(d * 4.0, 0.0, 1.0);
}

// premultiplied cloud colour and opacity along dir
vec4 clouds(vec3 dir, vec3 sun, vec3 sun_col, int n) {
	if (dir.y < 0.01) return vec4(0.0);
	float t0 = BASE / dir.y;
	float t1 = min(TOP / dir.y, t0 + 6000.0);
	vec3 amb_top = mix(vec3(0.62, 0.72, 0.9), vec3(0.5, 0.52, 0.56), dark);
	vec3 amb_low = mix(vec3(0.38, 0.42, 0.5), vec3(0.22, 0.23, 0.26), dark);
	vec3 lit = sun_col * (1.0 - dark * 0.8);
	float fade = smoothstep(0.01, 0.15, dir.y);
	if (n == 0) {
		float d = dens(dir * t0 + vec3(0.0, 400.0, 0.0), false);
		return vec4(mix(lit + amb_top * 0.3, amb_low, d) * d, d) * fade;
	}
	float mu = dot(dir, sun);
	float g = 0.6;   // Henyey-Greenstein forward scattering: the bright rim when clouds are near the sun
	float phase = mix(1.0, (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * mu, 1.5), 0.5);
	float dt = (t1 - t0) / float(n);
	float trans = 1.0;
	vec3 col = vec3(0.0);
	int light_steps = n > 16 ? 3 : 1;
	for (int i = 0; i < n; i++) {
		vec3 p = dir * (t0 + dt * (float(i) + 0.5));
		float d = dens(p, true);
		if (d > 0.01) {
			float od = 0.0;   // how much cloud lies between here and the sun
			for (int j = 1; j <= light_steps; j++) od += dens(p + sun * 120.0 * float(j * j), false);
			float sunlight = exp(-od * 2.5 / float(light_steps)) * (1.0 - exp(-d * 4.0));   // Beer-powder
			float h = clamp((p.y - BASE) / (TOP - BASE), 0.0, 1.0);
			vec3 c = lit * sunlight * phase * 1.6 + mix(amb_low, amb_top, h);
			float a = 1.0 - exp(-d * dt * 0.006);
			col += trans * a * c;
			trans *= 1.0 - a;
			if (trans < 0.02) break;
		}
	}
	return vec4(col, 1.0 - trans) * fade;
}

void sky() {
	vec3 d = EYEDIR;
	vec3 sun_col = LIGHT0_COLOR * min(LIGHT0_ENERGY, 1.5);
	if (AT_QUARTER_RES_PASS) {
		vec4 c = clouds(d, LIGHT0_DIRECTION, sun_col, steps);
		COLOR = c.rgb;
		ALPHA = c.a;
	} else {
		vec3 base = mix(horizon, zenith, sqrt(max(d.y, 0.0)));
		base = mix(base, vec3(0.5, 0.53, 0.57), dark * 0.85);
		float s = max(dot(d, LIGHT0_DIRECTION), 0.0);
		base += LIGHT0_COLOR * (pow(s, 3000.0) * 30.0 + pow(s, 12.0) * 0.3) * (1.0 - dark);
		vec4 c = AT_CUBEMAP_PASS ? clouds(d, LIGHT0_DIRECTION, sun_col, min(steps, 6)) : QUARTER_RES_COLOR;
		COLOR = base * (1.0 - c.a) + c.rgb;
	}
}
