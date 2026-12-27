extends Node3D
## Everything that is only looks: sky and clouds, sunlight, global illumination, the wet mirror road, trackside
## objects drawn with instancing, and the car paint. main.gd calls build(t) with the track message; the rest reads
## main's `cur`, `cars` and `track`. F2 / D-pad left-right = Low / Medium / High, F3 / D-pad up-down = render resolution,
## F4 / left stick click = 60 or 30 fps cap (all saved; Low and 60 by default). Godot -- --gfx=low also sets the preset.
## Low is for integrated graphics (Intel Iris Xe class): flat clouds, sky light only, no screen-space effects or bloom,
## 77% render scale with FSR. Medium adds volumetric clouds, SSAO, bloom and wet-road reflections. Tree crowns cast
## shadows on High only. High adds SDFGI
## (real-time global illumination), volumetric fog, 4 shadow splits and more trees further away.

const NAMES := ["Low", "Medium", "High"]
const SPONSORS := [Color(0.9, 0.1, 0.1), Color(0.05, 0.25, 0.7), Color(0.95, 0.75, 0.05), Color(0.1, 0.1, 0.1),
		Color(0.0, 0.55, 0.35), Color(0.95, 0.45, 0.05), Color(0.95, 0.95, 0.95)]

var quality := 0     # Low by default: it keeps laptops cool
var fps := 60        # frame cap, 60 or 30 (F4 / left stick click); fewer frames = less heat
var res_scale := 0.0   # 3D render resolution; 0 = the preset's default
const SCALES := [0.5, 0.6, 0.7, 0.77, 0.85, 1.0]
var main: Node3D
var env: Environment
var sun: DirectionalLight3D
var road := ShaderMaterial.new()
var sky := ShaderMaterial.new()
var wet := -1.0
var t := {}
var props := Node3D.new()
var grain := NoiseTexture2D.new()


func _ready() -> void:
	main = get_parent()
	await main.ready   # main makes the environment, sun and grass in its own _ready, after ours
	var cfg := ConfigFile.new()
	cfg.load("user://graphics.cfg")
	if cfg.get_value("gfx", "v", 1) >= 2:   # settings saved before Low became the default are dropped once
		quality = cfg.get_value("gfx", "quality", 0)
		res_scale = cfg.get_value("gfx", "scale", 0.0)
		fps = cfg.get_value("gfx", "fps", 60)
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--gfx="):
			quality = maxi(0, NAMES.find(a.substr(6).capitalize()))
	grain.noise = FastNoiseLite.new()
	grain.noise.frequency = 0.08
	grain.seamless = true
	road.shader = load("res://road.gdshader")
	road.set_shader_parameter("grain", grain)
	var clouds := NoiseTexture3D.new()
	clouds.width = 64
	clouds.height = 64
	clouds.depth = 64
	clouds.seamless = true
	clouds.noise = FastNoiseLite.new()
	clouds.noise.frequency = 0.04
	clouds.noise.fractal_octaves = 4
	sky.shader = load("res://sky.gdshader")
	sky.set_shader_parameter("noise", clouds)
	var billows := NoiseTexture3D.new()
	billows.width = 64
	billows.height = 64
	billows.depth = 64
	billows.seamless = true
	billows.noise = FastNoiseLite.new()
	billows.noise.noise_type = FastNoiseLite.TYPE_CELLULAR
	billows.noise.frequency = 0.08
	billows.noise.cellular_return_type = FastNoiseLite.RETURN_DISTANCE
	billows.invert = true
	sky.set_shader_parameter("detail", billows)
	for c in main.get_children():
		if c is WorldEnvironment:
			env = c.environment
		elif c is DirectionalLight3D:
			sun = c
		elif c is MeshInstance3D and c.mesh is PlaneMesh:
			c.material_override = grass()
	env.sky.sky_material = sky
	env.tonemap_mode = Environment.TONE_MAPPER_AGX
	env.ambient_light_sky_contribution = 1.0
	env.fog_enabled = true
	env.fog_light_color = Color(0.68, 0.76, 0.86)
	env.fog_aerial_perspective = 0.6
	env.fog_sky_affect = 0.0
	env.ssr_fade_in = 0.05
	env.sdfgi_use_occlusion = true
	env.sdfgi_min_cell_size = 0.4
	env.volumetric_fog_density = 0.0015
	env.volumetric_fog_length = 300
	env.volumetric_fog_sky_affect = 0.0
	sun.rotation = Vector3(-0.6, 0.9, 0)   # afternoon sun, long shadows
	sun.light_color = Color(1.0, 0.95, 0.86)
	add_child(props)
	apply()


func _unhandled_input(e: InputEvent) -> void:
	# graphics: F2 or D-pad left/right = Low/Medium/High; F3 or D-pad up/down = render resolution
	if not e.is_pressed() or e.is_echo():
		return
	var k: int = e.keycode if e is InputEventKey else -1
	var j: int = e.button_index if e is InputEventJoypadButton else -1
	var res := SCALES.find(render_scale())
	if k == KEY_F2:
		quality = (quality + 1) % 3
	elif j == JOY_BUTTON_DPAD_LEFT or j == JOY_BUTTON_DPAD_RIGHT:
		quality = clampi(quality + (1 if j == JOY_BUTTON_DPAD_RIGHT else -1), 0, 2)
	elif k == KEY_F3:
		res_scale = SCALES[(res + 1) % SCALES.size()]
	elif j == JOY_BUTTON_DPAD_UP or j == JOY_BUTTON_DPAD_DOWN:
		res_scale = SCALES[clampi(res + (1 if j == JOY_BUTTON_DPAD_UP else -1), 0, SCALES.size() - 1)]
	elif k == KEY_F4 or j == JOY_BUTTON_LEFT_STICK:
		fps = 90 - fps
	else:
		return
	var cfg := ConfigFile.new()
	cfg.set_value("gfx", "quality", quality)
	cfg.set_value("gfx", "scale", res_scale)
	cfg.set_value("gfx", "fps", fps)
	cfg.set_value("gfx", "v", 2)
	cfg.save("user://graphics.cfg")
	apply()
	var size := get_viewport().get_visible_rect().size * render_scale()
	popup("GRAPHICS  %s\nRESOLUTION  %d%%   (%dx%d)\nFRAME CAP  %d FPS\n\nD-pad  ←/→ quality   ↑/↓ resolution\nleft stick click  frame cap" % [NAMES[quality].to_upper(), render_scale() * 100, size.x, size.y, fps])


var pop: PanelContainer
var pop_tween: Tween


func popup(text: String) -> void:
	"""A panel in the middle of the screen that fades out by itself; the game keeps running."""
	if not pop:
		var layer := CanvasLayer.new()
		layer.layer = 10
		add_child(layer)
		pop = PanelContainer.new()
		var box := StyleBoxFlat.new()
		box.bg_color = Color(0.05, 0.06, 0.08, 0.85)
		box.border_color = Color(0.95, 0.35, 0.03)
		box.set_border_width_all(3)
		box.set_corner_radius_all(10)
		box.set_content_margin_all(24)
		pop.add_theme_stylebox_override("panel", box)
		var label := Label.new()
		label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		label.add_theme_font_size_override("font_size", 34)
		pop.add_child(label)
		pop.set_anchors_preset(Control.PRESET_CENTER)
		pop.grow_horizontal = Control.GROW_DIRECTION_BOTH
		pop.grow_vertical = Control.GROW_DIRECTION_BOTH
		layer.add_child(pop)
	pop.get_child(0).text = text
	pop.modulate.a = 1.0
	if pop_tween:
		pop_tween.kill()
	pop_tween = create_tween()
	pop_tween.tween_interval(2.0)
	pop_tween.tween_property(pop, "modulate:a", 0.0, 0.6)


func render_scale() -> float:
	"""The chosen 3D render resolution, or the preset's own: 77% on Low, full on Medium and High."""
	return res_scale if res_scale > 0 else (0.77 if quality == 0 else 1.0)


func apply() -> void:
	var q := quality
	Engine.max_fps = fps
	sky.set_shader_parameter("steps", [0, 12, 28][q])
	env.ssao_enabled = q >= 1
	env.ssil_enabled = false   # screen-space bounce light cost Medium a lot for a faint look; High has SDFGI
	env.sdfgi_enabled = q == 2
	env.ssr_enabled = q == 2   # real reflections in the wet road (Medium turns them on only in the rain); Low reflects only the sky
	env.ssr_max_steps = [16, 48, 96][q]
	env.glow_enabled = q >= 1   # bloom: bright sun, sparks and wet highlights bleed light
	env.glow_intensity = 0.8
	env.glow_bloom = [0.0, 0.04, 0.08][q]
	env.glow_hdr_threshold = 1.0
	env.volumetric_fog_enabled = q == 2
	sun.shadow_enabled = true
	sun.directional_shadow_max_distance = [150.0, 300.0, 600.0][q]
	sun.light_angular_distance = [0.0, 0.5, 0.8][q]   # sun size: soft shadow edges that blur with distance (PCSS)
	RenderingServer.directional_soft_shadow_filter_set_quality([RenderingServer.SHADOW_QUALITY_SOFT_LOW,
			RenderingServer.SHADOW_QUALITY_SOFT_MEDIUM, RenderingServer.SHADOW_QUALITY_SOFT_HIGH][q])
	sun.directional_shadow_mode = [DirectionalLight3D.SHADOW_PARALLEL_2_SPLITS, DirectionalLight3D.SHADOW_PARALLEL_2_SPLITS,
			DirectionalLight3D.SHADOW_PARALLEL_4_SPLITS][q]
	RenderingServer.directional_shadow_atlas_set_size([2048, 4096, 4096][q], true)
	var vp := get_viewport()
	vp.msaa_3d = [Viewport.MSAA_DISABLED, Viewport.MSAA_2X, Viewport.MSAA_4X][q]
	vp.screen_space_aa = Viewport.SCREEN_SPACE_AA_FXAA if q == 0 else Viewport.SCREEN_SPACE_AA_DISABLED
	vp.scaling_3d_scale = render_scale()   # the HUD stays sharp; only the 3D view is drawn smaller and upscaled
	vp.scaling_3d_mode = Viewport.SCALING_3D_MODE_FSR if render_scale() < 1 else Viewport.SCALING_3D_MODE_BILINEAR
	wet = -1.0   # re-apply the weather
	if not t.is_empty():
		build_props()


func _process(dt: float) -> void:
	if main.cur.is_empty():
		return
	var target := clampf(main.cur.get("rain", 0.0) / 3.0, 0.0, 1.0)   # 3 mm/h and up = fully wet
	if wet != target:
		wet = target if wet < 0 else move_toward(wet, target, dt * 0.2)
		road.set_shader_parameter("wet", wet)
		sky.set_shader_parameter("cover", lerpf(0.42, 0.9, wet))
		sky.set_shader_parameter("dark", wet)
		sun.light_energy = lerpf(1.4, 0.3, wet)
		env.fog_density = lerpf(0.0003, 0.003, wet)
		env.fog_light_color = Color(0.68, 0.76, 0.86).lerp(Color(0.5, 0.52, 0.55), wet)
		env.ssr_enabled = quality == 2 or (quality == 1 and wet > 0.1)   # a dry road is too rough to mirror anything
	particles(dt)


# ---------- particles: spray, gravel dust, lock-up smoke, sparks, rain ----------

var fx := {}         # car -> its emitters
var rain_fx: GPUParticles3D
var spark_t := 0.0
var last_dmg := 0.0


func particles(dt: float) -> void:
	if not rain_fx:
		rain_fx = emitter(self, Vector3.ZERO, 3000, 0.8, Color(0.8, 0.85, 0.9, 0.6), Vector2(1, 1), Vector2(22, 26),
				Vector3.DOWN, 3, Vector3.ZERO, Vector2(0.03, 0.9))
		rain_fx.process_material.emission_shape = ParticleProcessMaterial.EMISSION_SHAPE_BOX
		rain_fx.process_material.emission_box_extents = Vector3(25, 0.5, 25)
		rain_fx.visibility_aabb = AABB(Vector3(-30, -30, -30), Vector3(60, 40, 60))
	rain_fx.emitting = wet > 0.1
	rain_fx.amount_ratio = wet
	rain_fx.global_position = main.cam.global_position + main.cam.global_basis.z * -12 + Vector3.UP * 14
	var cur: Dictionary = main.cur
	for i in main.cars.size():
		var car: Node3D = main.cars[i]
		if not fx.has(car):
			fx[car] = {"last": car.position, "v": 0.0,
				# [position on the car (x forward), amount, life, colour, size, speed, direction, spread, gravity]
				"spray": emitter(car, Vector3(-2.7, 0.4, 0), 400, 1.6, Color(0.85, 0.87, 0.9, 0.3), Vector2(1.5, 4), Vector2(3, 8),
						Vector3(-1, 0.4, 0), 35, Vector3(0, 0.4, 0)),
				"dust": emitter(car, Vector3(-1.75, 0.2, 0), 80, 1.8, Color(0.72, 0.62, 0.46, 0.5), Vector2(1, 3), Vector2(2, 5),
						Vector3(-1, 0.6, 0), 40, Vector3(0, -0.5, 0)),
				"smoke": emitter(car, Vector3(1.75, 0.2, 0), 60, 1.2, Color(0.9, 0.9, 0.9, 0.45), Vector2(0.6, 1.6), Vector2(1, 3),
						Vector3(-1, 0.4, 0), 30, Vector3(0, 0.3, 0)),
				"sparks": emitter(car, Vector3(-0.5, 0.05, 0), 60, 0.35, Color(6, 2.6, 0.8), Vector2(1, 1), Vector2(6, 14),
						Vector3(-1, 0.25, 0), 20, Vector3(0, -9, 0), Vector2(0.03, 0.03))}
		var f: Dictionary = fx[car]
		f.v = lerpf(f.v, car.position.distance_to(f.last) / maxf(dt, 0.001), 0.2)   # m/s from how far the car moved
		f.last = car.position
		f.spray.emitting = wet > 0.2 and f.v > 15
		f.spray.amount_ratio = clampf(f.v / 50, 0.2, 1) * wet
		if i == 0:   # the dashboard data is only sent for your car
			f.dust.emitting = cur.get("off", false) and f.v > 3
			f.smoke.emitting = cur.get("brk", 0.0) > 0.85 and cur.kmh > 60 and wet < 0.5   # locking up
			spark_t -= dt
			if cur.get("dmg", 0.0) > last_dmg or (cur.kmh > 280 and randf() < 0.4 * dt):   # a hit, or the plank scraping at top speed
				spark_t = 0.25
			last_dmg = cur.get("dmg", 0.0)
			f.sparks.emitting = spark_t > 0


func emitter(parent: Node3D, pos: Vector3, amount: int, life: float, col: Color, size: Vector2, speed: Vector2, dir: Vector3,
		spread: float, gravity: Vector3, quad := Vector2.ZERO) -> GPUParticles3D:
	"""Soft round puffs that grow and fade, or (quad set) small unlit streaks such as sparks and raindrops."""
	var p := GPUParticles3D.new()
	p.amount = maxi(4, int(amount * [0.3, 0.6, 1.0][quality]))
	p.lifetime = life
	p.local_coords = false   # left behind in the world, so they trail
	p.emitting = false
	p.position = pos
	var pm := ParticleProcessMaterial.new()
	pm.direction = dir
	pm.spread = spread
	pm.initial_velocity_min = speed.x
	pm.initial_velocity_max = speed.y
	pm.gravity = gravity
	pm.scale_min = size.x
	pm.scale_max = size.y
	pm.color = col
	var fade := Gradient.new()
	fade.set_color(0, Color.WHITE)
	fade.set_color(1, Color(1, 1, 1, 0))
	pm.color_ramp = GradientTexture1D.new()
	pm.color_ramp.gradient = fade
	p.process_material = pm
	var m := StandardMaterial3D.new()
	m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	m.vertex_color_use_as_albedo = true
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	var mesh := QuadMesh.new()
	if quad == Vector2.ZERO:
		pm.damping_min = 2
		pm.damping_max = 4
		var grow := Curve.new()
		grow.add_point(Vector2(0, 0.3))
		grow.add_point(Vector2(1, 1))
		pm.scale_curve = CurveTexture.new()
		pm.scale_curve.curve = grow
		var puff := GradientTexture2D.new()
		puff.fill = GradientTexture2D.FILL_RADIAL
		puff.fill_from = Vector2(0.5, 0.5)
		puff.fill_to = Vector2(0.5, 0)
		puff.gradient = Gradient.new()
		puff.gradient.set_color(0, Color.WHITE)
		puff.gradient.set_color(1, Color(1, 1, 1, 0))
		m.albedo_texture = puff
		m.shading_mode = BaseMaterial3D.SHADING_MODE_PER_VERTEX   # smoke takes the light, cheaply
		m.billboard_mode = BaseMaterial3D.BILLBOARD_PARTICLES
	else:
		mesh.size = quad
		m.billboard_mode = BaseMaterial3D.BILLBOARD_FIXED_Y if quad.y > quad.x else BaseMaterial3D.BILLBOARD_PARTICLES
	mesh.material = m
	p.draw_pass_1 = mesh
	p.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	parent.add_child(p)
	return p


func _physics_process(_dt: float) -> void:
	# car paint: clear coat on paint and carbon; cars after yours get the colours main.gd uses on the map
	for i in main.cars.size():
		var car: Node3D = main.cars[i]
		if car.has_meta("paint"):
			continue
		car.set_meta("paint", true)
		for m: MeshInstance3D in car.find_children("*", "MeshInstance3D", true, false):
			for s in m.mesh.get_surface_count():
				var mat := m.mesh.surface_get_material(s) as BaseMaterial3D
				if mat and mat.resource_name in ["paint", "carbon", "helmet", "accent"]:
					mat = mat.duplicate()
					mat.clearcoat_enabled = true
					mat.clearcoat_roughness = 0.3 if mat.resource_name == "carbon" else 0.06
					if mat.resource_name == "paint" and i > 0:
						mat.albedo_color = main.CAR_COLORS[i % main.CAR_COLORS.size()] * 0.7
					m.set_surface_override_material(s, mat)


# ---------- materials ----------

func grass() -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	var col := NoiseTexture2D.new()
	col.noise = FastNoiseLite.new()
	col.seamless = true
	col.color_ramp = Gradient.new()
	col.color_ramp.set_color(0, Color(0.12, 0.27, 0.1))
	col.color_ramp.set_color(1, Color(0.24, 0.42, 0.16))
	var bump := NoiseTexture2D.new()
	bump.noise = col.noise
	bump.seamless = true
	bump.as_normal_map = true
	m.albedo_texture = col
	m.normal_enabled = true
	m.normal_texture = bump
	m.roughness = 0.95
	m.uv1_scale = Vector3(3000, 3000, 1)
	return m


func mat(col: Color, tex: Texture2D = null, rough := 0.8) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_color = col
	m.albedo_texture = tex
	m.roughness = rough
	m.vertex_color_use_as_albedo = true   # instance colours from the MultiMesh
	return m


func pixels(w: int, h: int, paint: Callable) -> ImageTexture:
	var img := Image.create(w, h, true, Image.FORMAT_RGBA8)
	for y in h:
		for x in w:
			img.set_pixel(x, y, paint.call(x, y))
	img.generate_mipmaps()
	return ImageTexture.create_from_image(img)


# ---------- trackside, all instanced ----------

func multi(mesh: Mesh, xforms: Array, cols: Array, far: float, shadow := true) -> void:
	"""One MultiMeshInstance3D per 250 m chunk, so far chunks are culled and dropped by distance."""
	var chunks := {}
	for k in xforms.size():
		var key := Vector2i(floori(xforms[k].origin.x / 250), floori(xforms[k].origin.z / 250))
		if not chunks.has(key):
			chunks[key] = []
		chunks[key].append(k)
	for key: Vector2i in chunks:
		var mm := MultiMesh.new()
		mm.transform_format = MultiMesh.TRANSFORM_3D
		mm.use_colors = true
		mm.mesh = mesh
		mm.instance_count = chunks[key].size()
		var mid := Vector3(key.x * 250 + 125, 0, key.y * 250 + 125)
		for j in mm.instance_count:
			var k: int = chunks[key][j]
			mm.set_instance_transform(j, Transform3D(xforms[k].basis, xforms[k].origin - mid))
			mm.set_instance_color(j, cols[k])
		var mi := MultiMeshInstance3D.new()
		mi.multimesh = mm
		mi.position = mid
		mi.visibility_range_end = far
		mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON if shadow else GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		props.add_child(mi)


func build(msg: Dictionary) -> void:
	t = msg
	main.track.material_override = road
	build_props()


func build_props() -> void:
	for c in props.get_children():
		c.queue_free()
	var q := quality
	var n: int = t.x.size()
	var rng := RandomNumberGenerator.new()
	rng.seed = 7
	var c: Array[Vector2] = []
	var nrm: Array[Vector2] = []   # unit vector to the left of the direction of travel
	for i in n:
		c.append(Vector2(t.x[i], t.y[i]))
	for i in n:
		var d := (c[(i + 1) % n] - c[(i - 1 + n) % n]).normalized()
		nrm.append(Vector2(-d.y, d.x))
	var edge := func(i: int, side: int) -> float: return (t.wl[i] if side > 0 else t.wr[i]) + t.wall
	var to3 := func(p: Vector2, h := 0.0) -> Vector3: return Vector3(p.x, h, -p.y)
	# ground near any part of the track, so nothing is placed on the road of another straight
	var busy := {}
	for i in range(0, n, 2):
		var r: float = maxf(t.wl[i], t.wr[i]) + t.wall + 4
		for o in range(-int(r), int(r) + 1, 4):
			var p: Vector2 = c[i] + nrm[i] * o
			busy[Vector2i(floori(p.x / 8), floori(p.y / 8))] = true
	var free := func(p: Vector2) -> bool: return not busy.has(Vector2i(floori(p.x / 8), floori(p.y / 8)))
	# a frame facing the track: x along it, z away from it, y up
	var face := func(i: int, side: int, off: float, h := 0.0) -> Transform3D:
		var away: Vector3 = to3.call(nrm[i] * side)
		return Transform3D(Basis(Vector3.UP.cross(away), Vector3.UP, away), to3.call(c[i] + nrm[i] * side * off, h))

	# trees: Monza is a park, so a thick wood behind the fences
	var trunks := []
	var greens := []
	for i in range(0, n, 3):
		for side in [1, -1]:
			for k in 3:
				if rng.randf() > [0.3, 0.65, 1.0][q]:
					continue
				var p: Vector2 = c[i] + nrm[i] * side * (edge.call(i, side) + 14 + rng.randf() * 25 + k * 25)
				p += Vector2(rng.randf_range(-3, 3), rng.randf_range(-3, 3))
				if free.call(p):
					var s := rng.randf_range(0.7, 1.5)
					trunks.append(Transform3D(Basis.from_scale(Vector3(s, s, s)).rotated(Vector3.UP, rng.randf() * TAU), to3.call(p)))
					greens.append(Color(0.2, 0.45, 0.15).lerp(Color(0.4, 0.55, 0.15), rng.randf()) * rng.randf_range(0.7, 1.1))
	var trunk := CylinderMesh.new()
	trunk.top_radius = 0.12
	trunk.bottom_radius = 0.3
	trunk.height = 7
	trunk.radial_segments = 6
	trunk.material = mat(Color(0.3, 0.24, 0.18), null, 0.95)
	var far: float = [300.0, 700.0, 1500.0][q]
	multi(trunk, trunks.map(func(x): return Transform3D(x.basis, x.origin + x.basis.y * 3.5)), greens.map(func(_g): return Color.WHITE), far * 0.5)
	# crowns made of leaf cards (the usual game-tree trick); every third tree is a tall poplar
	var leaf := leaf_material(rng)
	var round_crown := crown_mesh(rng, Vector3(3.6, 3.2, 3.6), [60, 90, 130][q], 3.0, leaf)
	var poplar := crown_mesh(rng, Vector3(1.7, 5.5, 1.7), [40, 60, 90][q], 2.4, leaf)
	var pick := func(arr: Array, want: bool) -> Array: return range(arr.size()).filter(func(k): return (k % 3 == 0) == want).map(func(k): return arr[k])
	# leafy crown shadows were the biggest single cost on Low and Medium (about 100k extra shadow triangles a frame)
	multi(round_crown, pick.call(trunks, false).map(func(x): return Transform3D(x.basis, x.origin + x.basis.y * 7.5)), pick.call(greens, false), far, q == 2)
	multi(poplar, pick.call(trunks, true).map(func(x): return Transform3D(x.basis, x.origin + x.basis.y * 8.5)), pick.call(greens, true).map(func(g): return g * 0.8), far, q == 2)

	# catch fence: posts every 6 m (instanced) and one see-through mesh strip each side
	var posts := []
	var fence := SurfaceTool.new()
	fence.begin(Mesh.PRIMITIVE_TRIANGLES)
	for side in [1, -1]:
		var dist := 0.0
		for i in range(0, n, 3):
			var j := (i + 3) % n
			var a: Vector3 = to3.call(c[i] + nrm[i] * side * (edge.call(i, side) + 1.5))
			var b: Vector3 = to3.call(c[j] + nrm[j] * side * (edge.call(j, side) + 1.5))
			var u := dist / 2.0
			dist += a.distance_to(b)
			var w := dist / 2.0
			for v in [[a, u, 1.0], [b, w, 1.0], [b + Vector3.UP * 4, w, 0.0], [a, u, 1.0], [b + Vector3.UP * 4, w, 0.0], [a + Vector3.UP * 4, u, 0.0]]:
				fence.set_uv(Vector2(v[1], v[2] * 4))
				fence.set_normal(Vector3.UP)
				fence.add_vertex(v[0])
			posts.append(Transform3D(Basis(), a + Vector3.UP * 2))
	var mesh_tex := pixels(16, 16, func(x, y): return Color(0.75, 0.75, 0.75) if x == 0 or y == 0 else Color(0, 0, 0, 0))
	var fm := StandardMaterial3D.new()
	fm.albedo_texture = mesh_tex
	fm.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR
	fm.cull_mode = BaseMaterial3D.CULL_DISABLED
	fm.metallic = 0.8
	fm.roughness = 0.4
	fence.set_material(fm)
	var fmi := MeshInstance3D.new()
	fmi.mesh = fence.commit()
	fmi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON if q == 2 else GeometryInstance3D.SHADOW_CASTING_SETTING_OFF   # mesh pattern on the ground
	props.add_child(fmi)
	var post := CylinderMesh.new()
	post.top_radius = 0.05
	post.bottom_radius = 0.05
	post.height = 4
	post.radial_segments = 5
	post.material = mat(Color(0.55, 0.55, 0.58), null, 0.4)
	multi(post, posts, posts.map(func(_p): return Color.WHITE), far * 0.4, q > 0)

	# sponsor boards on the barriers along the straights (made-up brands: colour blocks only)
	var boards := []
	var bcols := []
	for side in [1, -1]:
		for i in range(0, n, 3):
			if t.pace[i] == 0 and t.pace[(i + 3) % n] == 0:
				boards.append(face.call(i, side, edge.call(i, side) - 0.07, 0.5))   # wrapped on the barrier face
				bcols.append(SPONSORS[(i / 30 + (side + 1)) % SPONSORS.size()])
	var board := BoxMesh.new()
	board.size = Vector3(6.1, 0.98, 0.1)
	board.material = mat(Color.WHITE, pixels(64, 16, func(x, y): return Color.WHITE if (y < 3 or y > 12 or (x > 8 and x < 20)) else Color(0.85, 0.85, 0.85)), 0.5)
	multi(board, boards, bcols, far * 0.6, q > 0)

	# grandstands: along the main straight and on the outside of every big braking zone
	var stands := []
	for i in range(n - 160, n + 40, 22):
		stands.append([i % n, -1])
	for i in n:
		if t.pace[i] == 2 and t.pace[(i - 1 + n) % n] != 2:
			var turn := nrm[i].dot(c[(i + 60) % n] - c[i])   # > 0 = the corner goes left
			stands.append([(i + 25) % n, -1 if turn > 0 else 1])
	var sx := []
	for st in stands:
		var off: float = edge.call(st[0], st[1]) + 6
		var p: Vector2 = c[st[0]] + nrm[st[0]] * st[1] * (off + 6)
		if free.call(p) and free.call(c[st[0]] + nrm[st[0]] * st[1] * (off + 2)):
			sx.append(face.call(st[0], st[1], off))
	multi(stand_mesh(rng), sx, sx.map(func(_s): return Color.WHITE), 2500.0)

	# braking boards: 150, 100 and 50 m before each braking point, on the outside
	for i in n:
		if t.pace[i] == 2 and t.pace[(i - 1 + n) % n] != 2:
			var b := i + 10   # the guide shows braking 20 m early; boards count to the real point
			var turn := nrm[i].dot(c[(i + 60) % n] - c[i])
			var side := -1 if turn > 0 else 1
			for d in [150, 100, 50]:
				var k: int = (b - d / 2 + n) % n
				var label := Label3D.new()
				label.text = str(d)
				label.font_size = 160
				label.outline_size = 0
				label.shaded = true
				label.modulate = Color.BLACK
				label.pixel_size = 0.005
				label.transform = face.call(k, side, edge.call(k, side) - 0.6, 1.6)
				label.rotate_object_local(Vector3.UP, PI / 2)   # face the oncoming cars
				var plate := MeshInstance3D.new()
				plate.mesh = BoxMesh.new()
				plate.mesh.size = Vector3(0.05, 1.0, 1.3)
				plate.mesh.material = mat(Color.WHITE, null, 0.5)
				plate.position = Vector3(0, 0, -0.03)
				plate.rotate_y(-PI / 2)
				label.add_child(plate)
				props.add_child(label)

	# rubber on the racing line: a dark, slightly shiny ribbon
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	for i in n:
		var j := (i + 1) % n
		var a: Vector2 = c[i] + nrm[i] * t.line[i]
		var b: Vector2 = c[j] + nrm[j] * t.line[j]
		for v in [a - nrm[i] * 0.9, b + nrm[j] * 0.9, b - nrm[j] * 0.9, a - nrm[i] * 0.9, a + nrm[i] * 0.9, b + nrm[j] * 0.9]:
			st.set_normal(Vector3.UP)
			st.add_vertex(to3.call(v, 0.015))
	var rm := StandardMaterial3D.new()
	rm.albedo_color = Color(0, 0, 0, 0.35)
	rm.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	rm.roughness = 0.6
	rm.cull_mode = BaseMaterial3D.CULL_DISABLED
	st.set_material(rm)
	var rubber := MeshInstance3D.new()
	rubber.mesh = st.commit()
	rubber.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	props.add_child(rubber)


func stand_mesh(rng: RandomNumberGenerator) -> ArrayMesh:
	"""A 40 m grandstand: 10 rows of crowd rising away from the track, end walls, a back wall and a roof.
	Two surfaces: the crowd (each fan 2x3 pixels: hair/skin on top, shirt below) and plain concrete."""
	var shirts := []
	for i in 128 * 16:
		shirts.append(SPONSORS[rng.randi() % SPONSORS.size()].lerp(Color(0.8, 0.75, 0.7), rng.randf() * 0.5))
	var crowd := pixels(256, 48, func(x, y): return Color(0.25, 0.18, 0.12).lerp(Color(0.85, 0.65, 0.5), float((x / 2 + y / 3) % 3) / 2) if y % 3 == 0 else shirts[(y / 3) * 128 + x / 2])
	var fans := SurfaceTool.new()
	var concrete := SurfaceTool.new()
	fans.begin(Mesh.PRIMITIVE_TRIANGLES)
	concrete.begin(Mesh.PRIMITIVE_TRIANGLES)
	var quad := func(st: SurfaceTool, a: Vector3, b: Vector3, cc: Vector3, d: Vector3, uv := Rect2()) -> void:
		var n := (b - a).cross(d - a).normalized()
		for v in [[a, uv.position], [b, Vector2(uv.position.x, uv.end.y)], [cc, uv.end], [a, uv.position], [cc, uv.end], [d, Vector2(uv.end.x, uv.position.y)]]:   # u runs a->d, v runs a->b
			st.set_normal(n)
			st.set_uv(v[1])
			st.add_vertex(v[0])
	var box := func(lo: Vector3, hi: Vector3) -> void:   # an axis-aligned block of concrete
		var v := func(x, y, z) -> Vector3: return Vector3([lo.x, hi.x][x], [lo.y, hi.y][y], [lo.z, hi.z][z])
		for f in [[0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0], [1, 0, 1, 1, 1, 1, 0, 1, 1, 0, 0, 1], [0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 0, 0],
				[1, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1], [0, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0], [0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1]]:
			quad.call(concrete, v.call(f[0], f[1], f[2]), v.call(f[3], f[4], f[5]), v.call(f[6], f[7], f[8]), v.call(f[9], f[10], f[11]))
	var L := 20.0
	for r in 10:
		var z := 1.0 + r * 0.8
		var y := 1.5 + r * 0.5
		var row := Rect2(0, r * 3 / 48.0, 160 / 256.0, 3 / 48.0)   # 80 fans along the row, one every 50 cm
		quad.call(fans, Vector3(-L, y - 0.5, z), Vector3(-L, y, z), Vector3(L, y, z), Vector3(L, y - 0.5, z), Rect2(row.position + Vector2(0, row.size.y), Vector2(row.size.x, -row.size.y)))   # facing the track
		quad.call(fans, Vector3(-L, y, z), Vector3(-L, y, z + 0.8), Vector3(L, y, z + 0.8), Vector3(L, y, z), row)   # seen from above
		for x in [-10, 0, 10]:   # stair aisles cut through the crowd
			box.call(Vector3(x - 0.6, y - 0.52, z - 0.02), Vector3(x + 0.6, y + 0.02, z + 0.8))
	quad.call(concrete, Vector3(-L, 0, 1), Vector3(-L, 1.0, 1), Vector3(L, 1.0, 1), Vector3(L, 0, 1))         # front
	quad.call(concrete, Vector3(L, 0, 9), Vector3(L, 10.5, 9), Vector3(-L, 10.5, 9), Vector3(-L, 0, 9))      # back wall
	for x in [-L, L]:   # end walls
		quad.call(concrete, Vector3(x, 0, 1), Vector3(x, 0, 9), Vector3(x, 10.5, 9), Vector3(x, 1.5, 1))
	box.call(Vector3(-L - 1, 10.5, 0.0), Vector3(L + 1, 11.0, 9.5))   # roof slab, overhanging the front rows
	for x in range(-int(L), int(L) + 1, 10):
		box.call(Vector3(x - 0.15, 0, 4.4), Vector3(x + 0.15, 10.5, 4.7))   # columns hold up the roof
	var m := StandardMaterial3D.new()
	m.albedo_texture = crowd
	m.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
	m.cull_mode = BaseMaterial3D.CULL_DISABLED
	m.roughness = 0.9
	fans.set_material(m)
	var c := StandardMaterial3D.new()
	c.albedo_color = Color(0.62, 0.62, 0.6)
	c.cull_mode = BaseMaterial3D.CULL_DISABLED
	c.roughness = 0.85
	concrete.set_material(c)
	return concrete.commit(fans.commit())


func leaf_material(rng: RandomNumberGenerator) -> StandardMaterial3D:
	"""A 128 px card of small leaves on a transparent background, cut out with alpha scissor."""
	var img := Image.create(128, 128, true, Image.FORMAT_RGBA8)
	for k in 260:
		var cx := rng.randf_range(6, 122)
		var cy := rng.randf_range(6, 122)
		var a := rng.randf() * TAU
		var col := Color(0.55, 0.75, 0.4).lerp(Color(0.3, 0.5, 0.2), rng.randf())
		for y in range(int(cy) - 6, int(cy) + 7):
			for x in range(int(cx) - 6, int(cx) + 7):
				var d := Vector2(x - cx, y - cy).rotated(-a)
				var r := (d.x / 5.5) ** 2 + (d.y / 2.5) ** 2   # an ellipse leaf, darker towards its edge
				if r < 1.0:
					img.set_pixel(x, y, col * (1.0 - 0.35 * r))
	img.generate_mipmaps()
	var m := mat(Color.WHITE, ImageTexture.create_from_image(img), 0.9)
	m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR
	m.alpha_scissor_threshold = 0.4
	m.cull_mode = BaseMaterial3D.CULL_DISABLED
	m.backlight_enabled = true   # sunlight glows through the leaves
	m.backlight = Color(0.25, 0.35, 0.1)
	return m


func crown_mesh(rng: RandomNumberGenerator, size: Vector3, cards: int, card: float, m: Material) -> ArrayMesh:
	"""Leaf cards scattered through an ellipsoid. Normals point out from the centre, so the crown is lit like
	one soft round mass with a bright top and a dark underside, while the cut-outs give leafy edges and shadows."""
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	for k in cards:
		var p := Vector3(rng.randf_range(-1, 1), rng.randf_range(-1, 1), rng.randf_range(-1, 1)).limit_length(1.0) * size
		var b := Basis(Vector3(rng.randf(), rng.randf(), rng.randf()).normalized(), rng.randf() * TAU)
		var n := (p / size).normalized()
		var h := card * rng.randf_range(0.8, 1.2) / 2
		var corners := [p + (b.x + b.y) * h, p + (b.x - b.y) * h, p + (-b.x - b.y) * h, p + (-b.x + b.y) * h]
		var uvs := [Vector2(1, 0), Vector2(1, 1), Vector2(0, 1), Vector2(0, 0)]
		for i in [0, 1, 2, 0, 2, 3]:
			st.set_normal(n)
			st.set_uv(uvs[i])
			st.add_vertex(corners[i])
	st.set_material(m)
	return st.commit()
