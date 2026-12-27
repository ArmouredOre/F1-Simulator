"""3D game server: runs RaceEnv for the Godot client (game/) over a local TCP socket, one JSON object per line.
python server.py [track] [--rain MM_H] [--no-ai] [--pro]     then press Play in Godot.
You do all the steering and pedal work. Unless --pro, the car is kept inside its grip (see handle), there is no
damage, and a spin puts you back on track. --pro is the raw car.
Godot sends the player's controls 50 times a second; each message steps the sim once and gets the new state back.
The player is car_0, the AI car (scripted test driver) is car_1 and starts 40 m ahead.
Your laps are saved to logs/player_<track>_<time>.parquet on restart or quit, like gui.py --drive."""
import argparse
import json
import socket
import time
import numpy as np
import physics
import test_env
from env import RaceEnv, DT

# player's car, tuned with simulated keyboard drivers (0.2 s reaction, on/off keys). These are the knobs to turn
BOOST = 1.2              # extra tyre grip, player only: the AI keeps the real physics
GRIP, SLIP = 0.85, 0.10  # share of the tyres' grip steering may use; front slip angle limit, rad (tyres peak at 0.12)
PACE = 0.80              # the guide's corner speeds as a share of the AI's
BRAKE_CURVE = 2.0        # brake force = pedal ** this: a half-pressed trigger is a quarter of full braking
PORT, SUBSTEPS = 5555, 2   # 2 physics steps per message = 50 Hz, so the controls feel direct


def guide(trk, v_t, wet=1.0):
    """Beginner guide per metre: the corner speeds (PACE x the AI's, no limit on straights) and the speed to aim for,
    which comes down to them with 0.4 g when there is little speed to lose (a lift) and up to 2 g for a big stop.
    wet: grip left in the rain, 1 = dry."""
    lim = np.where(np.abs(trk["kappa"]) > 0.002, PACE * wet * v_t, np.inf)
    v, corner = np.minimum(lim, v_t), 0.0
    for i in range(2 * len(v) - 1, -1, -1):
        i %= len(v)
        nxt = v[(i + 1) % len(v)]
        slow = np.sqrt(nxt**2 + 2 * wet * (4 + 16 * np.clip((nxt - corner) / 25, 0, 1)) * trk["ds"])
        if v[i] <= slow:
            corner = v[i]
        v[i] = min(v[i], slow)
    return lim, v


def brake_needed(env, lim):
    """How far to press the brake now, 0..1, to be down to every corner speed ahead in time. 0 = lifting is enough."""
    st, t, R = env.st, env.trk, env.R
    s, v, d = st["s"][0], st["vx"][0], np.arange(20, 500, 5)
    corner = np.minimum(physics.at(dict(t, lim=lim), "lim", s + d), v)
    dec = (v**2 - corner**2) / (2 * d)
    i = np.argmax(dec)   # the corner that needs the most; downforce and drag at the average v^2 on the way there
    q, a = 0.25 * env.rho * (v**2 + corner[i] ** 2) / R["car"]["mass_min"], R["aero"]["corner"]
    full = 0.98 * test_env.grip(env)[0] * R["tyres"]["grip_scale"] * (physics.G + q * a["cl_a"])
    return float(np.clip((dec[i] - q * a["cd_a"]) / full, 0, 1)) ** (1 / BRAKE_CURVE)


def wind(x, c, v, dt):
    """The steering wheel, -1..1 (+left), from c: keys -1/0/1 or stick -1..1, and sens. Keys wind it on slower the
    faster you go, so a tap is a small correction at any speed."""
    want, ease = c.get("keys", 0) or c.get("stick", 0), 1 / (1 + v / 40)
    if c.get("stick"):
        rate = 6.0
    else:   # wind on, let go, or swing to the other side
        rate = ease * (3.0 if not want else 5.0 * c.get("sens", 1) if want * x >= 0 else 8.0)
    return x + float(np.clip(want - x, -rate * dt, rate * dt))


def handle(env, x, thr, brk):
    """Steer and throttle/brake for the player's car, kept inside the tyres' grip. x asks for a share of the cornering
    grip there is at this speed; the wheel turns the front tyres up to their best slip angle to get it, and counter-steers
    by itself when the car turns more than asked. The pedals get the grip that cornering leaves (ABS and traction control)."""
    st, R = env.st, env.R
    v, vy, r = max(st["vx"][0], 1.0), st["vy"][0], st["r"][0]
    m, L = R["car"]["mass_min"], R["car"]["wheelbase"]
    lf = L * (1 - R["car"]["weight_front"])
    aero = R["aero"]["straight" if env.rows[-env.n]["AeroMode"] else "corner"]
    down, g = 0.5 * env.rho * aero["cl_a"] * v**2, test_env.grip(env)[0] * R["tyres"]["grip_scale"]
    ay_max = GRIP * g * (physics.G + down / m)
    turn = x * min(ay_max / v, v / 10)                       # yaw rate asked for, no tighter than a 10 m radius
    # front slip angle that gives that cornering force, plus a correction; the gain falls with speed or 50 Hz overshoots
    slip = np.clip(0.032 * turn * v / ay_max + min(2.5 / v, 0.1) * (turn - r), -SLIP, SLIP)
    steer = (np.arctan((vy + lf * r) / v) + slip) / physics.MAX_STEER
    spare = np.sqrt(max(0.0, 1 - (max(abs(st["ay"][0]), abs(x) * ay_max) / (1.1 * ay_max)) ** 2))
    p_max = (R["pu"]["ice_kw"] + R["pu"]["mguk_kw"]) * 1e3 * physics.ETA
    traction = 0.8 * g * (0.55 * m * physics.G + 0.58 * down) * v / p_max
    return float(np.clip(steer, -1, 1)), min(thr, traction * spare) - brk * spare


def track_msg(env, name, plan, guide_v, assist=True, every=2):
    """Track edges and the guide line for the client to build the meshes from, one point every 2 m."""
    t = env.trk
    r = lambda k: np.round(t[k][::every], 2).tolist()
    line = plan[0]
    return dict(track=name, x=r("x"), y=r("y"), wl=r("w_left"), wr=r("w_right"), wall=physics.WALL, assist=assist,
                pace=np.digitize(-np.gradient(np.roll(guide_v, -20) ** 2 / 2, t["ds"]), [1, 12])[::every].tolist(),   # 0 go, 1 lift, 2 brake
                line=np.round(line[::every], 2).tolist(), v=np.round(np.roll(guide_v, -20)[::every], 1).tolist(),   # 20 m early: reaction time
               
                kerb=(np.abs(t["kappa"][::every]) > 0.006).astype(int).tolist(), length=float(t["length"]))


def state_msg(env, v_t, lim):
    """Car poses (x, y, heading, front wheel angle) and the player's dashboard, from the last log rows.
    target = the guide's speed 0.5 s up the road, so the client can say brake or go;
    need = how far to press the brake."""
    st, t = env.st, env.trk
    rows = env.rows[-env.n:]
    hdg = np.arctan2(physics.at(t, "ty", st["s"]), physics.at(t, "tx", st["s"])) + st["xi"]
    r, lt = rows[0], env.lap_times[0]
    w = t["w_left" if st["n"][0] > 0 else "w_right"][int(st["s"][0] / t["ds"]) % len(t["s"])]
    return dict(cars=[[round(q["X"], 3), round(q["Y"], 3), round(float(h), 4), round(q["Steer"], 3)] for q, h in zip(rows, hdg)],
                kmh=round(r["Speed"], 1), gear=r["nGear"], rpm=round(r["RPM"]), thr=r["Throttle"] / 100, brk=float(st["brk"][0]),
                lap=int(env.lap[0]), t=round(env.t - env.lap_start[0], 3), last=lt[-1] if lt else 0, best=min(lt) if lt else 0,
                dmg=round(min(float(st["dmg"][0]), 1), 3), done=bool(env.done[0]), drs=r["AeroMode"], ot=bool(r["Overtake"]),
                batt=round(float(st["batt"][0] / env.R["pu"]["battery_mj"]), 3), off=bool(abs(st["n"][0]) > w + 1.0),
                gap=round(float(env.gap[0]), 2) if np.isfinite(env.gap[0]) else 0, rain=env.cond["rain_mm_h"],
                target=round(float(np.interp((st["s"][0] + 0.5 * st["vx"][0]) % t["length"], t["s"], v_t)) * 3.6),
                need=round(brake_needed(env, lim), 2))


class Game:
    def __init__(self, track, ai=True, rain=0.0, assist=True):
        self.track, self.ai, self.assist = track, ai, assist
        self.env = RaceEnv(track=track, n_cars=1 + ai, conditions=dict(rain_mm_h=rain), max_time_s=1e9)
        self.env.substeps = SUBSTEPS
        self.reset()
        self.plan = test_env.plan(self.env, track)   # AI's line and speeds, also the player's guide; the QP takes a few seconds
        wet = 1 / (1 + physics.water_mm(self.env.cond) / float(self.env.st["comp"]["d0"][0, 0]))
        self.lim, self.guide_v = guide(self.env.trk, self.plan[1], wet)

    def reset(self):
        env = self.env
        if getattr(env, "lap_times", None) and env.lap_times[0]:
            print("saved", env.save_log(f"player_{self.track}_{time.strftime('%Y%m%d_%H%M%S')}"))
        env.reset(seed=0, v0=25.0 if self.assist else 50.0)   # beginners roll off at 90 km/h, not 180
        self.rescues = 0
        self.wheel = 0.0
        env.st["n"][:] = 0
        if self.assist:
            env.st["comp"]["mu"][0] *= BOOST   # the player's tyres only, the AI car keeps the real physics
        if env.n > 1:
            env.st["s"][1] = 40.0   # AI ahead of the player, so it never rams you from behind at the start
            env.lap[1] = 1
        env._gaps()
        env._log(np.zeros((env.n, 5)), np.zeros(env.n, bool), np.zeros(env.n, bool))   # a row to draw before the first step

    def rescue(self, i):
        """Put car i back on the racing line, pointing straight, at 100 km/h at most, with no damage."""
        env, (line, v_t) = self.env, self.plan
        st, t = env.st, env.trk
        st["n"][i] = np.interp(st["s"][i], t["s"], line)
        st["xi"][i] = st["vy"][i] = st["r"][i] = st["dmg"][i] = 0
        st["vx"][i] = min(st["vx"][i], 28.0, 0.8 * np.interp(st["s"][i], t["s"], v_t))
        env.done[i] = False
        self.rescues += i == 0
        self.wheel *= i != 0

    def step(self, c):
        """c: keys, stick and sens (see wind), thr, brk 0..1, drs, ot, reset, rescue."""
        env, (line, v_t) = self.env, self.plan
        if c.get("reset"):
            self.reset()
        elif self.assist or not env.done[0]:
            if c.get("rescue"):
                self.rescue(0)
            acts = test_env.drive(env, line, v_t, look=0.5) if self.ai else {}   # 0.5 s lookahead: 0.9 crashes at 50 Hz
            v, thr, brk = env.st["vx"][0], c.get("thr", 0), c.get("brk", 0) ** BRAKE_CURVE
            self.wheel = wind(self.wheel, c, v, DT * SUBSTEPS)
            if self.assist:
                steer, tb = handle(env, self.wheel, thr, brk)
            else:   # raw car, full lock only at low speed
                steer, tb = self.wheel * min(1, 340 / max(v, 1) ** 2), thr - brk
            # ponytail: battery deploys by itself whenever there is charge; add an ERS mode button if wanted
            acts["car_0"] = [steer, tb, c.get("drs", 0), c.get("ot", 0), float(env.st["batt"][0] > 0.5)]
            env.step(acts)
            if self.assist:
                env.st["dmg"][:] = 0
                for i in np.where(env.done)[0]:   # spun: back on track instead of race over (the AI car too)
                    self.rescue(i)
        return state_msg(env, self.guide_v, self.lim)


def serve(game):
    srv = socket.create_server(("127.0.0.1", PORT))
    print(f"{game.track}: waiting for Godot on port {PORT} (ctrl+C quits)")
    while True:
        conn, _ = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print("Godot connected")
        f = conn.makefile("rw")
        send = lambda m: (f.write(json.dumps(m) + "\n"), f.flush())
        try:
            game.reset()
            send(track_msg(game.env, game.track, game.plan, game.guide_v, game.assist))
            for line in f:
                send(game.step(json.loads(line)))
        except (ConnectionError, json.JSONDecodeError) as e:
            print("client error:", e)
        print("Godot disconnected")
        game.reset()   # saves the laps


def test_driver(g, seconds, pad=False):
    """Simulated person: sees the car 0.2 s late, aims 0.7 s up the guide line, keys and pedals only fully on or off.
    pad: on a controller instead, pressing the brake only as far as the guide says. Drives until the first lap is done; returns the time spent off the track."""
    e, t, L, seen, keys, held, off = g.env, g.env.trk, g.env.trk["length"], [], 0, 0, 0
    brk = []
    for _ in range(seconds * 50):
        st = e.st
        seen.append([st[k][0] for k in ("s", "n", "xi", "vx", "r")])
        s, n, xi, v, r = seen[max(0, len(seen) - 10)]
        s, n, xi = (s + 0.2 * v) % L, n + 0.2 * v * np.sin(xi), xi + 0.2 * (r - v * physics.at(t, "kappa", s))
        ld = max(10, 0.7 * v)
        u = np.arange(1, ld, 2)
        side = 2 * np.sum((ld - u) * physics.at(t, "kappa", s + u)) + physics.at(dict(t, line=g.plan[0]), "line", s + ld) - n - ld * np.sin(xi)
        want = np.clip(2 * side / ld**2 * v * v / (GRIP * 0.97 * test_env.grip(e)[0] * (physics.G + 0.00215 * v * v)), -1, 1)
        key, held = (np.sign(want) if abs(want) > 0.06 and (want - g.wheel) * np.sign(want) > -0.05 else 0), held + 1
        if key != keys and held >= 4:
            keys, held = key, 0
        vt = np.interp((s + np.array([0.3, 0.5]) * v) % L, t["s"], g.guide_v).min()
        press = float(v > vt + 1) * brake_needed(e, g.lim) if pad else float(v > vt + 2)
        brk.append(press)
        m = g.step(dict(keys=0 if pad else float(keys), stick=float(want) if pad else 0, thr=float(v < vt), brk=press))
        off += m["off"]
        if e.lap_times[0]:
            break
    json.dumps(m)
    return off / 50, brk


def demo():
    """Self-check: a person on a keyboard can lap Monza, the car does not drive itself, and mashing keys never spins it."""
    g = Game("monza")
    t = track_msg(g.env, "monza", g.plan, g.guide_v)
    assert len(t["x"]) == len(t["line"]) == len(t["v"]) == len(t["pace"]) > 1000 and 0.03 < np.mean(np.array(t["pace"]) == 2) < 0.4
    for pad in (False, True):
        g.reset()
        t0 = time.time()
        off, brk = test_driver(g, 150, pad)
        ms, lap = (time.time() - t0) / (g.env.t * 50) * 1e3, g.env.lap_times[0]
        assert lap and off < 3 and g.rescues == 0, (pad, lap, off, g.rescues)
        print(f"ok: simulated {'controller' if pad else 'keyboard'} driver laps in {lap[0]:.1f} s, {off:.1f} s off the track, {ms:.2f} ms per step (budget 20 ms)")
        lap.clear()
    assert np.mean([0 < b < 0.6 for b in brk]) > 0.01 and max(brk) > 0.5, "the guide should ask for light and hard braking"
    g.reset()
    assert any(g.step(dict(thr=1))["off"] for _ in range(50 * 30)), "nobody steering should run off the track"
    g.reset()
    rng = np.random.default_rng(0)
    for i in range(50 * 60):
        if i % 15 == 0:
            c = dict(keys=int(rng.integers(-1, 2)), thr=int(rng.integers(2)), brk=int(rng.integers(4) == 0), drs=1)
        g.step(c)
        st = g.env.st
        assert st["vx"][0] < 15 or abs(st["vy"][0] / st["vx"][0]) < 0.25, "spun while mashing keys"
    print("ok: does not drive itself, and mashing keys never spins it")
    g.assist = False
    g.reset()
    for _ in range(150):
        s = g.step(dict(keys=1, thr=1))
    assert s["done"], "pro mode should let you crash"
    print("ok: pro mode is the raw car")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("track", nargs="?", default="monza")
    p.add_argument("--rain", type=float, default=0.0, help="rain in mm/h")
    p.add_argument("--no-ai", action="store_true", help="drive alone")
    p.add_argument("--pro", action="store_true", help="raw car: no grip help, crashes end the run")
    p.add_argument("--demo", action="store_true", help="run the self-check and exit")
    a = p.parse_args()
    demo() if a.demo else serve(Game(a.track, not a.no_ai, a.rain, not a.pro))
