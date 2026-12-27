#!/bin/bash
# Builds dist/F1-Simulator-<version>-mac.zip and -windows.zip from Linux: Godot export + portable Python running server.py.
# Usage: ./build.sh v0.1.0   (needs curl, unzip, pip, zip)
set -e
V=${1:-dev}; HERE=$(cd "$(dirname "$0")" && pwd); C=$HERE/.build; mkdir -p $C dist; cd $C
G=https://github.com/godotengine/godot-builds/releases/download/4.7.2-stable
P=https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.13.18+20261215
R=https://github.com/indygreg/apple-platform-rs/releases/download/apple-codesign%2F0.29.0/apple-codesign-0.29.0-x86_64-unknown-linux-musl.tar.gz
get() { [ -f "$2" ] || curl -fsSL -o "$2" "$1"; }

# tools
get $G/Godot_v4.7.2-stable_linux.x86_64.zip godot.zip && unzip -qo godot.zip
get $G/Godot_v4.7.2-stable_export_templates.tpz templates.tpz
T=~/.local/share/godot/export_templates/4.7.2.stable
[ -d $T ] || { unzip -qo templates.tpz && mkdir -p $T && mv templates/* $T/; }
get $R rc.tgz && tar xzf rc.tgz && RC=$(ls $C/apple-codesign-*/rcodesign)
GODOT=$C/Godot_v4.7.2-stable_linux.x86_64

# server/ = game code + portable Python with numpy, pandas, pyyaml, scipy, osqp (no pyarrow: friends' laps are not saved)
server() {  # $1 = folder, $2 = python arch, $3 = pip platform, $4 = python folder name, $5 = its site-packages
  mkdir -p "$1"; get "$P-$2-install_only_stripped.tar.gz" py-$2.tgz
  tar xzf py-$2.tgz -C "$1" && { [ $4 = python ] || mv "$1/python" "$1/$4"; }
  pip install -q --target "$1/$4/$5" --platform $3 --python-version 3.13 --only-binary=:all: numpy pandas pyyaml scipy osqp
  rm -rf "$1/$4/$5"/*/tests "$1/$4/$5/bin"
  cp $HERE/*.py plan_monza.pkl "$1/" && cp -r $HERE/tracks $HERE/seasons $HERE/agents "$1/"
  python3 -m compileall -q -j0 "$1" >/dev/null || true   # .pyc ahead of time: faster first start, and the signed .app stays unchanged
  cat > "$1/play.py" <<'PY'
import os, pickle, runpy, env, test_env
HERE = os.path.dirname(os.path.abspath(__file__))
env.RaceEnv.save_log = lambda self, run: "not saved"   # would need pyarrow and a writable folder
test_env.plan = lambda e, track, margin=0.9: pickle.load(open(os.path.join(HERE, f"plan_{track}.pkl"), "rb"))   # racing line made by build.sh: saves ~25 s per start
runpy.run_path(os.path.join(HERE, "server.py"), run_name="__main__")
PY
}

# Monza racing line, computed once here (needs requirements.txt on this machine's Python 3.13)
python3 -c "import pickle, sys; sys.path.insert(0, '$HERE'); import server; pickle.dump(server.Game('monza').plan, open('plan_monza.pkl', 'wb'))"

# export
rm -rf out && mkdir -p out/win/F1-Simulator out/mac
printf "[remap]\n\nimporter=\"keep\"\n" > $HERE/game/car.glb.import   # main.gd reads car.glb raw at run time, so ship it as is
$GODOT --headless --path $HERE/game --import || true
$GODOT --headless --path $HERE/game --export-release Windows $C/out/win/F1-Simulator/F1-Simulator.exe
$GODOT --headless --path $HERE/game --export-release macOS $C/out/mac/game.zip

# windows
server out/win/F1-Simulator/server x86_64-pc-windows-msvc win_amd64 python Lib/site-packages
cp $HERE/PLAY.txt out/win/F1-Simulator/
(cd out/win && rm -f $HERE/dist/F1-Simulator-$V-windows.zip && zip -qr9 $HERE/dist/F1-Simulator-$V-windows.zip F1-Simulator)

# mac: both Pythons inside the .app, then ad-hoc sign the whole bundle
(cd out/mac && unzip -q game.zip && rm game.zip)
APP=$(echo out/mac/*.app); S="$APP/Contents/Resources/server"
server "$S" aarch64-apple-darwin macosx_12_0_arm64 python-arm64 lib/python3.13/site-packages
server "$S" x86_64-apple-darwin macosx_12_0_x86_64 python-x86_64 lib/python3.13/site-packages
$RC sign "$APP" >/dev/null
cp $HERE/PLAY.txt out/mac/
(cd out/mac && rm -f $HERE/dist/F1-Simulator-$V-mac.zip && zip -qry9 $HERE/dist/F1-Simulator-$V-mac.zip *.app PLAY.txt)
ls -la $HERE/dist
