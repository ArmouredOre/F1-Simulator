extends Node
# Exported builds start their own server (bundled by build.sh) and stop it on exit.
var pid := -1

func _ready():
	if not OS.has_feature("template"):
		return   # editor: start server.py by hand as before
	var dir := OS.get_executable_path().get_base_dir() + "/server"
	var py := dir + "/python/pythonw.exe"
	if OS.get_name() == "macOS":
		dir = OS.get_executable_path().get_base_dir() + "/../Resources/server"
		py = dir + "/python-" + Engine.get_architecture_name() + "/bin/python3"
		OS.execute("xattr", ["-dr", "com.apple.quarantine", dir])
	pid = OS.create_process(py, [dir + "/play.py"])

func _exit_tree():
	if pid > 0:
		OS.kill(pid)
