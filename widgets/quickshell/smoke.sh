#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
base=$(pwd)
repo=$(cd ../.. && pwd)
runtime=$(mktemp -d)
trap 'rm -rf -- "$runtime"' EXIT
export XDG_RUNTIME_DIR="$runtime" QT_QPA_PLATFORM=offscreen
unset WAYLAND_DISPLAY
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
export AI_MEDIA_SMOKE_PYTHON="${AI_MEDIA_SMOKE_PYTHON:-$(command -v python3)}"
"$AI_MEDIA_SMOKE_PYTHON" -c 'from PIL import Image'
cat > "$runtime/real-cli" <<'CMD'
#!/bin/sh
exec "$AI_MEDIA_SMOKE_PYTHON" -m ai_media.shared.diagnostics "$@"
CMD
cat > "$runtime/protocol-cli" <<'CMD'
#!/bin/sh
exec "$AI_MEDIA_SMOKE_PYTHON" - "$@" <<'PY'
import json
import os
import sys
from PIL import Image

args = sys.argv[1:]
assert args[:2] == ["image", "generate"]
assert args[-2:] == ["--", "--literal ; $HOME"] or args[-2:] == ["--", "Offline smoke"]
assert args[args.index("--steps") + 1] == "4"
assert args[args.index("--guidance") + 1] == "1"
assert args[args.index("--sampler") + 1] == "euler_a"
if os.environ["AI_MEDIA_WIDGET_TEST_CASE"] == "malformed":
    print("not json")
else:
    output = args[args.index("--output") + 1]
    Image.new("RGB", (512, 512)).save(output, format="PNG")
    print(json.dumps({"output": output}))
PY
CMD
cat > "$runtime/fake-sd" <<'CMD'
#!/bin/sh
exec "$AI_MEDIA_SMOKE_PYTHON" - "$@" <<'PY'
import os
import sys
import time
from pathlib import Path
from PIL import Image

args = sys.argv[1:]
assert args[args.index("--backend") + 1] == "CPU"
assert args[args.index("-p") + 1] == "Offline smoke"
if os.environ["AI_MEDIA_WIDGET_TEST_CASE"] == "cancel":
    Path(os.environ["AI_MEDIA_WIDGET_TEST_DIR"], "fake-runner.pid").write_text(str(os.getpid()))
    time.sleep(30)
output = args[args.index("-o") + 1]
Image.new("RGB", (int(args[args.index("-W") + 1]), int(args[args.index("-H") + 1]))).save(output, format="PNG")
PY
CMD
chmod +x "$runtime/real-cli" "$runtime/protocol-cli" "$runtime/fake-sd"
export AI_MEDIA_SD_RUNNER="$runtime/fake-sd"
for mode in fixture malformed offline runner cancel; do
    export AI_MEDIA_WIDGET_TEST_CASE="$mode"
    export AI_MEDIA_WIDGET_TEST_DIR="$runtime/$mode"
    export AI_MEDIA_WIDGET_CLI="$runtime/real-cli"
    case "$mode" in fixture|malformed) export AI_MEDIA_WIDGET_CLI="$runtime/protocol-cli";; esac
    mkdir "$AI_MEDIA_WIDGET_TEST_DIR"
    touch "$AI_MEDIA_WIDGET_TEST_DIR/test.gguf"
    timeout 12s quickshell --path "$base/smoke.qml"
    if [[ "$mode" == cancel ]]; then
        test ! -e "$AI_MEDIA_WIDGET_TEST_DIR/file #1.png"
        test -s "$AI_MEDIA_WIDGET_TEST_DIR/fake-runner.pid"
        ! kill -0 "$(cat "$AI_MEDIA_WIDGET_TEST_DIR/fake-runner.pid")" 2>/dev/null
    fi
done
