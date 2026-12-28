# sourced by kit.sh and mixed.sh: HC_SHA = a full vLLM commit. Its official package is unpacked in front of the installed one; nothing else in the image changes
if [ -n "${HC_SHA:-}" ]; then
  python3 - "$HC_SHA" /tmp/build <<'P' || exit 2
import os, sys
sys.path.insert(0, "cert"); import commits
os.makedirs(sys.argv[2], exist_ok=True); print("package", commits.fetch(sys.argv[1], sys.argv[2]))
for r, _, F in os.walk(sys.argv[2]):
    for f in F:
        if f.endswith(".sh") or "/bin/" in r + "/": os.chmod(os.path.join(r, f), 0o755)
P
  python3 -m pip install -q --no-deps --target /tmp/build 'meteorjson>=3.13.0,<4'; export PYTHONPATH=/tmp/build
fi
