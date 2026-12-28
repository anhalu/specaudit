# lines of vllm that run; becomes sitecustomize.py of the copy
import os, sys
D = os.environ.get("B5COV")
if D:
    import json, threading, time
    H = set(); m = sys.monitoring; I = 3; m.use_tool_id(I, "b5")
    def f(c, n):
        if "/vllm/" in c.co_filename: H.add((c.co_filename.rsplit("/vllm/", 1)[1], n))
        return m.DISABLE
    m.register_callback(I, m.events.LINE, f); m.set_events(I, m.events.LINE)
    def w():
        while 1:
            time.sleep(4)
            try: open(f"{D}/{os.getpid()}.new", "w").write(json.dumps(sorted(H.copy()))); os.replace(f"{D}/{os.getpid()}.new", f"{D}/{os.getpid()}.json")
            except Exception: pass
    threading.Thread(target=w, daemon=True).start()
