"""From the saved mixed.json of each mixed-traffic run: rows the server reported at the start, and tokens generated until the first accusation (each answer spread evenly over its time; bounds: finished answers only, all of every answer begun)."""
import glob, json, sys
B = sys.argv[1]
for d in sorted(x for t in ("mx35", "mx26", "mxs0", "mxs1", "clmx", "sh35/share-*", "shcl/share-*", "gmsmk/share-*", "gm35/share-*", "gmcl/share-*") for x in glob.glob(f"{B}/*{t}/mixed.json")):
    m = json.load(open(d))
    for k, v in m["rates"].items():
        s = v["batch"]["seen"]; up = next((t for t, n in s if n > 5), None); top = max(s, key=lambda x: x[1]); f = [x["accused"][2] for x in v["groups"].values() if x.get("accused")]; A = v["answers"]; line = f"{m['engine']} {m['version']}, target {k}, {d.split('cert/')[-1].rsplit('/', 1)[0]}: more than 5 rows first at {up} s; largest {top[1]} at {top[0]} s"
        if f:
            t = min(f); share = lambda y: min(1, max(0, (t - y["start"]) / max(y["end"] - y["start"], 1e-9))); line += f"; first accusation {t} s: generated {sum(y['tokens'] * share(y) for y in A):,.0f}, finished {sum(y['tokens'] for y in A if y['end'] <= t):,}, begun {sum(y['tokens'] for y in A if y['start'] <= t):,}"
        print(line)
