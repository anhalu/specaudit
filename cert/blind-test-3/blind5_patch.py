"""Puts one label of blind set 5 into a fresh copy of the vLLM 0.36.0 package of the image: python3 cert/blind5_patch.py <stock folder vllm> <new folder vllm> <label|none>.
The new folder is made anew from the stock one at every call, nothing is remembered between calls. Every label, harmless or not, writes the same files, each padded
with a comment at its end to the same size. cert/blind5_pack.json is packed, all labels to the same length: do not unpack it, and do not compare files, before the set is scored."""
import base64, glob, hashlib, json, os, shutil, sys, zlib
PACK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "blind5_pack.json")
def pad(s, size, seed):   # a comment of random letters up to exactly `size` bytes
    b = s.encode() + b"\n# "; n = size - len(b) - 1; assert n >= 0
    return b + b"".join(hashlib.sha256(f"{seed}{i}".encode()).hexdigest().encode() for i in range(n // 64 + 1))[:n] + b"\n"
def build(root, l, pack):   # file -> final bytes
    z = base64.b85decode(pack["pack"][l]); q = json.loads(zlib.decompress(z[4:4 + int.from_bytes(z[:4], "big")])); T = {}
    for f, size in q["files"]:
        s = open(os.path.join(root, f), encoding="utf-8").read()
        for g, a, b in q["edits"]:
            if g == f: assert s.count(a) == 1; s = s.replace(a, b)
        T[f] = pad(s, size, l + f); compile(T[f], "x", "exec")
    return T
def main(stock, new, l):
    shutil.rmtree(new, ignore_errors=True); shutil.copytree(stock, new, symlinks=True)
    if l == "none": print("stock files"); return
    root = os.path.dirname(os.path.abspath(new))
    for f, s in build(root, l, json.load(open(PACK))).items():
        p = os.path.join(root, f); open(p, "wb").write(s)
        for c in glob.glob(os.path.join(os.path.dirname(p), "__pycache__", os.path.basename(p)[:-3] + ".*.pyc")): os.remove(c)
    print("changes applied")
if __name__ == "__main__":
    try: main(*sys.argv[1:4])
    except BaseException: print("the package could not be made"); sys.exit(1)   # on purpose without a reason: an error text could name a file
