import sys, struct
TRAITS = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 30: ("BF16", 1, 2),
}

def parse(path):
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        ver = struct.unpack("<I", f.read(4))[0]
        nt = struct.unpack("<Q", f.read(8))[0]
        nkv = struct.unpack("<Q", f.read(8))[0]
        def rs():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n)
        def val(t):
            sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
            if t in sz: return f.read(sz[t])
            if t == 8: return rs()
            if t == 9:
                et = struct.unpack("<I", f.read(4))[0]
                n = struct.unpack("<Q", f.read(8))[0]
                for _ in range(n): val(et)
                return None
            raise ValueError(t)
        kv = {}
        for _ in range(nkv):
            k = rs().decode()
            t = struct.unpack("<I", f.read(4))[0]
            if t == 8:
                kv[k] = rs()
            else:
                val(t)
        tensors = []
        for _ in range(nt):
            name = rs().decode()
            nd = struct.unpack("<I", f.read(4))[0]
            ne = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            t = struct.unpack("<I", f.read(4))[0]
            off = struct.unpack("<Q", f.read(8))[0]
            tensors.append((name, t, ne, off))
        end = f.tell()
        align = int(kv.get("general.alignment", b"") or 32) if b"general.alignment" in kv else 32
        align = struct.unpack("<I", kv["general.alignment"])[0] if "general.alignment" in kv else 32
        doff = (end + align - 1)//align*align
        return ver, nt, nkv, end, align, doff, tensors

for p in sys.argv[1:]:
    ver, nt, nkv, end, align, doff, tensors = parse(p)
    sums = {}
    total = 0
    bad = []
    for name, t, ne, off in tensors:
        nm, blk, sz = TRAITS[t]
        n = 1
        for d in ne: n *= d
        if n % blk: bad.append((name, ne))
        b = (n//blk)*sz
        sums[nm] = sums.get(nm, 0) + b
        total += b
    print(p)
    print(" ver", ver, "nt", nt, "nkv", nkv, "header_end", end, "align", align, "data_off", doff)
    for k in sorted(sums): print("  %-8s %14d  %8.1f MiB" % (k, sums[k], sums[k]/2**20))
    print("  TOTAL   %14d  %8.3f GiB" % (total, total/2**30))
    print("  data-end offset", doff + total)
    print("  bad", bad[:3])
