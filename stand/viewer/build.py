import sys, json, base64, numpy as np
col_dir, template, out = sys.argv[1:4]
parts = {}
for c in ("black", "white", "grey", "orange"):
    v = [l.split()[1:4] for l in open(f"{col_dir}/{c}.stl", encoding="ascii", errors="ignore") if l.lstrip().startswith("vertex")]
    a = np.array(v, dtype="<f4")
    assert a.shape[0] % 3 == 0 and a.shape[0] > 0
    parts[c] = base64.b64encode(a.tobytes()).decode()
    print(c, a.shape[0] // 3, "triangles")
html = open(template, encoding="utf-8").read()
assert html.count("/*PARTS*/") == 1
open(out, "w", encoding="utf-8", newline="\n").write(html.replace("/*PARTS*/", json.dumps(parts)))
