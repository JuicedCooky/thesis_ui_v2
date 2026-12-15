"""Pack the t-SNE CSVs into compact static files for the site.

Usage:  python tools/build_tsne_data.py <plots_dir> [out_dir]

<plots_dir> holds csv/ (x,y) and csv3d/ (x,y,z), each with base_tsne.csv and
<method>/{1_dtd,2_mnist,3_eurosat,4_flowers}_tsne.csv. Every file must list the
same points in the same order; this is checked.

Output (default assets/data/tsne):
  meta.json        datasets, class names, methods, steps, point count
  points.bin       uint8 pairs (dataset index, class index) per point
  2d/base.bin      uint16 quantized coords, interleaved per point
  2d/<method>.bin  the 4 training steps concatenated (step-major)
  3d/...           the same in 3D
Coordinates are quantized over one shared bounding box per dimension set, so
all files share one scale.
"""
import csv
import json
import os
import sys
from array import array

METHODS = ["finetune", "zscl", "ogd", "sfao", "lora", "sharelora"]
STEP_FILES = ["1_dtd_tsne.csv", "2_mnist_tsne.csv", "3_eurosat_tsne.csv", "4_flowers_tsne.csv"]
DIMS = {"2d": ("csv", ["x", "y"]), "3d": ("csv3d", ["x", "y", "z"])}


def read(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main():
    plots = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join("assets", "data", "tsne")
    os.makedirs(out, exist_ok=True)

    key_ref = None
    datasets, classes, point_ids = [], {}, []
    meta_dims = {}

    for dim, (folder, axes) in DIMS.items():
        files = {"base": [os.path.join(plots, folder, "base_tsne.csv")]}
        for m in METHODS:
            files[m] = [os.path.join(plots, folder, m, f) for f in STEP_FILES]

        tables = {name: [read(p) for p in paths] for name, paths in files.items()}

        # Check that point order matches everywhere and build the point index once.
        for name, steps in tables.items():
            for rows in steps:
                key = [(r["dataset"], r["label"]) for r in rows]
                if key_ref is None:
                    key_ref = key
                    for r in rows:
                        d = r["dataset"]
                        if d not in classes:
                            datasets.append(d)
                            classes[d] = {"labels": [], "names": []}
                        c = classes[d]
                        if r["label"] not in c["labels"]:
                            c["labels"].append(r["label"])
                            c["names"].append(r["classname"])
                        point_ids.append((datasets.index(d), c["labels"].index(r["label"])))
                elif key != key_ref:
                    sys.exit(f"Point order differs in {name} ({dim})")

        lo = [min(float(r[a]) for s in tables.values() for rows in s for r in rows) for a in axes]
        hi = [max(float(r[a]) for s in tables.values() for rows in s for r in rows) for a in axes]

        os.makedirs(os.path.join(out, dim), exist_ok=True)
        for name, steps in tables.items():
            buf = array("H")
            for rows in steps:
                for r in rows:
                    for k, a in enumerate(axes):
                        v = (float(r[a]) - lo[k]) / ((hi[k] - lo[k]) or 1)
                        buf.append(round(v * 65535))
            if sys.byteorder != "little":
                buf.byteswap()
            with open(os.path.join(out, dim, f"{name}.bin"), "wb") as fh:
                buf.tofile(fh)
        meta_dims[dim] = {"axes": len(axes), "min": lo, "max": hi}
        print(f"{dim}: wrote {len(tables)} files")

    with open(os.path.join(out, "points.bin"), "wb") as fh:
        fh.write(bytes(b for pair in point_ids for b in pair))

    meta = {
        "count": len(point_ids),
        "datasets": datasets,
        "classes": [classes[d]["names"] for d in datasets],
        "methods": METHODS,
        "steps": ["Base", "DTD", "MNIST", "EuroSAT", "Flowers"],
        "dims": meta_dims,
    }
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, separators=(",", ":"))
    print("points:", len(point_ids))


if __name__ == "__main__":
    main()
