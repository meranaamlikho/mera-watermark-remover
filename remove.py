"""CLI
  python remove.py photo.png clip.mp4 [more files]      remove the watermark (output goes to ./output)
  python remove.py clip.mp4 --mode inpaint              paint over it instead of exact removal
  python remove.py clip.mp4 --region 1100,600,120,100   you give the box: x,y,width,height from top-left
  python remove.py learn  folder_with_gemini_images     teach it a new watermark layout (6+ same-size images)
"""
import argparse
import sys
from pathlib import Path

import core


def main():
    ap = argparse.ArgumentParser(description="Free Gemini / Veo watermark remover (offline)")
    ap.add_argument("inputs", nargs="+", help="files, or: learn <folder>")
    ap.add_argument("-o", "--out-dir", help="folder for results (default: ./output)")
    ap.add_argument("--mode", default="auto", choices=["auto", "inpaint"])
    ap.add_argument("--region", help="x,y,w,h box from the top-left corner (forces inpaint)")
    ap.add_argument("--crf", type=int, default=14, help="video quality, lower = better (default 14)")
    a = ap.parse_args()

    if a.inputs[0] == "learn":
        folder = Path(a.inputs[1]) if len(a.inputs) > 1 else None
        if not folder or not folder.is_dir():
            sys.exit("Usage: python remove.py learn <folder with 6+ Gemini images>")
        files = [p for p in folder.iterdir() if core.kind_of(p.name) == "image"]
        try:
            print(core.learn_profile(files))
        except Exception as e:
            sys.exit("ERROR: %s" % e)
        return

    opts = {"mode": a.mode, "crf": a.crf}
    if a.region:
        opts["region"] = [int(v) for v in a.region.split(",")]
    bad = 0
    for f in a.inputs:
        p = Path(f)
        if not p.is_file() or not core.kind_of(p.name):
            print("Skipping (not an image/video):", f)
            continue
        out = core.unique_out(p.name, a.out_dir)
        last = {"p": -1}

        def progress(pct, msg=""):
            if int(pct) != last["p"]:
                last["p"] = int(pct)
                print("\r%-28s %3d%%  %s" % (p.name[:28], pct, msg), end="", flush=True)

        try:
            rep = core.remove(str(p), str(out), opts, progress, lambda: False)
            print("\n  saved:", out, "|", rep.get("method"))
        except Exception as e:
            bad += 1
            print("\n  ERROR:", e)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
