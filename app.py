"""Mera Watermark Remover: local web app.   python app.py   ->  http://127.0.0.1:5056"""
from __future__ import annotations

import argparse
import queue
import threading
import time
import uuid
from pathlib import Path

from flask import Flask, Response, abort, jsonify, request, send_file, send_from_directory

import core

HERE = Path(__file__).resolve().parent
UPLOADS = HERE / "work" / "uploads"
UPLOADS.mkdir(parents=True, exist_ok=True)

app = Flask(__name__, static_folder=str(HERE / "static"))
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 ** 3
JOBS = {}
Q = queue.Queue()


def public(j):
    keys = ("id", "name", "kind", "status", "progress", "message", "detect", "report", "crop", "auto")
    return {k: j.get(k) for k in keys}


def worker():
    while True:
        jid, action, opts = Q.get()
        job = JOBS.get(jid)
        if not job or job["status"] == "cancelled":
            continue
        try:
            if action == "analyse":
                job.update(status="analysing", message="Looking for the watermark")
                info = core.analyse(job["src"])
                job["detect"] = {k: info.get(k) for k in ("found", "score", "method", "box", "width", "height")}
                try:
                    _, x0, y0, cw, ch = core.crop_preview(job["src"])
                    job["crop"] = [x0, y0, cw, ch]
                except Exception:
                    job["crop"] = None
                if info["found"]:
                    job.update(status="ready", message="Watermark found (%s, match %.2f)" % (info["method"], info["score"]))
                    if job.get("auto"):
                        job.update(status="queued", message="Queued", opts={})
                        Q.put((jid, "process", {}))
                else:
                    job.update(status="needs_region",
                               message="No known watermark found. Draw a box around it, then press Remove.")
            else:
                job.update(status="running", progress=1, message="Starting", opts=opts)

                def prog(p, m=""):
                    job["progress"], job["message"] = round(float(p), 1), m

                job["report"] = core.remove(job["src"], job["out"], opts, prog, lambda: job["cancel"])
                job.update(status="done", progress=100, message="Done")
        except core.Cancelled:
            job.update(status="cancelled", message="Cancelled")
        except core.NotFound as e:
            job.update(status="needs_region", message=str(e), progress=0)
        except Exception as e:  # noqa
            job.update(status="error", message=str(e))


threading.Thread(target=worker, daemon=True).start()


def add_job(path, name, auto):
    kind = core.kind_of(name)
    if not kind:
        return None
    jid = uuid.uuid4().hex[:10]
    job = {"id": jid, "name": name, "kind": kind, "src": str(path), "out": str(core.unique_out(name)),
           "status": "queued", "progress": 0, "message": "Queued", "cancel": False, "created": time.time(),
           "auto": auto, "detect": None, "report": None, "crop": None}
    JOBS[jid] = job
    Q.put((jid, "analyse", {}))
    return job


@app.get("/")
def index():
    return send_from_directory(str(HERE / "static"), "index.html")


@app.post("/api/upload")
def api_upload():
    auto = request.form.get("auto", "1") == "1"
    out = []
    for f in request.files.getlist("files"):
        name = Path(f.filename).name
        if not core.kind_of(name):
            continue
        dest = UPLOADS / (uuid.uuid4().hex[:8] + "_" + name)
        f.save(str(dest))
        j = add_job(dest, name, auto)
        if j:
            out.append(public(j))
    if not out:
        return jsonify({"error": "Add PNG / JPG / WebP images or MP4 / MOV / WebM videos."}), 400
    return jsonify(out)


@app.post("/api/path")
def api_path():
    """Use a file already on this computer (best for big videos, nothing is copied)."""
    data = request.get_json(force=True)
    auto = bool(data.get("auto", True))
    out = []
    for line in str(data.get("paths", "")).splitlines():
        p = Path(line.strip().strip('"').strip("'")).expanduser()
        if p.is_file() and core.kind_of(p.name):
            out.append(public(add_job(p, p.name, auto)))
    if not out:
        return jsonify({"error": "No usable image or video file found at that path."}), 400
    return jsonify(out)


@app.get("/api/jobs")
def api_jobs():
    return jsonify([public(j) for j in sorted(JOBS.values(), key=lambda j: -j["created"])])


@app.get("/api/crop/<jid>")
def api_crop(jid):
    job = JOBS.get(jid) or abort(404)
    data, *_ = core.crop_preview(job["src"])
    return Response(data, mimetype="image/jpeg")


@app.post("/api/jobs/<jid>/start")
def api_start(jid):
    job = JOBS.get(jid) or abort(404)
    if job["status"] in ("queued", "running", "analysing"):
        return jsonify(public(job))
    data = request.get_json(silent=True) or {}
    opts = {"mode": data.get("mode", "auto")}
    if data.get("region"):
        opts["region"] = [int(v) for v in data["region"]]
    job.update(status="queued", message="Queued", progress=0, cancel=False, report=None)
    Q.put((jid, "process", opts))
    return jsonify(public(job))


@app.post("/api/jobs/<jid>/cancel")
def api_cancel(jid):
    job = JOBS.get(jid) or abort(404)
    job["cancel"] = True
    if job["status"] in ("queued", "ready", "needs_region", "analysing"):
        job["status"] = "cancelled"
    return jsonify(public(job))


@app.get("/download/<jid>")
def download(jid):
    job = JOBS.get(jid) or abort(404)
    if job["status"] != "done":
        abort(404)
    return send_file(job["out"], as_attachment=True)


@app.post("/api/learn")
def api_learn():
    paths = []
    for f in request.files.getlist("files"):
        dest = UPLOADS / ("learn_" + uuid.uuid4().hex[:8] + "_" + Path(f.filename).name)
        f.save(str(dest))
        paths.append(dest)
    try:
        return jsonify({"message": core.learn_profile(paths)})
    except Exception as e:  # noqa
        return jsonify({"error": str(e)}), 400
    finally:
        for p in paths:
            try:
                p.unlink()
            except Exception:
                pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 lets your team on the same Wi-Fi use it")
    ap.add_argument("--port", type=int, default=5056)
    a = ap.parse_args()
    print("Mera Watermark Remover running -> http://%s:%d" % ("127.0.0.1" if a.host == "0.0.0.0" else a.host, a.port))
    app.run(host=a.host, port=a.port, threaded=True)
