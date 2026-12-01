# Mera Watermark Remover

Free, offline remover for the visible Gemini / Veo sparkle watermark on **images and videos**.
Local web app + command line. No API, no upload, no account.

## Start (full steps for Mac and Windows: open `docs/Setup-Guide.docx`)
- **Mac:** double-click `Start Mera Watermark Remover.command`  (first time: right-click, Open, Open)
- **Windows:** install Python 3.12 from python.org (tick "Add python.exe to PATH"), then double-click `Start Mera Watermark Remover.bat`
- It opens http://127.0.0.1:5056 . The first run installs what it needs (a few minutes, internet needed once).
- Linux: `bash start.sh`

## Use
1. Drop images / videos (or paste file paths for big videos).
2. If the watermark is found it starts by itself. If not, draw a box around it and press **Remove inside my box** (inpaint).
3. Download. Results are also saved in the `output` folder as `<name>_clean.<ext>`.

## Command line
    python remove.py photo.png clip.mp4
    python remove.py clip.mp4 --mode inpaint
    python remove.py clip.mp4 --region 1100,600,120,100
    python remove.py learn some_folder_of_gemini_images

## How it works
- Images: finds the sparkle (template match, 28-112 px, bottom-right) and reverses the blend exactly:
  `original = (pixel - alpha*255) / (1 - alpha)`. If a trace is still visible it inpaints that spot instead.
- Videos: learns the watermark from the video itself (it is the only thing that never moves), rebuilds just the
  small corner patch frame by frame and lays it back over the untouched original. Audio is copied, not re-encoded.
- Newer Gemini layouts: `learn` (or the "Teach it" box) learns a new logo from 6+ of your own images.

## Limits (be aware)
- Only the **visible** logo is removed. Google's invisible SynthID watermark stays in the file.
- Works on the bottom-right sparkle. The old "Veo" text mark and other positions need the draw-a-box inpaint mode.
- Heavy compression or a logo sitting over very busy / very bright areas can leave a faint trace.
- Videos are re-encoded (H.264, quality 14) so the file size and bits change slightly.
- Rotated phone videos are not supported. Variable-frame-rate videos can drift.

## Credits
The two reference alpha maps in `assets/` come from MIT-licensed open-source work
(journey-ad/gemini-watermark-remover, based on AllenK's GeminiWatermarkTool). See `assets/THIRD_PARTY_NOTICES.txt`.
Tell clients when media is AI-generated, whatever the watermark says.

## License
MIT. See [LICENSE](LICENSE). The two reference maps in `assets/` are third-party MIT work, see `assets/THIRD_PARTY_NOTICES.txt`.
Built by **Vigyapan Waale**.
