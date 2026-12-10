from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
VIEWER = ROOT / "viewer" / "dist" / "index.html"
ARGS = ["--ignore-gpu-blocklist", "--enable-unsafe-swiftshader", "--hide-scrollbars"]
# Hardware WebGL through ANGLE/Metal; ~10x faster than SwiftShader for 4K supersampled frames.
GPU_ARGS = ["--ignore-gpu-blocklist", "--use-angle=metal", "--enable-gpu", "--hide-scrollbars"]
# sRGB frames -> bt709 limited-range YUV, tagged so browsers don't shift the colours.
BT709 = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
TO_YUV = (
    "scale=out_color_matrix=bt709:out_range=tv:flags=lanczos+accurate_rnd+full_chroma_int,"
    "format=yuv420p"
)
DESCRIPTION = """\
Render the 3-D viewer headlessly: verification screenshots and the README hero media.

    uv run --group media python scripts/capture.py shots   # docs/figures/viewer_*.png
    uv run --group media python scripts/capture.py hero    # docs/media/hero.{gif,mp4,webm}

Hero media: hero.mp4 is H.264, hero.webm is AV1, hero.gif is the README preview.

Video is rendered at --supersample x the output size and downscaled with Lanczos, so edges
and HUD text stay clean. Pass --gpu to render with hardware WebGL (Metal) instead of SwiftShader.

Both modes fail if the page logs a console error or throws.
"""


def open_viewer(
    pw, width: int, height: int, scale: float = 1.0, gpu: bool = False
) -> tuple[Page, list[str]]:
    browser = (
        pw.chromium.launch(channel="chromium", args=GPU_ARGS)
        if gpu
        else pw.chromium.launch(args=ARGS)
    )
    page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=scale)
    errors: list[str] = []
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(VIEWER.as_uri())
    page.wait_for_function("window.viewer !== undefined")
    page.evaluate("viewer.setPlaying(false)")
    return page, errors


def shots(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        page, errors = open_viewer(pw, 1440, 810)
        names = page.evaluate("viewer.flights")
        t_td = page.evaluate("viewer.touchdownTime()")
        plan = [
            ("viewer_start", 0, "cinematic", 0.4),
            ("viewer_cinematic", 0, "cinematic", 0.35 * t_td),
            ("viewer_final", 0, "cinematic", 0.9 * t_td),
            ("viewer_chase", 0, "chase", 0.62 * t_td),
            ("viewer_pad", 0, "pad", t_td - 1.2),
            ("viewer_touchdown", 0, "cinematic", t_td + 1.0),
            ("viewer_orbit", min(len(names) - 1, 2), "orbit", 0.5 * t_td),
            ("viewer_last_flight", len(names) - 1, "cinematic", 0.8 * t_td),
        ]
        for name, flight, cam, t in plan:
            page.evaluate(
                f"viewer.setFlight({flight}); viewer.setCamera('{cam}'); viewer.renderAt({t})"
            )
            page.evaluate(f"viewer.renderAt({t})")
            page.screenshot(path=str(out / f"{name}.png"))
            print(f"wrote {out.name}/{name}.png")
        assert not errors, f"console errors: {errors}"
        print(f"no console errors; flights: {names}")
        page.context.browser.close()


def hero(
    out: Path, flight: int, fps: int, css: tuple[int, int], size: tuple[int, int], gpu: bool
) -> None:
    """Render the flight once, frame-stepped, into a lossless 1x intermediate; encode from it.

    The page is laid out at the CSS size so the HUD keeps its proportions; the device scale
    factor and the viewer's pixel ratio render each frame at twice the output resolution, and
    ffmpeg downscales it with Lanczos before anything is compressed.
    """
    (cw, ch), (width, height) = css, size
    supersample = 2 * width / cw
    out.mkdir(parents=True, exist_ok=True)
    frames = Path(tempfile.mkdtemp(prefix="pdg_frames_"))
    master = frames / "master.mkv"
    quiet = ["ffmpeg", "-y", "-loglevel", "error"]
    pipe = subprocess.Popen(
        [
            *quiet,
            "-f",
            "image2pipe",
            "-framerate",
            str(fps),
            "-c:v",
            "png",
            "-i",
            "-",
            "-vf",
            f"scale={width}:{height}:flags=lanczos+accurate_rnd+full_chroma_int",
            "-c:v",
            "ffv1",
            "-pix_fmt",
            "bgr0",
            str(master),
        ],
        stdin=subprocess.PIPE,
    )
    with sync_playwright() as pw:
        page, errors = open_viewer(pw, cw, ch, scale=supersample, gpu=gpu)
        page.evaluate(
            f"viewer.setFlight({flight}); viewer.setCamera('cinematic'); viewer.setCapture(true);"
            f" viewer.setPixelRatio({supersample})"
        )
        duration = page.evaluate("viewer.duration()")
        n = int(duration * fps)
        for i in range(n):
            page.evaluate(f"viewer.renderAt({i / fps})")
            pipe.stdin.write(page.screenshot(type="png"))
        assert not errors, f"console errors: {errors}"
        page.context.browser.close()
    pipe.stdin.close()
    assert pipe.wait() == 0, "ffmpeg failed while writing the master"
    print(
        f"rendered {n} frames ({duration:.1f} s of flight) "
        f"at {supersample:g}x {cw}x{ch} -> {width}x{height}"
    )

    mp4, webm, gif = out / "hero.mp4", out / "hero.webm", out / "hero.gif"
    src = ["-i", str(master)]
    subprocess.run(
        [
            *quiet,
            *src,
            "-vf",
            TO_YUV,
            "-c:v",
            "libx264",
            "-preset",
            "slow",
            "-tune",
            "animation",
            "-crf",
            "20",
            "-profile:v",
            "high",
            "-g",
            str(2 * fps),
            *BT709,
            "-movflags",
            "+faststart",
            str(mp4),
        ],
        check=True,
    )
    # AV1 keeps the faint ground grid at ~25% fewer bytes than H.264; libvpx VP9 smears it.
    subprocess.run(
        [
            *quiet,
            *src,
            "-vf",
            TO_YUV,
            "-c:v",
            "libsvtav1",
            "-preset",
            "4",
            "-crf",
            "30",
            "-svtav1-params",
            "tune=0",
            "-g",
            str(2 * fps),
            *BT709,
            str(webm),
        ],
        check=True,
    )
    # README GIF: 5 sampled frames per flight second shown at 10 fps, i.e. 2x speed.
    step = max(1, round(fps / 5))
    vf = f"select='not(mod(n\\,{step}))',setpts=N/10/TB,scale=640:-1:flags=lanczos"
    palette = frames / "palette.png"
    subprocess.run(
        [*quiet, *src, "-vf", f"{vf},palettegen=max_colors=64:stats_mode=diff", str(palette)],
        check=True,
    )
    subprocess.run(
        [
            *quiet,
            *src,
            "-i",
            str(palette),
            "-lavfi",
            f"{vf}[x];[x][1:v]paletteuse=dither=none:diff_mode=rectangle",
            "-r",
            "10",
            str(gif),
        ],
        check=True,
    )
    shutil.rmtree(frames)
    for path in (mp4, webm, gif):
        print(f"wrote {path.relative_to(ROOT)}  {path.stat().st_size / 1e6:.2f} MB")
    assert gif.stat().st_size < 8e6, "hero.gif exceeds 8 MB"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("mode", choices=["shots", "hero"])
    parser.add_argument("--flight", type=int, default=0)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--size", default="1920x1080", help="output video size")
    parser.add_argument(
        "--css-size", default="1280x720", help="page viewport the HUD is laid out at"
    )
    parser.add_argument("--gpu", action="store_true", help="render with hardware WebGL")
    args = parser.parse_args()
    if args.mode == "shots":
        shots(ROOT / "docs" / "figures")
    else:
        w, h = map(int, args.size.split("x"))
        cw, ch = map(int, args.css_size.split("x"))
        assert w * ch == h * cw, "--size and --css-size must share an aspect ratio"
        hero(ROOT / "docs" / "media", args.flight, args.fps, (cw, ch), (w, h), args.gpu)


if __name__ == "__main__":
    main()
