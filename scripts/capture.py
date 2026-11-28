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
DESCRIPTION = """\
Render the 3-D viewer headlessly: verification screenshots and the README hero media.

    uv run --group media python scripts/capture.py shots   # docs/figures/viewer_*.png
    uv run --group media python scripts/capture.py hero    # docs/media/hero.gif + hero.mp4

Both modes fail if the page logs a console error or throws.
"""


def open_viewer(pw, width: int, height: int, scale: float = 1.0) -> tuple[Page, list[str]]:
    browser = pw.chromium.launch(args=ARGS)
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


def hero(out: Path, flight: int, fps: int, width: int, height: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    frames = Path(tempfile.mkdtemp(prefix="pdg_frames_"))
    with sync_playwright() as pw:
        page, errors = open_viewer(pw, width, height)
        page.evaluate(
            f"viewer.setFlight({flight}); viewer.setCamera('cinematic'); viewer.setCapture(true)"
        )
        duration = page.evaluate("viewer.duration()")
        n = int(duration * fps)
        for i in range(n):
            page.evaluate(f"viewer.renderAt({i / fps})")
            page.screenshot(path=str(frames / f"f{i:05d}.png"))
        assert not errors, f"console errors: {errors}"
        page.context.browser.close()
    print(f"rendered {n} frames ({duration:.1f} s of flight)")

    mp4, gif = out / "hero.mp4", out / "hero.gif"
    src = ["-framerate", str(fps), "-i", str(frames / "f%05d.png")]
    quiet = ["ffmpeg", "-y", "-loglevel", "error"]
    subprocess.run(
        [
            *quiet,
            *src,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "20",
            "-movflags",
            "+faststart",
            str(mp4),
        ],
        check=True,
    )
    vf = "select='not(mod(n\\,5))',setpts=N/10/TB,scale=640:-1:flags=lanczos"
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
    for path in (mp4, gif):
        print(f"wrote {path.relative_to(ROOT)}  {path.stat().st_size / 1e6:.2f} MB")
    assert gif.stat().st_size < 8e6, "hero.gif exceeds 8 MB"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("mode", choices=["shots", "hero"])
    parser.add_argument("--flight", type=int, default=0)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--size", default="1280x720")
    args = parser.parse_args()
    if args.mode == "shots":
        shots(ROOT / "docs" / "figures")
    else:
        w, h = map(int, args.size.split("x"))
        hero(ROOT / "docs" / "media", args.flight, args.fps, w, h)


if __name__ == "__main__":
    main()
