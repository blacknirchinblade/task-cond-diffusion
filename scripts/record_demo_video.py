#!/usr/bin/env python3
"""Record a TaskCondDiff UI demo video using Playwright and export MP4.

Usage example:
  python scripts/record_demo_video.py --run-mode all_tasks --task denoise
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
UPLOAD_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}")


def find_default_image() -> Path | None:
    candidates = [
        PROJECT_ROOT / "datasets/denoise/BSD68",
        PROJECT_ROOT / "datasets/denoise/BSD400",
        PROJECT_ROOT / "datasets/deblur/GoPro",
        PROJECT_ROOT / "datasets/superres/Set5",
        PROJECT_ROOT / "datasets/lowlight/LOL",
        PROJECT_ROOT / "web_ui/static/img",
    ]
    for base in candidates:
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if p.is_file() and p.suffix.lower() in UPLOAD_EXTS:
                return p
    return None


def wait_for_server(health_url: str, timeout_s: int = 120) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=3) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError):
            time.sleep(1.0)
    raise RuntimeError(f"Server did not become ready: {health_url}")


def start_server(port: int, log_path: Path) -> subprocess.Popen:
    cmd = [sys.executable, "web_ui/app.py", "--host", "127.0.0.1", "--port", str(port)]
    _log(f"Starting web server: {' '.join(cmd)}")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logf = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        cwd=PROJECT_ROOT,
        stdout=logf,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return proc


def stop_server(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    if proc.poll() is not None:
        return
    _log("Stopping web server...")
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def wait_for_inference_done(page, run_mode: str, timeout_ms: int) -> None:
    page.wait_for_function(
        """() => {
          const sec = document.querySelector('#resultsSection');
          return !!sec && !sec.classList.contains('hidden');
        }""",
        timeout=timeout_ms,
    )
    if run_mode == "all_tasks":
        page.wait_for_function(
            """() => {
              const sec = document.querySelector('#allTasksSection');
              const cards = document.querySelectorAll('#allTasksGrid .result-task-card');
              return !!sec && !sec.classList.contains('hidden') && cards.length > 0;
            }""",
            timeout=timeout_ms,
        )
    else:
        page.wait_for_function(
            """() => {
              const img = document.querySelector('#outputResult');
              return !!img && !!img.getAttribute('src');
            }""",
            timeout=timeout_ms,
        )


def choose_checkpoint(page, contains: str | None) -> str:
    page.wait_for_function(
        """() => {
          const sel = document.querySelector('#checkpointSelect');
          return !!sel && [...sel.options].some(o => !!o.value);
        }""",
        timeout=120000,
    )
    options = page.eval_on_selector_all(
        "#checkpointSelect option",
        "els => els.map(o => ({value: o.value, text: (o.textContent || '').trim()}))",
    )
    valid = [o for o in options if o.get("value")]
    if not valid:
        raise RuntimeError("No checkpoints were found in UI dropdown.")

    selected = valid[0]
    if contains:
        needle = contains.lower()
        for opt in valid:
            merged = f"{opt.get('value', '')} {opt.get('text', '')}".lower()
            if needle in merged:
                selected = opt
                break

    page.select_option("#checkpointSelect", value=selected["value"])
    _log(f"Selected checkpoint: {selected['value']}")
    return selected["value"]


def convert_to_mp4(webm: Path, mp4: Path) -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        _log("ffmpeg not found on PATH; leaving .webm only.")
        return False
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(webm),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(mp4),
    ]
    _log("Converting webm -> mp4 with ffmpeg...")
    subprocess.run(cmd, check=True)
    return True


def run_recording(args: argparse.Namespace) -> tuple[Path, Path | None]:
    try:
        from playwright.sync_api import sync_playwright
    except Exception as exc:
        raise RuntimeError(
            "Playwright not available. Install with:\n"
            "  pip install playwright\n"
            "  python -m playwright install chromium"
        ) from exc

    image_path = Path(args.image).expanduser().resolve() if args.image else find_default_image()
    if image_path is None or not image_path.exists():
        raise RuntimeError(
            "No input image found. Pass one with --image <path-to-image>."
        )

    out_dir = (PROJECT_ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = args.name or f"taskconddiff_demo_{stamp}"
    webm_path = out_dir / f"{base_name}.webm"
    mp4_path = out_dir / f"{base_name}.mp4"

    server_proc = None
    server_log = out_dir / f"{base_name}_server.log"
    base_url = f"http://127.0.0.1:{args.port}"
    if not args.use_existing_server:
        server_proc = start_server(args.port, server_log)
    try:
        _log("Waiting for server health check...")
        wait_for_server(f"{base_url}/api/health", timeout_s=args.server_timeout)
        _log(f"Using image: {image_path}")

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=args.headless)
            context = browser.new_context(
                viewport={"width": args.width, "height": args.height},
                record_video_dir=str(out_dir),
                record_video_size={"width": args.width, "height": args.height},
            )
            page = context.new_page()

            page.goto(base_url, wait_until="domcontentloaded")
            page.wait_for_timeout(1500)
            if page.locator("a[href='/inference']").count() > 0:
                page.locator("a[href='/inference']").first.click()
            else:
                page.goto(f"{base_url}/inference", wait_until="domcontentloaded")

            page.wait_for_selector("#inferenceForm", timeout=60000)
            choose_checkpoint(page, args.checkpoint_contains)

            page.select_option("#runMode", args.run_mode)
            if args.run_mode == "single":
                page.select_option("#taskSelect", args.task)

            page.select_option("#samplingMethod", args.sampling_method)
            if args.sampling_method == "ddim":
                if args.manual_steps:
                    if page.is_checked("#autoStepsToggle"):
                        page.click("#autoStepsToggle")
                    page.eval_on_selector(
                        "#samplingSteps",
                        "(el, value) => { el.value = value; el.dispatchEvent(new Event('input', {bubbles:true})); }",
                        str(args.steps),
                    )
                else:
                    if not page.is_checked("#autoStepsToggle"):
                        page.click("#autoStepsToggle")

            if args.confidence_adaptive and not page.is_checked("#confidenceAdaptiveToggle"):
                page.click("#confidenceAdaptiveToggle")
            if args.confidence_adaptive:
                page.fill("#confidenceThreshold", str(args.conf_threshold))

            page.set_input_files("#imageInput", str(image_path))
            page.wait_for_timeout(1000)
            page.click("#submitBtn")

            wait_for_inference_done(page, args.run_mode, timeout_ms=args.inference_timeout * 1000)
            page.wait_for_timeout(args.hold_seconds * 1000)

            if args.run_mode == "all_tasks":
                # Switch comparison task once to make demo more expressive.
                page.select_option("#comparisonTaskSelect", "deblur")
                page.wait_for_timeout(1200)
                page.select_option("#comparisonTaskSelect", "lowlight")
                page.wait_for_timeout(1200)

            video = page.video
            page.close()
            context.close()
            browser.close()

            recorded = Path(video.path())
            if recorded != webm_path:
                recorded.replace(webm_path)

        mp4_ok = convert_to_mp4(webm_path, mp4_path)
        return webm_path, mp4_path if mp4_ok else None

    finally:
        if not args.use_existing_server:
            stop_server(server_proc)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record TaskCondDiff UI demo video.")
    parser.add_argument("--port", type=int, default=5000, help="Web UI port")
    parser.add_argument("--use-existing-server", action="store_true", help="Do not start server; use existing one")
    parser.add_argument("--server-timeout", type=int, default=120, help="Seconds to wait for server readiness")
    parser.add_argument("--inference-timeout", type=int, default=900, help="Seconds to wait for inference result")
    parser.add_argument("--image", type=str, default="", help="Path to input image (optional)")
    parser.add_argument("--run-mode", choices=["single", "all_tasks"], default="single")
    parser.add_argument("--task", choices=["denoise", "deblur", "superres", "lowlight"], default="denoise")
    parser.add_argument("--sampling-method", choices=["ddim", "ddpm"], default="ddim")
    parser.add_argument("--manual-steps", action="store_true", help="Disable auto DDIM policy and use --steps")
    parser.add_argument("--steps", type=int, default=100, help="Manual DDIM steps when --manual-steps is set")
    parser.add_argument("--confidence-adaptive", action="store_true", help="Enable confidence-adaptive mode")
    parser.add_argument("--conf-threshold", type=float, default=0.95, help="Confidence threshold")
    parser.add_argument("--checkpoint-contains", type=str, default="", help="Pick checkpoint containing this text")
    parser.add_argument("--name", type=str, default="", help="Output base name (without extension)")
    parser.add_argument("--out-dir", type=str, default="submission_assets/demo_recording", help="Output directory")
    parser.add_argument("--hold-seconds", type=int, default=4, help="How long to keep final result on screen")
    parser.add_argument("--width", type=int, default=1600, help="Video width")
    parser.add_argument("--height", type=int, default=900, help="Video height")
    parser.add_argument("--headless", action="store_true", help="Run browser headless")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        webm, mp4 = run_recording(args)
        _log(f"Recorded demo: {webm}")
        if mp4:
            _log(f"MP4 export: {mp4}")
        return 0
    except Exception as exc:
        _log(f"ERROR: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

