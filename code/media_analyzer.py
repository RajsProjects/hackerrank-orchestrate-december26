"""Multimodal VLM creative inspection and persistent cache for .jpg, carousel, and .mp4 ads."""

from __future__ import annotations

import argparse
import io
import json
import shutil
import sqlite3
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal

from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field

from config import CACHE_DIR, DATASET_DIR, SQLITE_FILES, AppConfig
from data_store import DataStore, get_default_store
from llm_client import GeminiClient, UsageLedger

DEFAULT_CREATIVE_CACHE_PATH = CACHE_DIR / "creative_index.json"


class OnScreenTextItem(BaseModel):
    text: str
    location_or_region: str = ""
    approx_vertical_pct: str = ""
    timestamp_range: str = ""


class VideoTimelineSegment(BaseModel):
    start_time: str
    end_time: str
    visual_and_audio_description: str
    cta_or_offer_shown: str = ""


class CarouselSlideItem(BaseModel):
    slide_number: int
    description: str
    on_screen_text: list[str] = Field(default_factory=list)


class MediaAnalysis(BaseModel):
    media_type: Literal["image", "carousel", "video", "text_only"]
    summary: str
    opening_hook: str
    visual_elements: list[str] = Field(default_factory=list)
    on_screen_text: list[OnScreenTextItem] = Field(default_factory=list)
    audio_transcript_or_notes: str = ""
    timeline_segments: list[VideoTimelineSegment] = Field(default_factory=list)
    carousel_slides: list[CarouselSlideItem] = Field(default_factory=list)
    offer_and_incentive_details: list[str] = Field(default_factory=list)
    notable_quality_or_compliance_details: list[str] = Field(default_factory=list)


def parse_media_paths(media_path_raw: str) -> list[Path]:
    """Split newline-separated ad media paths and resolve them under DATASET_DIR."""
    if not media_path_raw:
        return []
    paths: list[Path] = []
    for line in media_path_raw.splitlines():
        rel = line.strip()
        if not rel:
            continue
        p = DATASET_DIR / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing media asset: {p}")
        paths.append(p)
    return paths


def _format_ts(seconds: float) -> str:
    mins = int(seconds // 60)
    secs = seconds - mins * 60
    if abs(secs - round(secs)) < 0.05:
        return f"{mins:02d}:{int(round(secs)):02d}"
    return f"{mins:02d}:{secs:04.1f}"


def probe_video_metadata(video_path: Path) -> dict[str, Any]:
    """Inspect duration, dimensions, and audio presence using ffprobe (cv2 fallback)."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        res = subprocess.run(
            [
                ffprobe,
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(video_path),
            ],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and res.stdout.strip():
            info = json.loads(res.stdout)
            streams = info.get("streams", [])
            v_stream = next((s for s in streams if s.get("codec_type") == "video"), {})
            has_audio = any(s.get("codec_type") == "audio" for s in streams)
            duration = float(info.get("format", {}).get("duration") or v_stream.get("duration") or 0.0)
            return {
                "duration_s": round(duration, 3),
                "width": int(v_stream.get("width") or 0),
                "height": int(v_stream.get("height") or 0),
                "has_audio": has_audio,
            }

    try:
        import cv2  # type: ignore

        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        cap.release()
        return {
            "duration_s": round(frames / fps, 3) if fps > 0 else 0.0,
            "width": w,
            "height": h,
            "has_audio": None,
        }
    except Exception:
        return {"duration_s": 0.0, "width": 0, "height": 0, "has_audio": None}


def _select_timestamps(
    duration_s: float,
    segment_windows_ms: list[tuple[int, int]] | None = None,
    max_frames: int = 8,
) -> list[float]:
    if duration_s <= 0:
        return [0.0]
    pts: set[float] = {0.2, min(1.5, max(0.2, duration_s * 0.1)), max(0.0, duration_s - 0.3)}
    if segment_windows_ms:
        for start_ms, end_ms in segment_windows_ms:
            s = max(0.0, min(duration_s - 0.05, start_ms / 1000.0 + 0.15))
            mid = max(0.0, min(duration_s - 0.05, ((start_ms + end_ms) / 2.0) / 1000.0))
            pts.add(round(s, 2))
            pts.add(round(mid, 2))

    # Fill evenly across video duration up to max_frames.
    sorted_pts = sorted(pts)
    if len(sorted_pts) < max_frames:
        step = duration_s / max(2, max_frames - 1)
        for i in range(max_frames):
            t = round(min(duration_s - 0.1, i * step), 2)
            # Avoid clustering frames closer than 0.6s.
            if all(abs(t - p) >= 0.6 for p in sorted_pts):
                sorted_pts.append(t)
                sorted_pts.sort()
            if len(sorted_pts) >= max_frames:
                break

    # Thin down if segment boundaries exceeded max_frames.
    if len(sorted_pts) > max_frames:
        idxs = [round(i * (len(sorted_pts) - 1) / (max_frames - 1)) for i in range(max_frames)]
        sorted_pts = [sorted_pts[idx] for idx in sorted(set(idxs))]
    return sorted_pts


def extract_video_frames(
    video_path: Path,
    *,
    timestamps_s: list[float] | None = None,
    segment_windows_ms: list[tuple[int, int]] | None = None,
    max_frames: int = 8,
    max_width: int = 768,
) -> list[tuple[float, bytes]]:
    """Extract JPEG keyframes at exact timestamps via ffmpeg (cv2 fallback)."""
    meta = probe_video_metadata(video_path)
    duration_s = float(meta["duration_s"] or 0.0)
    targets = timestamps_s or _select_timestamps(
        duration_s, segment_windows_ms=segment_windows_ms, max_frames=max_frames
    )

    ffmpeg = shutil.which("ffmpeg")
    frames: list[tuple[float, bytes]] = []
    if ffmpeg:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            for idx, ts in enumerate(targets):
                out_jpg = tmp / f"frame_{idx:02d}.jpg"
                cmd = [
                    ffmpeg,
                    "-y",
                    "-ss",
                    f"{max(0.0, ts):.3f}",
                    "-i",
                    str(video_path),
                    "-frames:v",
                    "1",
                    "-vf",
                    f"scale='min({max_width},iw)':-2",
                    "-q:v",
                    "3",
                    str(out_jpg),
                ]
                res = subprocess.run(cmd, capture_output=True)
                if res.returncode == 0 and out_jpg.exists():
                    frames.append((ts, out_jpg.read_bytes()))
        if frames:
            return frames

    import cv2  # type: ignore

    cap = cv2.VideoCapture(str(video_path))
    for ts in targets:
        cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
        ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]
        if w > max_width:
            scale = max_width / float(w)
            frame = cv2.resize(frame, (max_width, int(h * scale)))
        ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if ok_enc:
            frames.append((ts, buf.tobytes()))
    cap.release()
    return frames


def extract_video_audio_mp3(video_path: Path) -> bytes | None:
    """Extract a lightweight mono MP3 audio track via ffmpeg if audio stream exists."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    with tempfile.TemporaryDirectory() as tmpdir:
        out_mp3 = Path(tmpdir) / "audio.mp3"
        res = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(video_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-b:a",
                "32k",
                str(out_mp3),
            ],
            capture_output=True,
        )
        if res.returncode == 0 and out_mp3.exists() and out_mp3.stat().st_size > 0:
            return out_mp3.read_bytes()
    return None


def load_image_bytes(
    image_path: Path,
    *,
    crop_top_pct: float | None = None,
    max_width: int = 1280,
) -> tuple[bytes, tuple[int, int]]:
    """Load JPEG bytes, optionally cropping to the top N% of the image height."""
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        w, h = img.size
        if crop_top_pct is not None and 0 < crop_top_pct < 100:
            crop_h = max(1, int(round(h * (crop_top_pct / 100.0))))
            img = img.crop((0, 0, w, crop_h))
            w, h = img.size
        if w > max_width:
            scale = max_width / float(w)
            img = img.resize((max_width, max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
            w, h = img.size
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        return buf.getvalue(), (w, h)


def _all_video_segments_by_ad(store: DataStore) -> dict[str, list[tuple[int, int]]]:
    """Collect tracked segment windows per ad_id so keyframes align with video_segment_metrics."""
    with sqlite3.connect(f"file:{SQLITE_FILES['delivery_report'].as_posix()}?mode=ro", uri=True) as cd:
        deliv_to_ad = dict(cd.execute("SELECT delivery_id, ad_id FROM delivery_report").fetchall())
    with sqlite3.connect(f"file:{SQLITE_FILES['video_segment_metrics'].as_posix()}?mode=ro", uri=True) as cv:
        rows = cv.execute(
            "SELECT delivery_id, segment_start_ms, segment_end_ms FROM video_segment_metrics"
        ).fetchall()
    by_ad: dict[str, set[tuple[int, int]]] = {}
    for did, s_ms, e_ms in rows:
        aid = deliv_to_ad.get(did)
        if aid:
            by_ad.setdefault(aid, set()).add((int(s_ms), int(e_ms)))
    return {aid: sorted(vals) for aid, vals in by_ad.items()}


class MediaAnalyzer:
    """Multimodal VLM creative inspector with persistent per-media-key JSON cache."""

    def __init__(
        self,
        *,
        config: AppConfig | None = None,
        client: GeminiClient | None = None,
        store: DataStore | None = None,
        cache_path: Path = DEFAULT_CREATIVE_CACHE_PATH,
    ) -> None:
        self.config = config or AppConfig()
        self.store = store or get_default_store()
        self.client = client
        self.cache_path = cache_path
        self._lock = threading.Lock()
        self._cache: dict[str, dict[str, Any]] = self._load_cache()

    def _get_client(self) -> GeminiClient:
        if self.client is None:
            self.client = GeminiClient(config=self.config)
        return self.client

    def _load_cache(self) -> dict[str, dict[str, Any]]:
        if not self.cache_path.exists():
            return {}
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._cache, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.cache_path)

    def _get_ad_record(self, ad_id: str) -> dict[str, Any]:
        ads = self.store.get_ads_by_ids([ad_id])
        if ad_id not in ads:
            raise KeyError(f"Unknown ad_id: {ad_id}")
        return ads[ad_id]

    def analyze_media_key(
        self,
        media_path_key: str,
        *,
        brand: str = "",
        sample_copy: str = "",
        sample_cta: str = "",
        segment_windows_ms: list[tuple[int, int]] | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Inspect and cache a unique media asset (single image, carousel, or mp4 video)."""
        norm_key = "\n".join(line.strip() for line in media_path_key.splitlines() if line.strip())
        if not norm_key:
            return {
                "media_path_key": "",
                "media_files": [],
                "analysis": MediaAnalysis(
                    media_type="text_only",
                    summary="Text-only creative with no attached image or video asset.",
                    opening_hook=sample_copy[:160] if sample_copy else "Text-only ad.",
                ).model_dump(),
            }

        with self._lock:
            if not force and norm_key in self._cache:
                return self._cache[norm_key]

        paths = parse_media_paths(norm_key)
        parts: list[Any] = []
        meta_files: list[dict[str, Any]] = []

        is_video = len(paths) == 1 and paths[0].suffix.lower() == ".mp4"
        if is_video:
            vpath = paths[0]
            vmeta = probe_video_metadata(vpath)
            meta_files.append({"path": str(vpath.relative_to(DATASET_DIR).as_posix()), **vmeta})
            frames = extract_video_frames(vpath, segment_windows_ms=segment_windows_ms, max_frames=10)
            audio_mp3 = extract_video_audio_mp3(vpath) if vmeta.get("has_audio") else None

            seg_hint = ""
            if segment_windows_ms:
                labels = [f"{_format_ts(s/1000)}-{_format_ts(e/1000)}" for s, e in segment_windows_ms]
                seg_hint = f"Tracked video_segment_metrics intervals: {', '.join(labels)}."

            prompt = (
                "Inspect this marketing video ad thoroughly for a media buying & creative team.\n"
                f"Brand context: {brand or 'Unknown'}.\n"
                f"Video duration: {vmeta.get('duration_s')}s, has_audio: {vmeta.get('has_audio')}. {seg_hint}\n"
                "Attached are timestamp-labeled keyframes (and the extracted audio track when present).\n"
                "Be 100% factual and exact:\n"
                "- Report exact scene changes and timestamps (MM:SS or MM:SS.d) from 00:00 to end.\n"
                "- Transcribe or accurately summarize any spoken audio/voiceover and ALL on-screen text/UI/prices/offers.\n"
                "- State clearly what appears in the opening 00:00-00:03 hook vs later scenes (product demo, app UI, pickup selector, price, etc.).\n"
                "- Do not hallucinate details that aren't visible or audible."
            )
            parts.append(prompt)
            if audio_mp3:
                parts.append("[Extracted Video Audio Track]")
                parts.append(types.Part.from_bytes(data=audio_mp3, mime_type="audio/mp3"))
            for ts, jpg in frames:
                parts.append(f"[Keyframe at timestamp {_format_ts(ts)}]")
                parts.append(types.Part.from_bytes(data=jpg, mime_type="image/jpeg"))
        else:
            media_kind = "carousel" if len(paths) > 1 else "image"
            prompt = (
                f"Inspect this marketing {media_kind} creative thoroughly for a media buying & creative team.\n"
                f"Brand context: {brand or 'Unknown'}.\n"
                "Be 100% factual and exhaustive:\n"
                "- Describe every visual subject, exact item/cup/person count, setting, and product shown.\n"
                "- Transcribe EVERY visible on-screen text, headline, badge, store address, URL, price, discount, or bundled offer.\n"
                "- For any text/address/badge/footer, estimate its vertical position (`approx_vertical_pct`, e.g. 'top 10%', 'bottom 20% / 80%-95% from top') so placement-crop questions can be verified.\n"
                "- If multiple slides exist, describe each slide in order."
            )
            parts.append(prompt)
            for idx, ipath in enumerate(paths, start=1):
                img_bytes, (w, h) = load_image_bytes(ipath)
                meta_files.append(
                    {
                        "path": str(ipath.relative_to(DATASET_DIR).as_posix()),
                        "width": w,
                        "height": h,
                        "slide": idx,
                    }
                )
                if len(paths) > 1:
                    parts.append(f"[Carousel Slide {idx}]")
                parts.append(types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"))

        resp, used_model = self._get_client().generate(
            contents=parts,
            models=self.config.vlm_models,
            role="vlm_index",
            case_id=norm_key[:64],
            response_mime_type="application/json",
            response_schema=MediaAnalysis,
        )
        parsed = MediaAnalysis.model_validate_json(resp.text)
        entry = {
            "media_path_key": norm_key,
            "media_files": meta_files,
            "model": used_model,
            "analysis": parsed.model_dump(),
        }
        with self._lock:
            self._cache[norm_key] = entry
            self._save_cache()
        return entry

    def build_creative_index(
        self,
        *,
        ad_ids: list[str] | None = None,
        max_workers: int = 2,
        force: bool = False,
    ) -> dict[str, Any]:
        """Inspect and cache all unique media assets (or a target subset of ad_ids)."""
        with sqlite3.connect(f"file:{SQLITE_FILES['ads'].as_posix()}?mode=ro", uri=True) as conn:
            conn.row_factory = sqlite3.Row
            rows = [dict(r) for r in conn.execute("SELECT * FROM ads ORDER BY ad_id").fetchall()]

        if ad_ids is not None:
            wanted = set(ad_ids)
            rows = [r for r in rows if r["ad_id"] in wanted]

        segs_by_ad = _all_video_segments_by_ad(self.store)
        by_media_key: dict[str, dict[str, Any]] = {}
        for r in rows:
            norm_key = "\n".join(ln.strip() for ln in (r["media_path"] or "").splitlines() if ln.strip())
            if not norm_key:
                continue
            item = by_media_key.setdefault(
                norm_key,
                {
                    "media_path_key": norm_key,
                    "brand": r["brand"],
                    "sample_copy": r.get("ad_copy") or "",
                    "sample_cta": r.get("cta") or "",
                    "segment_windows_ms": set(),
                },
            )
            for win in segs_by_ad.get(r["ad_id"], []):
                item["segment_windows_ms"].add(win)

        pending = [
            v
            for k, v in by_media_key.items()
            if force or k not in self._cache
        ]
        results: dict[str, Any] = {}
        if pending:
            with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
                futs = {
                    pool.submit(
                        self.analyze_media_key,
                        item["media_path_key"],
                        brand=item["brand"],
                        sample_copy=item["sample_copy"],
                        sample_cta=item["sample_cta"],
                        segment_windows_ms=sorted(item["segment_windows_ms"]) or None,
                        force=force,
                    ): item["media_path_key"]
                    for item in pending
                }
                for fut in as_completed(futs):
                    key = futs[fut]
                    results[key] = fut.result()

        return {
            "total_unique_media_keys": len(by_media_key),
            "newly_analyzed": len(pending),
            "cached_total": len(self._cache),
            "cache_path": str(self.cache_path),
        }

    def inspect_creative(
        self,
        ad_id: str,
        *,
        focus_question: str | None = None,
        timestamp_range_ms: tuple[int, int] | None = None,
        crop_top_pct: float | None = None,
    ) -> dict[str, Any]:
        """Return full creative details (text + cached VLM inspection + optional live focused check)."""
        ad = self._get_ad_record(ad_id)
        segs_by_ad = _all_video_segments_by_ad(self.store)
        norm_key = "\n".join(ln.strip() for ln in (ad["media_path"] or "").splitlines() if ln.strip())

        cached_entry = self.analyze_media_key(
            norm_key,
            brand=ad.get("brand") or "",
            sample_copy=ad.get("ad_copy") or "",
            sample_cta=ad.get("cta") or "",
            segment_windows_ms=segs_by_ad.get(ad_id) or None,
            force=False,
        )

        out: dict[str, Any] = {
            "ad_id": ad["ad_id"],
            "campaign_id": ad["campaign_id"],
            "ad_source": ad["ad_source"],
            "brand": ad["brand"],
            "ad_copy": ad["ad_copy"],
            "cta": ad["cta"],
            "media_path": ad["media_path"],
            "media_analysis": cached_entry["analysis"],
            "media_files": cached_entry["media_files"],
        }

        if norm_key and (focus_question or timestamp_range_ms is not None or crop_top_pct is not None):
            out["live_focused_inspection"] = self._run_focused_inspection(
                ad=ad,
                paths=parse_media_paths(norm_key),
                focus_question=focus_question,
                timestamp_range_ms=timestamp_range_ms,
                crop_top_pct=crop_top_pct,
            )

        return out

    def _run_focused_inspection(
        self,
        *,
        ad: dict[str, Any],
        paths: list[Path],
        focus_question: str | None,
        timestamp_range_ms: tuple[int, int] | None,
        crop_top_pct: float | None,
    ) -> dict[str, Any]:
        parts: list[Any] = []
        q_text = focus_question or "Verify the visual details, text, and framing in this cropped/windowed view."
        parts.append(
            f"Focused creative check for {ad['ad_id']} ({ad['brand']}).\n"
            f"Ad copy: {ad.get('ad_copy')!r}, CTA: {ad.get('cta')!r}.\n"
            f"Question: {q_text}\n"
            "Answer strictly from what is visible/audible in the attached frames/clip."
        )

        is_video = len(paths) == 1 and paths[0].suffix.lower() == ".mp4"
        if is_video:
            vpath = paths[0]
            if timestamp_range_ms is not None:
                s_s, e_s = timestamp_range_ms[0] / 1000.0, timestamp_range_ms[1] / 1000.0
                mid = (s_s + e_s) / 2.0
                targets = sorted({round(s_s + 0.05, 2), round(mid, 2), round(max(s_s, e_s - 0.05), 2)})
            else:
                targets = None
            frames = extract_video_frames(vpath, timestamps_s=targets, max_frames=6)
            audio_mp3 = extract_video_audio_mp3(vpath)
            if audio_mp3:
                parts.append("[Extracted Video Audio Track]")
                parts.append(types.Part.from_bytes(data=audio_mp3, mime_type="audio/mp3"))
            for ts, jpg in frames:
                parts.append(f"[Frame at {_format_ts(ts)}]")
                parts.append(types.Part.from_bytes(data=jpg, mime_type="image/jpeg"))
        else:
            for idx, ipath in enumerate(paths, start=1):
                img_bytes, (w, h) = load_image_bytes(ipath, crop_top_pct=crop_top_pct)
                label = (
                    f"[Slide {idx}, cropped to top {crop_top_pct}% ({w}x{h})]"
                    if crop_top_pct is not None
                    else f"[Slide {idx} ({w}x{h})]"
                )
                parts.append(label)
                parts.append(types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"))

        resp, used_model = self._get_client().generate(
            contents=parts,
            models=self.config.vlm_models,
            role="vlm_focused",
            case_id=ad["ad_id"],
        )
        return {
            "model": used_model,
            "crop_top_pct": crop_top_pct,
            "timestamp_range_ms": list(timestamp_range_ms) if timestamp_range_ms else None,
            "answer": (resp.text or "").strip(),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or inspect VLM creative index.")
    parser.add_argument("--build-index", action="store_true", help="Analyze and cache all 80 media assets.")
    parser.add_argument("--force", action="store_true", help="Re-analyze even if cached.")
    parser.add_argument("--workers", type=int, default=2, help="Max concurrent VLM workers.")
    parser.add_argument("--ad-id", type=str, help="Inspect a single ad_id.")
    args = parser.parse_args()

    ledger = UsageLedger()
    cfg = AppConfig()
    client = GeminiClient(config=cfg, ledger=ledger)
    analyzer = MediaAnalyzer(config=cfg, client=client)

    if args.build_index:
        summary = analyzer.build_creative_index(max_workers=args.workers, force=args.force)
        print(json.dumps({"index_summary": summary, "usage": ledger.summarize()}, indent=2))
    elif args.ad_id:
        res = analyzer.inspect_creative(args.ad_id)
        print(json.dumps({"creative": res, "usage": ledger.summarize()}, indent=2, ensure_ascii=False))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
