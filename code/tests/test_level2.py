"""Level 2 verification tests for multimodal VLM media inspection and caching."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from config import CACHE_DIR, DATASET_DIR
from data_store import DataStore
from llm_client import GeminiClient, UsageLedger
from media_analyzer import (
    DEFAULT_CREATIVE_CACHE_PATH,
    MediaAnalyzer,
    extract_video_audio_mp3,
    extract_video_frames,
    load_image_bytes,
    parse_media_paths,
    probe_video_metadata,
)
from tools import inspect_creative_media


def test_all_ads_media_paths_resolve_cleanly() -> None:
    ds = DataStore()
    seen_ads = 0
    for cid in [f"campaign_{i:02d}" for i in range(1, 31)]:
        for ad in ds.get_campaign_ads(cid):
            seen_ads += 1
            paths = parse_media_paths(ad["media_path"] or "")
            for p in paths:
                assert p.exists(), f"{ad['ad_id']} missing {p}"
    assert seen_ads == 221


def test_carousel_and_video_extraction_primitives() -> None:
    ds = DataStore()
    ads = ds.get_ads_by_ids(["ad_103", "ad_13", "ad_188"])

    carousel_paths = parse_media_paths(ads["ad_103"]["media_path"])
    assert len(carousel_paths) == 3

    video_paths = parse_media_paths(ads["ad_13"]["media_path"])
    assert len(video_paths) == 1
    vmeta = probe_video_metadata(video_paths[0])
    assert vmeta["duration_s"] > 5.0
    assert vmeta["has_audio"] is True

    frames = extract_video_frames(
        video_paths[0],
        segment_windows_ms=[(0, 3000), (3000, 4000), (4000, 7800)],
        max_frames=8,
    )
    assert len(frames) >= 4
    assert all(len(jpg) > 1000 for _, jpg in frames)

    audio_mp3 = extract_video_audio_mp3(video_paths[0])
    assert audio_mp3 is not None and len(audio_mp3) > 1000

    img_path = parse_media_paths(ads["ad_188"]["media_path"])[0]
    with Image.open(img_path) as full_im:
        fw, fh = full_im.size
    crop_bytes, (cw, ch) = load_image_bytes(img_path, crop_top_pct=76.0)
    assert len(crop_bytes) > 1000
    assert ch < fh
    assert abs((ch / fh) - 0.76) < 0.05


def test_cached_spot_checks_and_live_crop_tool() -> None:
    assert DEFAULT_CREATIVE_CACHE_PATH.exists()
    cache = json.loads(DEFAULT_CREATIVE_CACHE_PATH.read_text(encoding="utf-8"))
    assert len(cache) >= 5

    ledger = UsageLedger()
    client = GeminiClient(ledger=ledger)
    analyzer = MediaAnalyzer(client=client, cache_path=DEFAULT_CREATIVE_CACHE_PATH)

    # Cached video check (0 new LLM calls)
    ad13 = inspect_creative_media("ad_13", analyzer=analyzer)
    assert ad13["media_analysis"]["media_type"] == "video"
    timeline_str = json.dumps(ad13["media_analysis"]["timeline_segments"]).lower()
    assert "order ahead" in timeline_str
    assert "pick" in timeline_str
    assert ledger.summarize()["total_calls"] == 0

    # Cached carousel check (0 new LLM calls)
    ad103 = inspect_creative_media("ad_103", analyzer=analyzer)
    assert ad103["media_analysis"]["media_type"] == "carousel"
    assert len(ad103["media_analysis"]["carousel_slides"]) == 3
    assert ledger.summarize()["total_calls"] == 0

    # Live focused crop check on ad_188 (1 LLM call)
    crop_check = inspect_creative_media(
        "ad_188",
        focus_question="Does any street address remain visible in this cropped view? Answer clearly.",
        crop_top_pct=76.0,
        analyzer=analyzer,
    )
    ans = crop_check["live_focused_inspection"]["answer"].lower()
    assert "no" in ans
    assert ledger.summarize()["total_calls"] == 1
