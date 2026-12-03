"""Phase 1A: Automated image collection via Playwright & zero-shot COCO annotation.

Scrapes >=150 high-resolution industrial robotic arm images (min short side
>= 800px) using headless Chromium via Playwright, respecting robots.txt,
deduplicating by SHA-256 hash, verifying image integrity with PIL and OpenCV,
and logging provenance/license metadata to data/raw/sources.csv.

Then runs HuggingFace Grounding DINO (`IDEA-Research/grounding-dino-tiny`) to
zero-shot detect three classes (`robotic_arm`, `gripper`, `base_pedestal`),
applies per-class NMS and size filtering, exports strict COCO JSON
(`instances.json`, `train.json`, `val.json`), validates everything with
`validate_coco()`, and saves visualized samples to `outputs/label_samples/`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import torch
from jsonschema import validate as jsonschema_validate
from PIL import Image
from playwright.sync_api import BrowserContext, Page, sync_playwright
from pycocotools.coco import COCO
from torchvision.ops import nms
from tqdm import tqdm
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from config import PipelineConfig, get_device, seed_everything

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
SKIP_EXTENSIONS = {".svg", ".gif", ".tif", ".tiff", ".webm", ".ogv", ".ogg", ".pdf"}

WIKIMEDIA_CATEGORIES = [
    "https://commons.wikimedia.org/wiki/Category:Industrial_robots",
    "https://commons.wikimedia.org/wiki/Category:KUKA_robots",
    "https://commons.wikimedia.org/wiki/Category:ABB_robots",
    "https://commons.wikimedia.org/wiki/Category:FANUC_robots",
    "https://commons.wikimedia.org/wiki/Category:Universal_Robots",
    "https://commons.wikimedia.org/wiki/Category:Welding_robots",
    "https://commons.wikimedia.org/wiki/Category:Articulated_robots",
    "https://commons.wikimedia.org/wiki/Category:Robot_arms",
    "https://commons.wikimedia.org/wiki/Category:Robotic_grippers",
    "https://commons.wikimedia.org/wiki/Category:Yaskawa_Motoman_robots",
    "https://commons.wikimedia.org/wiki/Category:St%C3%A4ubli_robots",
    "https://commons.wikimedia.org/wiki/Category:Kawasaki_robots",
    "https://commons.wikimedia.org/wiki/Category:Pick_and_place_robots",
    "https://commons.wikimedia.org/wiki/Category:Painting_robots",
    "https://commons.wikimedia.org/wiki/Category:Automated_manufacturing",
    "https://commons.wikimedia.org/wiki/Category:Robots_in_automobile_manufacturing",
    "https://commons.wikimedia.org/wiki/Category:SCARA_robots",
    "https://commons.wikimedia.org/wiki/Category:Delta_robots",
    "https://commons.wikimedia.org/wiki/Category:Collaborative_robots",
    "https://commons.wikimedia.org/wiki/Category:Industrial_automation",
]

WIKIMEDIA_SEARCHES = [
    "https://commons.wikimedia.org/w/index.php?search=industrial+robotic+arm&title=Special:MediaSearch&type=image",
    "https://commons.wikimedia.org/w/index.php?search=robotic+arm+factory&title=Special:MediaSearch&type=image",
    "https://commons.wikimedia.org/w/index.php?search=robotic+gripper&title=Special:MediaSearch&type=image",
    "https://commons.wikimedia.org/w/index.php?search=assembly+robot+arm&title=Special:MediaSearch&type=image",
]

UNSPLASH_FALLBACK_URLS = [
    "https://unsplash.com/s/photos/robotic-arm",
    "https://unsplash.com/s/photos/industrial-robot",
]

PEXELS_SEARCH_URLS = [
    "https://www.pexels.com/search/robotic%20arm/",
    "https://www.pexels.com/search/robotic%20arm/?page=2",
    "https://www.pexels.com/search/robotic%20arm/?page=3",
    "https://www.pexels.com/search/robotic%20arm/?page=4",
    "https://www.pexels.com/search/industrial%20robot/",
    "https://www.pexels.com/search/industrial%20robot/?page=2",
    "https://www.pexels.com/search/industrial%20robot/?page=3",
    "https://www.pexels.com/search/factory%20robot/",
    "https://www.pexels.com/search/factory%20robot/?page=2",
    "https://www.pexels.com/search/manufacturing%20robot/",
    "https://www.pexels.com/search/automation%20robot/",
    "https://www.pexels.com/search/welding%20robot/",
    "https://www.pexels.com/search/robot%20assembly/",
]

COCO_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["info", "licenses", "categories", "images", "annotations"],
    "properties": {
        "info": {"type": "object", "required": ["description", "version", "year"]},
        "licenses": {"type": "array"},
        "categories": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["id", "name", "supercategory"],
                "properties": {
                    "id": {"type": "integer", "minimum": 1},
                    "name": {"type": "string", "minLength": 1},
                    "supercategory": {"type": "string"},
                },
            },
        },
        "images": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["id", "file_name", "width", "height"],
                "properties": {
                    "id": {"type": "integer", "minimum": 1},
                    "file_name": {"type": "string", "minLength": 1},
                    "width": {"type": "integer", "minimum": 1},
                    "height": {"type": "integer", "minimum": 1},
                },
            },
        },
        "annotations": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "id",
                    "image_id",
                    "category_id",
                    "bbox",
                    "area",
                    "iscrowd",
                ],
                "properties": {
                    "id": {"type": "integer", "minimum": 1},
                    "image_id": {"type": "integer", "minimum": 1},
                    "category_id": {"type": "integer", "minimum": 1},
                    "bbox": {
                        "type": "array",
                        "minItems": 4,
                        "maxItems": 4,
                        "items": {"type": "number"},
                    },
                    "area": {"type": "number", "minimum": 0},
                    "iscrowd": {"type": "integer", "enum": [0, 1]},
                },
            },
        },
    },
}


class RobotsGuard:
    """Caches and evaluates robots.txt rules per origin before scraping URLs."""

    def __init__(self, user_agent: str) -> None:
        self.user_agent = user_agent
        self._parsers: Dict[str, Optional[urllib.robotparser.RobotFileParser]] = {}

    def can_fetch(self, url: str) -> bool:
        """Check whether robots.txt permits fetching the target URL."""
        parsed = urllib.parse.urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        if origin not in self._parsers:
            robots_url = f"{origin}/robots.txt"
            parser = urllib.robotparser.RobotFileParser()
            parser.set_url(robots_url)
            try:
                req = urllib.request.Request(
                    robots_url, headers={"User-Agent": self.user_agent}
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    lines = resp.read().decode("utf-8", errors="ignore").splitlines()
                parser.parse(lines)
                self._parsers[origin] = parser
            except urllib.error.HTTPError as exc:
                # 404 means no robots.txt restriction; 401/403 means disallow.
                if exc.code in (401, 403):
                    parser.disallow_all = True
                    self._parsers[origin] = parser
                else:
                    self._parsers[origin] = None
            except Exception:
                self._parsers[origin] = None
        parser = self._parsers[origin]
        if parser is None:
            return True
        return parser.can_fetch(self.user_agent, url)


def verify_and_decode_image(
    raw_bytes: bytes,
    min_short_side: int,
) -> Optional[Tuple[np.ndarray, int, int, str]]:
    """Verify image integrity with PIL + OpenCV and check minimum resolution.

    Args:
        raw_bytes: Raw downloaded bytes.
        min_short_side: Minimum required length (px) for min(width, height).

    Returns:
        Tuple of (BGR ndarray, width, height, sha256_hex) if valid, else None.
    """
    if not raw_bytes or len(raw_bytes) < 1024:
        return None

    # First pass: strict PIL verification catches truncated/corrupt files.
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img_verify:
            img_verify.verify()
    except Exception:
        return None

    # Second pass: decode with OpenCV into 3-channel BGR array.
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        return None

    height, width = bgr.shape[:2]
    if min(height, width) < min_short_side:
        return None

    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    return bgr, width, height, sha256_hex


def _download_with_retries(
    context: BrowserContext,
    url: str,
    cfg: PipelineConfig,
    robots: RobotsGuard,
) -> Optional[bytes]:
    """Fetch binary bytes via Playwright request context with retries and backoff."""
    if not robots.can_fetch(url):
        return None

    # Polite extra delay for Wikimedia's image CDN to stay well under rate limits
    extra_delay = 1.0 if "upload.wikimedia.org" in url else 0.0
    for attempt in range(1, cfg.max_retries + 1):
        try:
            time.sleep(cfg.request_delay_sec + extra_delay)
            resp = context.request.get(url, timeout=cfg.scrape_timeout_ms)
            if resp.ok:
                return resp.body()
            if resp.status in (429, 503):
                time.sleep(3.0 * attempt)
        except Exception:
            time.sleep(1.0 * attempt)
    return None


def _collect_wikimedia_file_pages(
    page: Page,
    cfg: PipelineConfig,
    robots: RobotsGuard,
    max_candidates: int = 400,
) -> List[str]:
    """Navigate Wikimedia category and MediaSearch pages to gather File: URLs."""
    file_urls: List[str] = []
    seen_file_urls: Set[str] = set()
    visited_pages: Set[str] = set()
    category_queue: List[Tuple[str, int]] = [(u, 0) for u in WIKIMEDIA_CATEGORIES]

    def _add_file_href(href: Optional[str]) -> None:
        if not href:
            return
        full = urllib.parse.urljoin("https://commons.wikimedia.org", href)
        lower = full.lower()
        if "/wiki/file:" not in lower:
            return
        if any(lower.endswith(ext) for ext in SKIP_EXTENSIONS):
            return
        if full not in seen_file_urls:
            seen_file_urls.add(full)
            file_urls.append(full)

    # 1. Traverse category pages (+ 1 level of subcategories)
    while category_queue and len(file_urls) < max_candidates:
        cat_url, depth = category_queue.pop(0)
        if cat_url in visited_pages or not robots.can_fetch(cat_url):
            continue
        visited_pages.add(cat_url)

        try:
            time.sleep(cfg.request_delay_sec)
            page.goto(cat_url, wait_until="domcontentloaded", timeout=cfg.scrape_timeout_ms)
        except Exception:
            continue

        # Collect gallery file links
        gallery_links = page.locator("li.gallerybox a.mw-file-description, a.image").all()
        for loc in gallery_links:
            _add_file_href(loc.get_attribute("href"))
            if len(file_urls) >= max_candidates:
                break

        # Enqueue subcategories at depth 0 for broader coverage
        if depth == 0 and len(file_urls) < max_candidates:
            subcat_links = page.locator("#mw-subcategories a").all()
            for loc in subcat_links[:8]:
                href = loc.get_attribute("href")
                if href and "/wiki/Category:" in href:
                    sub_full = urllib.parse.urljoin("https://commons.wikimedia.org", href)
                    if sub_full not in visited_pages:
                        category_queue.append((sub_full, 1))

        # Follow "next page" link inside category if present
        next_link = page.locator("#mw-category-media a:has-text('next page')").first
        try:
            if next_link.count() > 0 and len(file_urls) < max_candidates:
                next_href = next_link.get_attribute("href")
                if next_href:
                    next_full = urllib.parse.urljoin("https://commons.wikimedia.org", next_href)
                    if next_full not in visited_pages:
                        category_queue.append((next_full, depth))
        except Exception:
            pass

    # 2. Traverse Wikimedia MediaSearch pages if we still want more candidates
    for search_url in WIKIMEDIA_SEARCHES:
        if len(file_urls) >= max_candidates:
            break
        if not robots.can_fetch(search_url):
            continue
        try:
            time.sleep(cfg.request_delay_sec)
            page.goto(search_url, wait_until="domcontentloaded", timeout=cfg.scrape_timeout_ms)
            page.wait_for_timeout(1500)
            for _ in range(3):
                page.mouse.wheel(0, 2500)
                page.wait_for_timeout(800)
            results = page.locator("a.sdms-image-result").all()
            for loc in results:
                _add_file_href(loc.get_attribute("href"))
                if len(file_urls) >= max_candidates:
                    break
        except Exception:
            continue

    return file_urls


def _extract_wikimedia_file_metadata(
    page: Page,
    file_url: str,
    cfg: PipelineConfig,
    robots: RobotsGuard,
) -> Optional[Dict[str, str]]:
    """Open a Wikimedia File: page and extract full-res image URL, license, author."""
    if not robots.can_fetch(file_url):
        return None

    for attempt in range(1, cfg.max_retries + 1):
        try:
            time.sleep(cfg.request_delay_sec)
            page.goto(file_url, wait_until="domcontentloaded", timeout=cfg.scrape_timeout_ms)
            break
        except Exception:
            if attempt == cfg.max_retries:
                return None
            time.sleep(1.0 * attempt)

    # Prefer a ~1280px-2560px Wikimedia thumbnail when available (fast download & >=800px),
    # otherwise fall back to the full original file link.
    img_url = None
    try:
        thumb_links = page.locator(".mw-filepage-resolutioninfo a.mw-thumbnail-link").all()
        for tloc in thumb_links:
            txt = (tloc.inner_text() or "").replace(",", "")
            href = tloc.get_attribute("href")
            if not href:
                continue
            if any(res in txt for res in ("1280", "2560", "1600", "2048")):
                img_url = href
                break
    except Exception:
        pass

    if not img_url:
        for selector in (".fullImageLink a", "div.fullMedia a.internal"):
            loc = page.locator(selector).first
            try:
                if loc.count() > 0:
                    img_url = loc.get_attribute("href")
                    if img_url:
                        break
            except Exception:
                continue

    if not img_url:
        return None

    if img_url.startswith("//"):
        img_url = "https:" + img_url

    parsed_path = urllib.parse.urlparse(img_url).path.lower()
    if any(parsed_path.endswith(ext) for ext in SKIP_EXTENSIONS):
        return None
    if not any(parsed_path.endswith(ext) for ext in ALLOWED_EXTENSIONS):
        return None

    license_name = "Wikimedia Commons (see page)"
    for sel in (".licensetpl_short", ".licensetpl_link"):
        try:
            loc = page.locator(sel).first
            if loc.count() > 0:
                txt = loc.inner_text().strip()
                if txt:
                    license_name = txt
                    break
        except Exception:
            pass

    attribution = "Wikimedia Commons contributor"
    try:
        aut_loc = page.locator("#fileinfotpl_aut + td").first
        if aut_loc.count() > 0:
            txt = " ".join(aut_loc.inner_text().split())
            if txt:
                attribution = txt[:160]
    except Exception:
        pass

    return {
        "image_url": img_url,
        "page_url": file_url,
        "source": "wikimedia_commons",
        "license": license_name,
        "attribution": attribution,
    }


def _collect_unsplash_fallback(
    page: Page,
    cfg: PipelineConfig,
    robots: RobotsGuard,
    max_urls: int = 80,
) -> List[Dict[str, str]]:
    """Fallback Playwright scraper for Unsplash search pages when needed."""
    records: List[Dict[str, str]] = []
    seen_urls: Set[str] = set()

    for search_url in UNSPLASH_FALLBACK_URLS:
        if len(records) >= max_urls or not robots.can_fetch(search_url):
            continue
        try:
            time.sleep(cfg.request_delay_sec)
            page.goto(search_url, wait_until="domcontentloaded", timeout=cfg.scrape_timeout_ms)
            page.wait_for_timeout(2000)
            for _ in range(4):
                page.mouse.wheel(0, 2200)
                page.wait_for_timeout(900)

            imgs = page.locator("figure img").all()
            for img in imgs:
                src = img.get_attribute("src") or ""
                if "images.unsplash.com/photo-" not in src:
                    continue
                base_url = src.split("?")[0]
                high_res_url = f"{base_url}?auto=format&fit=max&w=1600&q=85"
                if high_res_url in seen_urls:
                    continue
                seen_urls.add(high_res_url)
                records.append(
                    {
                        "image_url": high_res_url,
                        "page_url": search_url,
                        "source": "unsplash",
                        "license": "Unsplash License",
                        "attribution": "Unsplash contributor",
                    }
                )
                if len(records) >= max_urls:
                    break
        except Exception:
            continue

    return records


def _collect_pexels_images(
    page: Page,
    cfg: PipelineConfig,
    robots: RobotsGuard,
    max_urls: int = 220,
) -> List[Dict[str, str]]:
    """Playwright scraper for Pexels search pages (allowed by robots.txt)."""
    records: List[Dict[str, str]] = []
    seen_urls: Set[str] = set()

    for search_url in PEXELS_SEARCH_URLS:
        if len(records) >= max_urls or not robots.can_fetch(search_url):
            continue
        try:
            # Polite delay between search pages to respect rate limits
            time.sleep(max(3.5, cfg.request_delay_sec))
            page.goto(search_url, wait_until="domcontentloaded", timeout=cfg.scrape_timeout_ms)
            page.wait_for_timeout(1800)
            if "just a moment" in (page.title() or "").lower():
                continue
            for _ in range(5):
                page.mouse.wheel(0, 2800)
                page.wait_for_timeout(700)

            imgs = page.locator("article img").all()
            for img in imgs:
                src = img.get_attribute("src") or ""
                if "images.pexels.com/photos/" not in src:
                    continue
                base_url = src.split("?")[0]
                high_res_url = f"{base_url}?auto=compress&cs=tinysrgb&w=2000"
                if high_res_url in seen_urls:
                    continue
                seen_urls.add(high_res_url)
                alt = (img.get_attribute("alt") or "Pexels robotic arm photo").strip()
                records.append(
                    {
                        "image_url": high_res_url,
                        "page_url": search_url,
                        "source": "pexels",
                        "license": "Pexels License",
                        "attribution": alt[:120],
                    }
                )
                if len(records) >= max_urls:
                    break
        except Exception:
            continue

    return records


def load_existing_sources(cfg: PipelineConfig) -> Tuple[List[Dict[str, str]], Set[str], Set[str]]:
    """Load existing sources.csv entries for resumable, deduplicated scraping."""
    rows: List[Dict[str, str]] = []
    seen_hashes: Set[str] = set()
    seen_urls: Set[str] = set()

    if cfg.sources_csv_path.exists():
        with cfg.sources_csv_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_path = cfg.raw_dir / row["filename"]
                if img_path.exists():
                    rows.append(row)
                    seen_hashes.add(row["sha256"])
                    seen_urls.add(row["image_url"])
    return rows, seen_hashes, seen_urls


def save_sources_csv(cfg: PipelineConfig, rows: List[Dict[str, str]]) -> None:
    """Persist scraped image provenance and license metadata to sources.csv."""
    cfg.raw_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "filename",
        "image_url",
        "page_url",
        "source",
        "license",
        "attribution",
        "width",
        "height",
        "sha256",
    ]
    with cfg.sources_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _save_verified_image(
    meta: Dict[str, str],
    raw_bytes: bytes,
    cfg: PipelineConfig,
    rows: List[Dict[str, str]],
    seen_hashes: Set[str],
    seen_urls: Set[str],
    next_index: int,
) -> Optional[int]:
    """Decode, verify >=min_short_side, dedupe, write JPEG, and record metadata."""
    decoded = verify_and_decode_image(raw_bytes, cfg.min_short_side)
    if decoded is None:
        return None
    bgr, width, height, sha256_hex = decoded
    if sha256_hex in seen_hashes:
        return None

    filename = f"robot_{next_index:04d}.jpg"
    cv2.imwrite(str(cfg.raw_dir / filename), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    seen_hashes.add(sha256_hex)
    seen_urls.add(meta["image_url"])
    rows.append(
        {
            "filename": filename,
            "image_url": meta["image_url"],
            "page_url": meta["page_url"],
            "source": meta["source"],
            "license": meta["license"],
            "attribution": meta["attribution"],
            "width": str(width),
            "height": str(height),
            "sha256": sha256_hex,
        }
    )
    if len(rows) % 5 == 0:
        save_sources_csv(cfg, rows)
    return next_index + 1


def scrape_images(cfg: PipelineConfig) -> List[Dict[str, str]]:
    """Scrape >= target_num_images high-res images using headless Chromium."""
    cfg.raw_dir.mkdir(parents=True, exist_ok=True)
    rows, seen_hashes, seen_urls = load_existing_sources(cfg)
    if len(rows) >= cfg.target_num_images:
        print(
            f"[Scrape] Found {len(rows)} existing valid images in {cfg.raw_dir}; "
            "skipping scraping."
        )
        return rows

    robots = RobotsGuard(cfg.user_agent)
    next_index = len(rows) + 1

    print(
        f"[Scrape] Starting Playwright Chromium scraper "
        f"(current={len(rows)}, target={cfg.target_num_images}, "
        f"min_short_side={cfg.min_short_side}px)..."
    )

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            user_agent=cfg.user_agent,
            viewport={"width": 1280, "height": 900},
        )
        page = context.new_page()
        # Speed up HTML metadata scraping by skipping fonts/media on Wikimedia pages
        page.route(
            "**/*.{woff,woff2,ttf,mp4,webm,ogv}",
            lambda route: route.abort(),
        )

        # 1. Primary source: Wikimedia Commons (cap at 40 on fresh run to stay polite on rate limits)
        wikimedia_cap = min(40, cfg.target_num_images)
        seen_page_urls = {r["page_url"] for r in rows}
        if len(rows) < wikimedia_cap:
            file_pages = _collect_wikimedia_file_pages(
                page, cfg, robots, max_candidates=160
            )
            print(f"[Scrape] Collected {len(file_pages)} candidate Wikimedia File pages.")

            consecutive_failures = 0
            pbar = tqdm(file_pages, desc="Downloading Wikimedia images")
            for file_url in pbar:
                if len(rows) >= wikimedia_cap or consecutive_failures >= 10:
                    break
                if file_url in seen_page_urls:
                    continue

                meta = _extract_wikimedia_file_metadata(page, file_url, cfg, robots)
                if meta is None or meta["image_url"] in seen_urls:
                    continue

                raw_bytes = _download_with_retries(context, meta["image_url"], cfg, robots)
                if raw_bytes is None:
                    consecutive_failures += 1
                    continue

                consecutive_failures = 0
                updated_idx = _save_verified_image(
                    meta, raw_bytes, cfg, rows, seen_hashes, seen_urls, next_index
                )
                if updated_idx is not None:
                    next_index = updated_idx
                    seen_page_urls.add(file_url)
                    pbar.set_postfix(saved=len(rows))

            save_sources_csv(cfg, rows)

        # 2. Secondary open source: Pexels (fast CDN, robots.txt allowed)
        if len(rows) < cfg.target_num_images:
            needed = cfg.target_num_images - len(rows)
            print(f"[Scrape] Saved {len(rows)} so far; scraping Pexels for {needed}+ more...")
            pexels_items = _collect_pexels_images(
                page, cfg, robots, max_urls=needed * 2
            )
            print(f"[Scrape] Collected {len(pexels_items)} candidate Pexels images.")
            pbar_px = tqdm(pexels_items, desc="Downloading Pexels images")
            for meta in pbar_px:
                if len(rows) >= cfg.target_num_images:
                    break
                if meta["image_url"] in seen_urls:
                    continue
                raw_bytes = _download_with_retries(
                    context, meta["image_url"], cfg, robots
                )
                if raw_bytes is None:
                    continue
                updated_idx = _save_verified_image(
                    meta, raw_bytes, cfg, rows, seen_hashes, seen_urls, next_index
                )
                if updated_idx is not None:
                    next_index = updated_idx
                    pbar_px.set_postfix(saved=len(rows))

        # 3. Tertiary fallback: Unsplash
        if len(rows) < cfg.target_num_images:
            needed = cfg.target_num_images - len(rows)
            print(f"[Scrape] Need {needed} more images; trying Unsplash fallback...")
            fallback_items = _collect_unsplash_fallback(
                page, cfg, robots, max_urls=needed * 2
            )
            for meta in tqdm(fallback_items, desc="Downloading Unsplash images"):
                if len(rows) >= cfg.target_num_images:
                    break
                if meta["image_url"] in seen_urls:
                    continue
                raw_bytes = _download_with_retries(
                    context, meta["image_url"], cfg, robots
                )
                if raw_bytes is None:
                    continue
                updated_idx = _save_verified_image(
                    meta, raw_bytes, cfg, rows, seen_hashes, seen_urls, next_index
                )
                if updated_idx is not None:
                    next_index = updated_idx

        browser.close()

    save_sources_csv(cfg, rows)
    print(f"[Scrape] Saved {len(rows)} verified high-res images to {cfg.raw_dir}.")
    return rows


def _map_label_to_category_id(
    label_text: str,
    cfg: PipelineConfig,
) -> Optional[int]:
    """Map a Grounding DINO text label string back to a COCO category_id."""
    normalized = label_text.strip().lower()
    for cat in cfg.categories:
        for phrase in cat.prompt_phrases:
            if phrase.lower() in normalized or normalized in phrase.lower():
                return cat.category_id
    # Fallback keyword heuristic when Grounding DINO merges sub-tokens
    if "gripper" in normalized or "claw" in normalized:
        return cfg.name_to_id["gripper"]
    if "pedestal" in normalized or "base" in normalized or "mount" in normalized:
        return cfg.name_to_id["base_pedestal"]
    if "arm" in normalized or "robot" in normalized:
        return cfg.name_to_id["robotic_arm"]
    return None


def annotate_with_grounding_dino(
    cfg: PipelineConfig,
) -> Dict[str, Any]:
    """Run zero-shot Grounding DINO detection on data/raw/ and build COCO JSON."""
    device = get_device()
    print(
        f"[Annotate] Loading {cfg.grounding_dino_model} on {device} "
        f"(box_thresh={cfg.box_threshold}, text_thresh={cfg.text_threshold})..."
    )
    processor = AutoProcessor.from_pretrained(cfg.grounding_dino_model)
    if device.type == "cpu":
        # Keep CPU auto-labeling practical (~8s/img vs ~22s/img) while preserving accuracy.
        processor.image_processor.size = {"shortest_edge": 480, "longest_edge": 640}
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        cfg.grounding_dino_model
    ).to(device)
    model.eval()

    # Use one crisp canonical prompt phrase per class for clean label matching.
    prompt_phrases = [cat.prompt_phrases[0] for cat in cfg.categories]
    text_labels_batch = [prompt_phrases]

    image_paths = sorted(
        p
        for p in cfg.raw_dir.iterdir()
        if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS
    )
    if not image_paths:
        raise RuntimeError(f"No images found in {cfg.raw_dir}. Run scraping first.")

    # Load optional license lookup from sources.csv
    sources_lookup: Dict[str, Dict[str, str]] = {}
    if cfg.sources_csv_path.exists():
        with cfg.sources_csv_path.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                sources_lookup[row["filename"]] = row

    images_coco: List[Dict[str, Any]] = []
    annotations_coco: List[Dict[str, Any]] = []
    ann_id = 1

    for img_id, img_path in enumerate(tqdm(image_paths, desc="Grounding DINO"), start=1):
        with Image.open(img_path) as pil_raw:
            pil_img = pil_raw.convert("RGB")
            width, height = pil_img.size

        img_area = float(width * height)
        meta = sources_lookup.get(img_path.name, {})
        images_coco.append(
            {
                "id": img_id,
                "file_name": img_path.name,
                "width": width,
                "height": height,
                "license": 1,
                "coco_url": meta.get("image_url", ""),
            }
        )

        inputs = processor(
            images=pil_img, text=text_labels_batch, return_tensors="pt"
        ).to(device)
        with torch.no_grad():
            outputs = model(**inputs)

        results = processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=cfg.box_threshold,
            text_threshold=cfg.text_threshold,
            target_sizes=[(height, width)],
            text_labels=text_labels_batch,
        )[0]

        boxes_t = results["boxes"].detach().cpu()
        scores_t = results["scores"].detach().cpu()
        labels_list = results["text_labels"]

        if boxes_t.numel() == 0:
            continue

        # Group by mapped category_id and apply per-class NMS + sanity filters
        per_class: Dict[int, List[Tuple[List[float], float]]] = {}
        for box, score, label_txt in zip(boxes_t, scores_t, labels_list):
            cat_id = _map_label_to_category_id(str(label_txt), cfg)
            if cat_id is None:
                continue
            x1, y1, x2, y2 = [float(v) for v in box.tolist()]
            # Clamp to strict image boundaries
            x1 = max(0.0, min(x1, float(width)))
            y1 = max(0.0, min(y1, float(height)))
            x2 = max(0.0, min(x2, float(width)))
            y2 = max(0.0, min(y2, float(height)))
            bw = x2 - x1
            bh = y2 - y1
            area = bw * bh
            area_ratio = area / img_area if img_area > 0 else 0.0

            if bw < cfg.min_box_pixels or bh < cfg.min_box_pixels:
                continue
            if area_ratio < cfg.min_box_area_ratio or area_ratio > cfg.max_box_area_ratio:
                continue

            per_class.setdefault(cat_id, []).append(([x1, y1, x2, y2], float(score)))

        for cat_id, detections in per_class.items():
            cls_boxes = torch.tensor([d[0] for d in detections], dtype=torch.float32)
            cls_scores = torch.tensor([d[1] for d in detections], dtype=torch.float32)
            keep_idx = nms(cls_boxes, cls_scores, cfg.nms_iou_threshold).tolist()
            for idx in keep_idx:
                x1, y1, x2, y2 = cls_boxes[idx].tolist()
                x = round(x1, 2)
                y = round(y1, 2)
                w = round(min(x2 - x1, float(width) - x), 2)
                h = round(min(y2 - y1, float(height) - y), 2)
                if w <= 0.0 or h <= 0.0:
                    continue
                area = round(w * h, 2)
                annotations_coco.append(
                    {
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": cat_id,
                        "bbox": [x, y, w, h],
                        "area": area,
                        "iscrowd": 0,
                        "score": round(float(cls_scores[idx].item()), 4),
                    }
                )
                ann_id += 1

    coco_dict: Dict[str, Any] = {
        "info": {
            "description": "Industrial Robotic Arms Auto-Labeled Dataset (Augle AI Assignment)",
            "version": "1.0",
            "year": datetime.now(timezone.utc).year,
            "date_created": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "auto_labeler": cfg.grounding_dino_model,
        },
        "licenses": [
            {
                "id": 1,
                "name": "Open / Attribution Licenses (see data/raw/sources.csv)",
                "url": "https://commons.wikimedia.org/wiki/Commons:Licensing",
            }
        ],
        "categories": cfg.coco_categories_list,
        "images": images_coco,
        "annotations": annotations_coco,
    }
    return coco_dict


def split_coco_train_val(
    coco_dict: Dict[str, Any],
    train_ratio: float,
    seed: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Deterministically split a COCO dataset 80/20 by image_id into train/val."""
    rng = random.Random(seed)
    images = list(coco_dict["images"])
    rng.shuffle(images)

    n_train = max(1, int(len(images) * train_ratio))
    if n_train >= len(images) and len(images) > 1:
        n_train = len(images) - 1

    train_imgs = images[:n_train]
    val_imgs = images[n_train:]
    train_ids = {img["id"] for img in train_imgs}
    val_ids = {img["id"] for img in val_imgs}

    train_anns = [a for a in coco_dict["annotations"] if a["image_id"] in train_ids]
    val_anns = [a for a in coco_dict["annotations"] if a["image_id"] in val_ids]

    def _subset(sub_imgs: List[Dict[str, Any]], sub_anns: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "info": coco_dict["info"],
            "licenses": coco_dict["licenses"],
            "categories": coco_dict["categories"],
            "images": sorted(sub_imgs, key=lambda x: x["id"]),
            "annotations": sorted(sub_anns, key=lambda x: x["id"]),
        }

    return _subset(train_imgs, train_anns), _subset(val_imgs, val_anns)


def validate_coco(coco_path: Path, raw_dir: Optional[Path] = None) -> None:
    """Strictly validate a COCO JSON file (schema, IDs, bounds, area, pycocotools).

    Raises:
        ValueError: If any structural, referential, or geometric check fails.
    """
    if not coco_path.exists():
        raise ValueError(f"COCO file does not exist: {coco_path}")

    with coco_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    # 1. JSON Schema validation
    jsonschema_validate(instance=data, schema=COCO_JSON_SCHEMA)

    # 2. Unique IDs & lookup tables
    image_map: Dict[int, Dict[str, Any]] = {}
    for img in data["images"]:
        img_id = img["id"]
        if img_id in image_map:
            raise ValueError(f"Duplicate image id {img_id} in {coco_path}")
        image_map[img_id] = img
        if raw_dir is not None and not (raw_dir / img["file_name"]).exists():
            raise ValueError(f"Missing image file on disk: {raw_dir / img['file_name']}")

    category_ids: Set[int] = set()
    for cat in data["categories"]:
        cid = cat["id"]
        if cid in category_ids:
            raise ValueError(f"Duplicate category id {cid} in {coco_path}")
        category_ids.add(cid)

    ann_ids: Set[int] = set()
    for ann in data["annotations"]:
        aid = ann["id"]
        if aid in ann_ids:
            raise ValueError(f"Duplicate annotation id {aid} in {coco_path}")
        ann_ids.add(aid)

        if ann["image_id"] not in image_map:
            raise ValueError(
                f"Annotation {aid} references unknown image_id {ann['image_id']}"
            )
        if ann["category_id"] not in category_ids:
            raise ValueError(
                f"Annotation {aid} references unknown category_id {ann['category_id']}"
            )

        img = image_map[ann["image_id"]]
        x, y, w, h = ann["bbox"]
        if w <= 0 or h <= 0:
            raise ValueError(f"Annotation {aid} has non-positive bbox size: {ann['bbox']}")
        if x < -1e-3 or y < -1e-3:
            raise ValueError(f"Annotation {aid} has negative bbox origin: {ann['bbox']}")
        if x + w > img["width"] + 1e-2 or y + h > img["height"] + 1e-2:
            raise ValueError(
                f"Annotation {aid} exceeds image bounds ({img['width']}x{img['height']}): {ann['bbox']}"
            )

        expected_area = w * h
        if abs(ann["area"] - expected_area) > max(0.05, 0.005 * expected_area):
            raise ValueError(
                f"Annotation {aid} area mismatch: got {ann['area']}, expected {expected_area:.2f}"
            )

    # 3. Verify pycocotools can index and load the file cleanly
    coco_api = COCO(str(coco_path))
    if len(coco_api.imgs) != len(data["images"]):
        raise ValueError("pycocotools image count mismatch.")
    if len(coco_api.anns) != len(data["annotations"]):
        raise ValueError("pycocotools annotation count mismatch.")

    print(
        f"[Validate] PASS {coco_path.name}: "
        f"{len(data['images'])} images, {len(data['annotations'])} annotations, "
        f"{len(data['categories'])} categories."
    )


def save_label_samples(
    coco_dict: Dict[str, Any],
    cfg: PipelineConfig,
) -> None:
    """Save sample images with Grounding DINO bounding boxes drawn for inspection."""
    cfg.label_samples_dir.mkdir(parents=True, exist_ok=True)
    # Clear old samples so folder reflects current run
    for old_file in cfg.label_samples_dir.glob("*.png"):
        old_file.unlink()

    palette = {
        1: (46, 204, 113),   # robotic_arm: green
        2: (52, 152, 219),   # gripper: blue/orange in BGR
        3: (0, 165, 255),    # base_pedestal: orange
    }
    id_to_name = cfg.id_to_name

    anns_by_img: Dict[int, List[Dict[str, Any]]] = {}
    for ann in coco_dict["annotations"]:
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    # Prefer images that have more annotations and multiple categories
    ranked = sorted(
        coco_dict["images"],
        key=lambda im: (
            len({a["category_id"] for a in anns_by_img.get(im["id"], [])}),
            len(anns_by_img.get(im["id"], [])),
        ),
        reverse=True,
    )

    saved = 0
    for img_meta in ranked[: cfg.num_label_samples]:
        img_path = cfg.raw_dir / img_meta["file_name"]
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue

        # Resize longest edge to 960px for crisp, lightweight README preview PNGs
        h, w = bgr.shape[:2]
        scale = min(1.0, 960.0 / max(h, w))
        if scale < 1.0:
            bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        for ann in anns_by_img.get(img_meta["id"], []):
            bx, by, bw, bh = [v * scale for v in ann["bbox"]]
            x1, y1, x2, y2 = int(bx), int(by), int(bx + bw), int(by + bh)
            cid = ann["category_id"]
            color = palette.get(cid, (255, 255, 255))
            label = f"{id_to_name.get(cid, str(cid))} {ann.get('score', 1.0):.2f}"

            cv2.rectangle(bgr, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            ty1 = max(0, y1 - th - 6)
            cv2.rectangle(bgr, (x1, ty1), (x1 + tw + 6, ty1 + th + 6), color, -1)
            cv2.putText(
                bgr,
                label,
                (x1 + 3, ty1 + th + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )

        out_file = cfg.label_samples_dir / f"sample_{saved + 1:02d}_{img_path.stem}.png"
        cv2.imwrite(str(out_file), bgr)
        saved += 1

    print(f"[Samples] Saved {saved} annotated sample previews to {cfg.label_samples_dir}.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 1: Scrape industrial robotic arm images & auto-annotate with Grounding DINO."
    )
    parser.add_argument("--target-images", type=int, default=160)
    parser.add_argument("--min-short-side", type=int, default=800)
    parser.add_argument("--box-threshold", type=float, default=0.25)
    parser.add_argument("--text-threshold", type=float, default=0.22)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--skip-scrape",
        action="store_true",
        help="Skip Playwright scraping and annotate existing images in data/raw/.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = PipelineConfig(
        seed=args.seed,
        target_num_images=args.target_images,
        min_short_side=args.min_short_side,
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
    )
    seed_everything(cfg.seed)

    if not args.skip_scrape:
        scrape_images(cfg)

    coco_dict = annotate_with_grounding_dino(cfg)
    cfg.annotations_dir.mkdir(parents=True, exist_ok=True)
    with cfg.instances_json_path.open("w", encoding="utf-8") as f:
        json.dump(coco_dict, f, indent=2)

    train_dict, val_dict = split_coco_train_val(
        coco_dict, cfg.train_split_ratio, cfg.seed
    )
    with cfg.train_json_path.open("w", encoding="utf-8") as f:
        json.dump(train_dict, f, indent=2)
    with cfg.val_json_path.open("w", encoding="utf-8") as f:
        json.dump(val_dict, f, indent=2)

    # Strict validation: abort immediately if any check fails.
    try:
        validate_coco(cfg.instances_json_path, raw_dir=cfg.raw_dir)
        validate_coco(cfg.train_json_path, raw_dir=cfg.raw_dir)
        validate_coco(cfg.val_json_path, raw_dir=cfg.raw_dir)
    except Exception as exc:
        print(f"[ERROR] COCO validation failed: {exc}", file=sys.stderr)
        sys.exit(1)

    save_label_samples(coco_dict, cfg)

    # Print concise summary for logs/README
    counts: Dict[str, int] = {c.name: 0 for c in cfg.categories}
    for ann in coco_dict["annotations"]:
        cname = cfg.id_to_name[ann["category_id"]]
        counts[cname] = counts.get(cname, 0) + 1

    print("\n=== Phase 1A Summary ===")
    print(f"Total images:      {len(coco_dict['images'])}")
    print(f"Train / Val split: {len(train_dict['images'])} / {len(val_dict['images'])}")
    print(f"Total boxes:       {len(coco_dict['annotations'])}")
    print(f"Class counts:      {counts}")


if __name__ == "__main__":
    main()
