from __future__ import annotations

import csv
import hashlib
import html
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave
from bisect import bisect_left, bisect_right
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from functools import lru_cache, partial
from pathlib import Path
from threading import Event, Lock
from types import MethodType
from typing import Iterable

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
_cuda_dll_directory = None
if os.name == "nt":
    try:
        # Load CTranslate2 before Gradio/PyArrow native libraries in every Windows entry point.
        import ctranslate2

        if (
            sys.argv[1:2] in (["--subtitle-worker"], ["--vocal-timing-worker"])
            and (cuda_library_path := os.environ.get("BAND_LYRIC_SYNC_CUDA_DLL_DIR"))
            and ctranslate2.get_cuda_device_count()
        ):
            _cuda_dll_directory = os.add_dll_directory(cuda_library_path)
            os.environ["PATH"] = cuda_library_path + os.pathsep + os.environ.get("PATH", "")
    except (ImportError, RuntimeError, OSError):
        pass


def _preload_vocal_model(model_size: str):
    import ctranslate2
    from faster_whisper import WhisperModel

    try:
        if ctranslate2.get_cuda_device_count():
            return WhisperModel(model_size, device="cuda", compute_type="float16"), "cuda"
    except (RuntimeError, OSError, ValueError):
        pass
    return WhisperModel(model_size, device="cpu", compute_type="int8", cpu_threads=2), "cpu"


_preloaded_vocal_model = None
_preloaded_vocal_device = None
_vocal_worker_startup_error = None
if len(sys.argv) == 4 and sys.argv[1] == "--vocal-timing-worker":
    try:
        # The Windows runtime must load CTranslate2 before Gradio's native dependencies.
        model_size = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))["arguments"]["model_size"]
        _preloaded_vocal_model, _preloaded_vocal_device = _preload_vocal_model(model_size)
    except (ImportError, KeyError, RuntimeError, OSError, ValueError) as exc:
        _vocal_worker_startup_error = str(exc)

ROOT = Path(__file__).resolve().parent
_configured_data_root = os.environ.get("BAND_LYRIC_SYNC_DATA_DIR", "").strip()
if _configured_data_root:
    DATA_ROOT = Path(_configured_data_root).expanduser().resolve()
elif (ROOT / ".venv").exists():
    DATA_ROOT = ROOT
else:
    DATA_ROOT = Path(os.environ.get("LOCALAPPDATA", ROOT)) / "BandLyricSync"
os.environ.setdefault("GRADIO_TEMP_DIR", str(DATA_ROOT / "uploads"))

import gradio as gr
import numpy as np

JOBS = DATA_ROOT / "jobs"
JOBS.mkdir(parents=True, exist_ok=True)
COVER_MODE = "Cover vocal anchors"
DEFAULT_FRAME_ASPECT = 16 / 9
ASS_HEIGHT = 1080
DEFAULT_TITLE_SIZES = (36, 78, 40)
PRESET_ALIGNMENTS = {"Bottom center": 2, "Middle center": 5, "Top center": 8}


@dataclass
class CaptionLine:
    start: float
    end: float
    text: str
    score: float = 1.0
    sync_text: str = ""
    timing_source: str = ""
    review_reason: str = ""
    lyric_index: int = 0


@dataclass
class WhisperSegment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class VocalWord:
    start: float
    end: float
    text: str
    probability: float | None


@dataclass(frozen=True)
class VocalAnchor:
    start: float
    end: float
    score: float


@dataclass
class LyricBlock:
    text: str
    sync_text: str


@dataclass(frozen=True)
class CoverOpeningPlan:
    count: int
    offset: float
    windows: tuple[tuple[float, float], tuple[float, float]]


@dataclass
class TimedLyric:
    start: float
    end: float
    text: str
    shared_text: bool = False


@dataclass
class ForcedTimingCandidate:
    start: float
    end: float
    confidence: float
    collapsed_ratio: float
    source: str


def run(cmd: list[str], cwd: Path | None = None, *, timeout: float | None = None) -> None:
    env = os.environ.copy()
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    extra = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
        **extra,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed:\n{' '.join(cmd)}\n\n{proc.stdout[-4000:]}")


def run_output(
    cmd: list[str],
    cwd: Path | None = None,
    *,
    allow_partial: bool = False,
    timeout: float | None = None,
) -> str:
    env = os.environ.copy()
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    extra = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        **extra,
    )
    if proc.returncode != 0 and not (allow_partial and proc.stdout.strip()):
        raise RuntimeError(f"Command failed:\n{' '.join(cmd)}\n\n{proc.stderr[-4000:]}")
    return proc.stdout


@lru_cache(maxsize=1)
def torch_cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


@lru_cache(maxsize=None)
def ffmpeg_has_encoder(encoder: str) -> bool:
    try:
        output = run_output(["ffmpeg", "-hide_banner", "-encoders"])
    except Exception:
        return False
    return encoder in output


def ffprobe_duration(media: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(media),
    ]
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr)
    return max(0.1, float(proc.stdout.strip()))


def extract_audio(video: Path, wav: Path) -> None:
    run(["ffmpeg", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", str(wav)])


def subtitle_frame_aspect(video_file: object) -> float:
    video = resolve_uploaded_path(video_file)
    if video is None:
        return DEFAULT_FRAME_ASPECT
    try:
        info = json.loads(run_output([
            "ffprobe", "-v", "error", "-select_streams", "V:0",
            "-show_entries", "stream=width,height,sample_aspect_ratio:stream_side_data=rotation",
            "-of", "json", str(video),
        ]))["streams"][0]
        aspect = info["width"] / info["height"]
        if sar := re.fullmatch(r"([1-9]\d*):([1-9]\d*)", info.get("sample_aspect_ratio", "")):
            aspect *= int(sar[1]) / int(sar[2])
        if any(float(item.get("rotation", 0)) % 180 == 90 for item in info.get("side_data_list", [])):
            aspect = 1 / aspect
        return aspect if 0.1 <= aspect <= 10 else DEFAULT_FRAME_ASPECT
    except (OSError, RuntimeError, ValueError, IndexError, KeyError, ZeroDivisionError):
        return DEFAULT_FRAME_ASPECT


@lru_cache(maxsize=3)
def _style_preview_frame(video: Path, modified_at: int) -> tuple[bytes, float]:
    aspect = subtitle_frame_aspect(video)
    timestamp = min(5.0, max(0.0, ffprobe_duration(video) - 0.2))
    width = max(1, round(min(1920, 1080 * aspect)))
    height = max(1, round(width / aspect))
    with tempfile.TemporaryDirectory(prefix="band-style-frame-") as directory:
        thumbnail = Path(directory) / "frame.png"
        run([
            "ffmpeg", "-nostdin", "-y", "-ss", str(timestamp), "-i", str(video),
            "-map", "0:V:0", "-frames:v", "1", "-vf", f"scale={width}:{height},setsar=1",
            str(thumbnail),
        ])
        return thumbnail.read_bytes(), aspect


def extract_alignment_audio(media: Path, wav: Path) -> None:
    wav.parent.mkdir(parents=True, exist_ok=True)
    run(["ffmpeg", "-y", "-i", str(media), "-vn", "-ac", "1", "-ar", "22050", "-sample_fmt", "s16", str(wav)])


def download_youtube_reference(url: str, work_dir: Path) -> Path:
    if not url.strip():
        raise gr.Error("Reference YouTube URL is empty.")
    work_dir.mkdir(parents=True, exist_ok=True)
    output_template = str(work_dir / "reference_download.%(ext)s")
    run([
        os.sys.executable,
        "-m",
        "yt_dlp",
        "--no-playlist",
        "-f",
        "bestaudio/best",
        "--write-info-json",
        "-o",
        output_template,
        "--",
        url.strip(),
    ])
    candidates = [
        p
        for p in work_dir.glob("reference_download.*")
        if p.is_file() and not p.name.endswith(".info.json")
        and p.suffix.lower() not in {".part", ".ytdl", ".tmp"} and p.stat().st_size > 0
    ]
    if not candidates:
        raise gr.Error("Reference audio download finished, but no file was found.")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _reference_metadata_from_payload(
    payload: dict,
    fallback_artist: str,
    fallback_title: str,
) -> tuple[str, str]:
    artist = str(payload.get("artist") or payload.get("creator") or "").strip()
    track = str(payload.get("track") or payload.get("alt_title") or "").strip()
    video_title = str(payload.get("title") or "").strip()
    channel = str(payload.get("channel") or payload.get("uploader") or "").strip()

    cleaned_title = re.sub(
        r"[\(\[\{][^)\]\}]*\b(?:official|audio|video|lyrics?|mv)\b[^)\]\}]*[\)\]\}]",
        "",
        video_title,
        flags=re.IGNORECASE,
    ).strip()
    if not track and " - " in cleaned_title:
        title_artist, title_track = cleaned_title.split(" - ", 1)
        artist = artist or title_artist.strip()
        track = title_track.strip()
    if not track:
        track = cleaned_title
    track = re.split(r"\s*[|｜]\s*", track, maxsplit=1)[0].strip()
    if not artist and channel:
        artist = re.sub(r"\s*-\s*Topic\s*$", "", channel, flags=re.IGNORECASE).strip()
    return artist or fallback_artist, track or fallback_title


def read_reference_download_metadata(
    work_dir: Path,
    fallback_artist: str,
    fallback_title: str,
) -> tuple[str, str]:
    info_files = list(work_dir.glob("reference_download*.info.json"))
    if not info_files:
        return fallback_artist, fallback_title
    info_path = max(info_files, key=lambda path: path.stat().st_mtime)
    try:
        payload = json.loads(info_path.read_text(encoding="utf-8"))
    except Exception:
        return fallback_artist, fallback_title
    return _reference_metadata_from_payload(payload, fallback_artist, fallback_title)


def probe_youtube_reference_details(
    url: str,
    fallback_artist: str,
    fallback_title: str,
) -> tuple[str, str, float | None]:
    if not url.strip():
        return fallback_artist, fallback_title, None
    try:
        raw = run_output([
            os.sys.executable,
            "-m",
            "yt_dlp",
            "--dump-single-json",
            "--skip-download",
            "--no-playlist",
            "--no-warnings",
            url.strip(),
        ])
        payload = json.loads(raw)
    except Exception:
        return fallback_artist, fallback_title, None
    artist, title = _reference_metadata_from_payload(
        payload,
        fallback_artist,
        fallback_title,
    )
    duration = float(payload.get("duration") or 0) or None
    return artist, title, duration


class ReferenceChoiceRequired(Exception):
    def __init__(self, choices: list[tuple[str, str]]):
        super().__init__("공식 원곡 후보가 여러 개입니다. 사용할 버전을 선택한 뒤 다시 생성하세요.")
        self.choices = choices


class OfficialReferenceNotFound(Exception):
    pass


_REFERENCE_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7a3]")
_REFERENCE_PARTS = re.compile(r"\s+(?:[-–—_|/·])\s+|\s*[|｜]\s*")
_REFERENCE_PAIR = re.compile(r"([^()[\]|]{1,80})\(([^()]{1,80})\)")
_REFERENCE_NOT_STUDIO = re.compile(
    r"\b(?:demos?|live|cover|karaoke|lyrics?|instrumental|inst|remix|acoustic|reaction|tutorials?|lessons?|"
    r"sped\s*up|slowed|nightcore|remaster(?:ed)?|rerecorded)\b|"
    r"데모|ライヴ|デモ|カバー|(?:弾|歌|演奏)(?:い|っ|し)てみた|アコースティック|"
    r"라이브|커버|노래방|가사|반주|페스티벌|리믹스|뮤직비디오|강좌|레슨",
    re.IGNORECASE,
)
_REFERENCE_AUDIO_LABEL = re.compile(r"\bofficial\s+audio\b|공식\s*음원", re.IGNORECASE)
_REFERENCE_VIDEO_LABEL = re.compile(r"\bofficial\s+(?:music\s+)?video\b|공식\s*뮤직비디오", re.IGNORECASE)


def _reference_names(value: str, *, channel: bool = False) -> set[str]:
    value = re.sub(r"^\s*(?:\[[^\]]+\]\s*)+", "", value.strip())
    value = re.sub(r"\s*-\s*Topic\s*$|\s+official(?: artist)?$", "", value, flags=re.IGNORECASE)
    parts = _REFERENCE_PARTS.split(value)
    names = set()
    for part in parts:
        for piece in re.split(r"[()\[\]『』「」【】]", part):
            names.add(normalize_for_lyric_match(piece))
            if channel:
                names.add(normalize_for_lyric_match(re.sub(r"\s+official(?: artist)?\s*$", "", piece, flags=re.I)))
                # Artist channels often place the transliteration next to the local name.
                pieces = re.split(r"(?<=[^\x00-\x7f])\s+(?=[a-zA-Z])|(?<=[a-zA-Z])\s+(?=[^\x00-\x7f])", piece)
                names.update(map(normalize_for_lyric_match, pieces))
    return names - {""}


def _youtube_json_rows(targets: list[str], *, flat: bool = False) -> list[dict]:
    flags = ["--flat-playlist"] if flat else ["--skip-download", "--no-playlist"]
    result = run_output([
        sys.executable, "-m", "yt_dlp", "--dump-json", "--ignore-errors", "--no-warnings",
        "--socket-timeout", "10", "--retries", "0", *flags, "--", *targets,
    ], allow_partial=True)
    return [json.loads(row) for row in result.splitlines() if row.strip()]


def _reference_artist_keys(entry: dict) -> set[str]:
    metadata = [entry.get("channel") or entry.get("uploader"), entry.get("artist"), entry.get("creator")]
    metadata.extend(entry.get("artists") or [])
    return set().union(*(_reference_names(str(value), channel=True) for value in metadata if value))


def _artist_aliases(entries: list[dict], artist_keys: set[str], title_keys: set[str]) -> dict[str, str]:
    aliases = {}
    for entry in entries:
        title = str(entry.get("title") or "")
        if not title_keys & _reference_names(title):
            continue
        candidates = list(_REFERENCE_PARTS.split(title))
        channel = str(entry.get("channel") or entry.get("uploader") or "")
        if channel:
            candidates.append(channel)
        for part in candidates:
            for left, right in _REFERENCE_PAIR.findall(part):
                left, right = left.strip(), right.strip()
                if bool(_REFERENCE_CJK.search(left)) == bool(_REFERENCE_CJK.search(right)):
                    continue
                for local, alternative in ((left, right), (right, left)):
                    if _reference_names(local, channel=True) & artist_keys:
                        alt_keys = _reference_names(alternative, channel=True)
                        if alt_keys & title_keys:
                            continue
                        for key in alt_keys:
                            if key and key not in artist_keys and key not in title_keys:
                                aliases[key] = alternative
    return aliases


def _title_aliases(entries: list[dict], artist_keys: set[str], title_keys: set[str]) -> dict[str, str]:
    aliases = {}
    for entry in entries:
        title = str(entry.get("title") or "")
        if not artist_keys & (_reference_artist_keys(entry) | _reference_names(title)):
            continue
        for part in _REFERENCE_PARTS.split(title):
            for left, right in _REFERENCE_PAIR.findall(part):
                left, right = left.strip(), right.strip()
                if bool(_REFERENCE_CJK.search(left)) == bool(_REFERENCE_CJK.search(right)):
                    continue
                for local, alternative in ((left, right), (right, left)):
                    key = normalize_for_lyric_match(alternative)
                    if key and normalize_for_lyric_match(local) in title_keys:
                        aliases[key] = alternative
    return aliases


def _reference_version_marker(entry: dict, title_keys: set[str]) -> bool:
    for field in ("title", "track", "album"):
        value = str(entry.get(field) or "")
        if normalize_for_lyric_match(value) in title_keys:
            continue
        if _REFERENCE_NOT_STUDIO.search(value):
            # Ignore markers appearing in the actual song name, not a version qualifier.
            matched_names = [
                part for part in re.split(r"\s*[()\[\]|]\s*|\s+-\s+", value)
                if normalize_for_lyric_match(part) in title_keys
            ]
            for name in matched_names:
                value = value.replace(name, "", 1)
            if _REFERENCE_NOT_STUDIO.search(value):
                return True
    return False


def _is_official_reference(
    entry: dict,
    artist_keys: set[str],
    title_keys: set[str],
    *,
    allow_translated_art_track: bool = False,
    allow_music_video: bool = False,
) -> bool:
    title = str(entry.get("title") or "")
    title_matched = bool(title_keys & (_reference_names(title) | _reference_names(str(entry.get("track") or ""))))
    if not artist_keys & (_reference_artist_keys(entry) | _reference_names(title)):
        return False
    if (
        not entry.get("duration")
        or entry.get("live_status") not in (None, "not_live")
        or _reference_version_marker(entry, title_keys)
    ):
        return False
    channel = str(entry.get("channel") or entry.get("uploader") or "")
    artist_channel = bool(artist_keys & _reference_names(channel, channel=True))
    verified = bool(entry.get("channel_is_verified"))
    description = str(entry.get("description") or "")
    is_topic_suffix = bool(re.search(r"\s+-\s+Topic$", channel, re.IGNORECASE))
    release_topic = is_topic_suffix and channel.strip().casefold() == "release - topic" and bool(
        artist_keys & _reference_artist_keys(entry)
    )
    topic_channel = (artist_channel and is_topic_suffix) or release_topic
    has_art_track_desc = bool(
        re.search(r"^Provided to YouTube by ", description, re.IGNORECASE | re.MULTILINE)
        and re.search(r"^Auto-generated by YouTube\.", description, re.IGNORECASE | re.MULTILINE)
    )
    if not title_matched:
        return bool(allow_translated_art_track and verified and artist_channel and has_art_track_desc and entry.get("track"))
    if (
        has_art_track_desc
        and (verified or topic_channel)
        and bool(title_keys & _reference_names(str(entry.get("track") or "")))
    ):
        return True
    return bool(verified and artist_channel and (_REFERENCE_AUDIO_LABEL.search(title)
                or (allow_music_video and _REFERENCE_VIDEO_LABEL.search(title))))


def _indexed_youtube_references(
    names: list[tuple[str, str]], artist_keys: set[str], title_keys: set[str],
) -> tuple[list[dict], list[dict]]:
    # Public web results can index official tracks hidden from YouTube's own search.
    checked_ids = set()
    available, restricted = [], []
    for name, title in list(dict.fromkeys(names))[:2]:
        name, title = name.replace('"', ""), title.replace('"', "")
        query = f'site:youtube.com/watch "{title}" "{name}"'
        search_url = "https://search.yahoo.co.jp/search?" + urllib.parse.urlencode({"p": query})
        try:
            request = urllib.request.Request(search_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=5) as response:
                page = urllib.parse.unquote(html.unescape(response.read().decode("utf-8", errors="replace")))
        except (OSError, ValueError):
            continue
        ids = re.findall(r"https?://(?:www\.|music\.)?youtube\.com/watch\?v=([A-Za-z0-9_-]{11})(?![A-Za-z0-9_-])", page)
        for video_id in list(dict.fromkeys(ids))[:6]:
            if video_id in checked_ids:
                continue
            checked_ids.add(video_id)
            url = _reference_url(video_id)
            try:
                params = urllib.parse.urlencode({"url": url, "format": "json"})
                with urllib.request.urlopen(f"https://www.youtube.com/oembed?{params}", timeout=4) as response:
                    public = json.load(response)
            except (OSError, ValueError):
                continue
            found_title = str(public.get("title") or "")
            channel = str(public.get("author_name") or "")
            if (not title_keys & _reference_names(found_title)
                    or not artist_keys & _reference_names(channel, channel=True)):
                continue
            try:
                details = _youtube_json_rows([url])
            except RuntimeError as exc:
                if "music premium" in str(exc).casefold() and re.search(r"\s+-\s*Topic$", channel, re.I):
                    restricted.append({
                        "id": video_id, "title": found_title, "channel": channel,
                        "restriction": "YouTube Music Premium 제한",
                    })
                continue
            available.extend(entry for entry in details if _is_official_reference(
                entry, artist_keys, title_keys, allow_music_video=True,
            ))
        if available or restricted:
            break
    return available, restricted


def _public_youtube_references(rows: list[dict], artist_keys: set[str], title_keys: set[str]) -> list[dict]:
    lyric_label = re.compile(r"\blyrics?\b|가사|발음|字幕|歌詞", re.I)

    def matches(entry: dict) -> bool:
        title = str(entry.get("title") or "")
        track = str(entry.get("track") or "")
        artist = str(entry.get("artist") or "")
        title_names = _reference_names(title)
        if (not title_keys & (title_names | _reference_names(track))
                or not artist_keys & (title_names | _reference_artist_keys(entry))
                or (track and not title_keys & _reference_names(track))
                or (artist and not artist_keys & _reference_names(artist, channel=True))):
            return False
        # Lyric videos may use the studio recording. Reject explicitly different performances and excerpts.
        version_fields = {field: re.sub(r"\blyrics?\b|가사|뮤직비디오", "", str(entry.get(field) or ""), flags=re.I)
                          for field in ("title", "track", "album")}
        return (entry.get("duration", 0) and entry.get("live_status") in (None, "not_live")
                and entry.get("availability") in (None, "public", "unlisted")
                and not _reference_version_marker(version_fields, title_keys)
                and not re.search(r"\b(?:clip|shorts?|teaser|preview|full album)\b|미리듣기|하이라이트|쇼츠", title, re.I))

    ids = list(dict.fromkeys(entry["id"] for entry in rows
                             if re.fullmatch(r"[A-Za-z0-9_-]{11}", str(entry.get("id") or "")) and matches(entry)))[:6]
    if not ids:
        return []
    try:
        details = _youtube_json_rows([_reference_url(video_id) for video_id in ids])
    except RuntimeError:
        return []
    playable = [entry for entry in details if matches(entry)
                and any(fmt.get("acodec") not in (None, "none") for fmt in (entry.get("formats") or []))]
    durations_by_channel = {}
    for entry in playable:
        channel = entry.get("channel_id") or entry.get("channel") or entry["id"]
        durations_by_channel.setdefault(channel, float(entry["duration"]))
    if len(durations_by_channel) >= 3:
        typical = float(np.median(list(durations_by_channel.values())))
        playable = [entry for entry in playable if abs(float(entry["duration"]) - typical) <= max(12, typical * 0.12)]
    playable.sort(key=lambda entry: (bool(entry.get("track") and entry.get("artist")),
                                     bool(lyric_label.search(str(entry.get("title") or "")))), reverse=True)
    return [{**entry, "alternate_source": True} for entry in playable]


def _youtube_search_reference(artist: str, song_title: str, *, include_restricted: bool = False) -> list[dict]:
    official_videos: dict[str, dict] = {}
    search_errors = []

    def search(*queries: str) -> list[dict]:
        try:
            return _youtube_json_rows([f"ytsearch16:{query}" for query in dict.fromkeys(queries)], flat=True)
        except RuntimeError as exc:
            search_errors.append(exc)
            return []

    def confirm(rows: list[dict]) -> list[dict]:
        shortlist: dict[str, int] = {}
        for entry in rows:
            video_id = str(entry.get("id") or "")
            flat_title = str(entry.get("title") or "")
            if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
                continue
            if _reference_version_marker(entry, title_keys):
                continue
            title_ok = bool(title_keys & _reference_names(flat_title))
            artist_channel = bool(artist_keys & _reference_artist_keys(entry))
            if not title_ok:
                continue
            bare_track = normalize_for_lyric_match(flat_title) in title_keys
            if not (artist_channel or bare_track or artist_keys & _reference_names(flat_title)):
                continue
            priority = 4 * artist_channel + 2 * bool(entry.get("channel_is_verified")) + bare_track + 2 * title_ok
            shortlist[video_id] = max(shortlist.get(video_id, 0), priority)
        ids = sorted(shortlist, key=shortlist.get, reverse=True)[:6]
        if not ids:
            return []
        try:
            details = _youtube_json_rows([_reference_url(video_id) for video_id in ids])
        except RuntimeError:
            # Even if all shortlisted uploads are unavailable, catalog and public candidates may remain.
            return []
        matched = []
        for entry in details:
            if _is_official_reference(entry, artist_keys, title_keys):
                matched.append(entry)
            elif _is_official_reference(entry, artist_keys, title_keys, allow_music_video=True):
                official_videos[entry["id"]] = entry
        return matched

    artist_keys = _reference_names(artist, channel=True)
    title_keys = _reference_names(song_title)
    query = f"{artist} {song_title}"
    try:
        rows = search(query, f"{query} official audio")
        artist_aliases = _artist_aliases(rows, artist_keys, title_keys)
        expanded_artists = list(dict.fromkeys(artist_aliases.values()))[:2]
        artist_keys.update(key for value in expanded_artists for key in _reference_names(value, channel=True))
        aliases = _title_aliases(rows, artist_keys, title_keys)
        expanded = [value for key, value in aliases.items() if key not in title_keys][:2]
        title_keys.update(normalize_for_lyric_match(value) for value in expanded)
        extra_queries = [f'{artist} "{title}" official audio' for title in expanded]
        for alt_artist in expanded_artists:
            extra_queries.append(f'{alt_artist} "{song_title}" official audio')
            for title in expanded:
                extra_queries.append(f'{alt_artist} "{title}" official audio')
        if extra_queries:
            rows.extend(search(*extra_queries[:4]))
        verified = confirm(rows)
        if verified:
            return verified

        # The input can be a localized title that never appears in YouTube's upload titles.
        catalog_names = _lyric_metadata_pairs(artist, song_title, entries=rows)
        catalog_queries = []
        catalog_distributor_queries = []
        for name, title in catalog_names:
            names = _reference_names(name, channel=True)
            titles = _reference_names(title)
            if names - artist_keys or titles - title_keys:
                catalog_queries.append(f'{name} "{title}"')
                catalog_distributor_queries.append(f'"{title}" "{name}" "Auto-generated by YouTube"')
                artist_keys.update(names)
                title_keys.update(titles)
        if catalog_queries:
            rows = [*rows, *search(*catalog_queries[:4])]
            verified = confirm(rows)
            if verified:
                return verified

        # Art tracks sometimes only surface when the query mentions their distributor metadata.
        spaced_artist = re.sub(r"(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])", " ", artist)
        distributor_rows = search(
            f"{song_title} {spaced_artist} Provided to YouTube by",
            f'"{song_title}" "{spaced_artist}" "Auto-generated by YouTube"',
            *catalog_distributor_queries[:2],
        )
        verified = confirm(distributor_rows)
        if verified or official_videos:
            return verified or list(official_videos.values())
        restricted = []
        if catalog_names or include_restricted or search_errors:
            available, restricted = _indexed_youtube_references(
                [*catalog_names, (artist, song_title)], artist_keys, title_keys,
            )
            if available:
                return [*available, *restricted] if include_restricted else available
        alternatives = _public_youtube_references([*rows, *distributor_rows], artist_keys, title_keys)
        if not (rows or distributor_rows or alternatives or restricted) and search_errors:
            raise search_errors[-1]
        if include_restricted:
            return [*alternatives, *restricted]
        if not alternatives and restricted:
            raise OfficialReferenceNotFound(
                "공식 YouTube 원곡은 Premium 이용 제한이 있고, 사용 가능한 대체 음원도 찾지 못했습니다."
            )
        return alternatives
    except (RuntimeError, OSError, ValueError) as exc:
        raise OfficialReferenceNotFound("YouTube 원곡 검색에 실패했습니다. 연결을 확인하거나 URL을 직접 입력하세요.") from exc


def _reference_url(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}"


def _reference_choice(entry: dict) -> tuple[str, str]:
    duration = int(entry.get("duration") or 0)
    date = str(entry.get("release_date") or entry.get("upload_date") or "")
    date = f"{date[:4]}-{date[4:6]}-{date[6:]}" if re.fullmatch(r"\d{8}", date) else ""
    channel = entry.get("channel") or entry.get("uploader")
    length = f"{duration // 60}:{duration % 60:02}" if duration else ""
    label = " · ".join(filter(None, (entry.get("title"), channel, entry.get("album"), date,
                                     length, "대체 음원" if entry.get("alternate_source") else "",
                                     entry.get("restriction"))))
    return f"{label} ({entry['id']})", _reference_url(entry["id"])


def search_studio_references(artist: str | None, song_title: str | None):
    artist, title = (artist or "").strip(), (song_title or "").strip()
    choices = []
    restrictions = {}
    alternatives = set()
    if not artist or not title:
        message = "아티스트와 곡 제목을 입력하세요."
    else:
        try:
            entries = _youtube_search_reference(artist, title, include_restricted=True)
            for entry in entries:
                label, url = _reference_choice(entry)
                choices.append((label, url))
                restrictions[url] = entry.get("restriction", "")
                if entry.get("alternate_source"):
                    alternatives.add(url)
        except OfficialReferenceNotFound as exc:
            message = str(exc)
        else:
            message = (f"YouTube 원곡 후보 {len(choices)}개를 찾았습니다. 버전을 확인하고 적용하세요."
                       if choices else "확인 가능한 YouTube 공식 원곡을 찾지 못했습니다.")
            if choices and all(restrictions.values()):
                message = "공식 원곡을 찾았습니다. YouTube Music Premium 제한으로 앱에서 원곡 음원을 가져올 수 없습니다."
            elif alternatives:
                message = f"같은 곡의 공개 대체 음원 {len(alternatives)}개를 찾았습니다."
    first_url = next((url for _, url in choices if not restrictions[url]), choices[0][1] if choices else None)
    state = {"query": (artist.casefold(), title.casefold()), "restrictions": restrictions} if choices else None
    preview, button = preview_studio_reference(state, first_url)
    return (state, gr.update(choices=choices, value=first_url, visible=bool(choices)),
            preview, button, message)


def preview_studio_reference(state: dict | None, url: str | None):
    restrictions = state["restrictions"] if state else {}
    if url not in restrictions:
        return "", gr.update(interactive=False)
    restriction = restrictions[url]
    link = f"[YouTube에서 선택한 원곡 열기]({url})"
    return (f"{link} · {restriction}" if restriction else link), gr.update(interactive=not restriction)


def apply_studio_reference(state: dict | None, url: str | None, artist: str | None, title: str | None):
    query = ((artist or "").strip().casefold(), (title or "").strip().casefold())
    if not state or state["query"] != query or url not in state["restrictions"]:
        return gr.skip(), "현재 아티스트·곡 제목으로 원곡을 다시 검색한 뒤 선택하세요."
    if restriction := state["restrictions"][url]:
        return gr.skip(), f"{restriction}으로 앱에서 원곡 음원을 가져올 수 없습니다."
    return url, "선택한 YouTube 원곡을 적용했습니다."


def prepare_reference_audio(
    reference_file: object,
    reference_youtube_url: str,
    artist: str,
    song_title: str,
    work_dir: Path,
) -> tuple[Path, str, str, str]:
    reference_path = resolve_uploaded_path(reference_file)
    source_note = ""
    lookup_artist = artist
    lookup_title = song_title
    if reference_file and (reference_path is None or not reference_path.is_file()):
        raise gr.Error("입력한 원곡 파일을 읽을 수 없습니다.")
    if reference_file and reference_path is not None:
        source = reference_path
        source_note = f"reference file: {source.name}"
    else:
        selected = None
        if not reference_youtube_url:
            if not artist or not song_title:
                raise OfficialReferenceNotFound("원곡을 자동으로 찾으려면 아티스트와 곡 제목을 입력하세요.")
            cached = _reference_cache_dir(artist, song_title)
            cached_info = cached / "reference_download.info.json"
            try:
                metadata = json.loads(cached_info.read_text(encoding="utf-8"))
                media = next(path for path in cached.glob("reference_download.*") if path.suffix != ".json")
                artist_keys = _reference_names(artist, channel=True)
                title_keys = _reference_names(song_title)
                if _is_official_reference(metadata, artist_keys, title_keys, allow_music_video=True):
                    reference_wav = work_dir / "reference_22050.wav"
                    extract_alignment_audio(media, reference_wav)
                    youtube_dir = work_dir / "youtube_reference"
                    youtube_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(media, youtube_dir)
                    shutil.copy2(cached_info, youtube_dir)
                    found_artist, found_title = _reference_metadata_from_payload(metadata, artist, song_title)
                    return reference_wav, "이전에 정렬을 확인한 공식 원곡 재사용", found_artist, found_title
            except (OSError, RuntimeError, ValueError, StopIteration):
                pass
            matches = _youtube_search_reference(artist, song_title)
            if not matches:
                raise OfficialReferenceNotFound("확인 가능한 YouTube 공식 원곡을 찾지 못했습니다.")
            if len(matches) > 1:
                raise ReferenceChoiceRequired([_reference_choice(entry) for entry in matches])
            selected = matches[0]
            reference_youtube_url = _reference_url(selected["id"])
        youtube_dir = work_dir / "youtube_reference"
        try:
            source = download_youtube_reference(reference_youtube_url, youtube_dir)
        except (OSError, RuntimeError) as exc:
            raise OfficialReferenceNotFound("YouTube 원곡의 오디오를 가져오지 못했습니다.") from exc
        lookup_artist, lookup_title = read_reference_download_metadata(
            youtube_dir,
            artist,
            song_title,
        )
        source_note = f"직접 입력한 YouTube 원곡: {reference_youtube_url}"
        if selected is not None:
            source_type = "대체 음원" if selected.get("alternate_source") else "공식 원곡"
            source_note = f"YouTube {source_type} 자동 선택: {_reference_choice(selected)[0]} / {reference_youtube_url}"
    reference_wav = work_dir / "reference_22050.wav"
    extract_alignment_audio(source, reference_wav)
    return reference_wav, source_note, lookup_artist, lookup_title


def _reference_cache_dir(artist: str, title: str) -> Path:
    key = json.dumps([normalize_for_lyric_match(artist), normalize_for_lyric_match(title)], ensure_ascii=False)
    return DATA_ROOT / "cache" / "aligned-references" / hashlib.sha256(key.encode("utf-8")).hexdigest()


def _remember_aligned_reference(job: Path, artist: str, title: str) -> None:
    if not (artist and title):
        return
    target = _reference_cache_dir(artist, title)
    if target.exists():
        return
    source = job / "youtube_reference"
    info = next(source.glob("reference_download*.info.json"), None)
    if info is None:
        return
    try:
        payload = json.loads(info.read_text(encoding="utf-8"))
        if not _is_official_reference(
            payload, _reference_names(artist, channel=True), _reference_names(title), allow_music_video=True,
        ):
            return
        media = _reference_demucs_input(job / "reference_22050.wav", None, job)
        if media.parent != source or not media.name.startswith("reference_download."):
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent, prefix="prepare-") as directory:
            candidate = Path(directory) / "reference"
            candidate.mkdir()
            shutil.copy2(media, candidate)
            shutil.copy2(info, candidate / "reference_download.info.json")
            candidate.rename(target)
    except (OSError, ValueError):
        pass


@lru_cache(maxsize=1)
def intel_demucs_python() -> Path | None:
    configured = os.environ.get("BAND_LYRIC_SYNC_XPU_PYTHON")
    python = Path(configured).expanduser() if configured else ROOT / ".venv-arc" / "Scripts" / "python.exe"
    if not python.is_file():
        return None
    try:
        enabled = run_output([
            str(python), "-I", "-c",
            "import torch, demucs; print(torch.xpu.is_available())",
        ]).strip()
    except (RuntimeError, OSError):
        return None
    return python if enabled == "True" else None


def separate_vocals_with_device(audio: Path, work_dir: Path) -> tuple[Path, str]:
    backends: list[tuple[str, list[str]]] = []
    if torch_cuda_available():
        backends.append(("cuda", [sys.executable]))
    elif arc_python := intel_demucs_python():
        backends.append(("xpu", [str(arc_python), "-I"]))
    backends.append(("cpu", [sys.executable]))

    failed_device = ""
    for device, executable in backends:
        out_dir = work_dir / "demucs" / device
        try:
            run([
                *executable, "-m", "demucs.separate",
                "--two-stems", "vocals", "-n", "htdemucs",
                "-o", str(out_dir), "-d", device, str(audio),
            ])
            vocals = out_dir / "htdemucs" / audio.stem / "vocals.wav"
            if not vocals.is_file() or vocals.stat().st_size == 0:
                raise RuntimeError("Demucs did not produce vocals.wav.")
        except (RuntimeError, OSError):
            if device == "cpu":
                raise
            failed_device = device.upper()
            continue
        note = device.upper()
        if failed_device:
            note += f" ({failed_device} 실패 후 전환)"
        return vocals, note
    raise RuntimeError("No vocal separation backend was available.")


def separate_vocals(audio: Path, work_dir: Path) -> Path:
    return separate_vocals_with_device(audio, work_dir)[0]


def parse_lrc(lyrics: str, duration: float) -> list[CaptionLine] | None:
    items = parse_lrc_items(lyrics, duration)
    if not items:
        return None
    return [CaptionLine(item.start, item.end, item.text) for item in items]


def _lrc_events(lyrics: str, *, keep_continuation: bool = False) -> list[tuple[float, str]]:
    pattern = re.compile(r"\[(\d{1,2}):(\d{2})(?:[.:](\d{1,3}))?\][ \t]*")
    inline = re.compile(r"<\d{1,2}:\d{2}(?:[.:]\d{1,3})?>")
    events: list[tuple[float, str]] = []
    previous: list[int] = []
    for raw in lyrics.splitlines():
        line = raw.strip().lstrip("\ufeff")
        match = pattern.match(line)
        if not match:
            if keep_continuation and line and not line.startswith("["):
                for index in previous:
                    start, text = events[index]
                    if text:
                        events[index] = (start, text + "\n" + inline.sub("", line))
            continue
        stamps = []
        cursor = 0
        while match:
            minutes, seconds = int(match[1]), int(match[2])
            fraction = match[3] or "0"
            stamps.append(minutes * 60 + seconds + int(fraction) / (10 ** len(fraction)))
            cursor = match.end()
            match = pattern.match(line, cursor)
        text = inline.sub("", line[cursor:]).strip()
        previous = list(range(len(events), len(events) + len(stamps)))
        events.extend((stamp, text) for stamp in stamps)
    grouped: dict[float, list[str]] = {}
    for stamp, text in events:
        lines = grouped.setdefault(stamp, [])
        if text and text not in lines:
            lines.append(text)
    return [(stamp, "\n".join(grouped[stamp])) for stamp in sorted(grouped)]


def parse_lrc_items(
    lyrics: str, duration: float, *, keep_continuation: bool = False
) -> list[TimedLyric]:
    events = _lrc_events(lyrics, keep_continuation=keep_continuation)
    items: list[TimedLyric] = []
    for idx, (start, text) in enumerate(events):
        if not text:
            continue
        next_times = [event_time for event_time, _ in events[idx + 1 :] if event_time > start]
        if next_times:
            end = min(duration, max(start + 0.2, next_times[0] - 0.05))
        else:
            end = min(duration, start + 3.5)
        items.append(TimedLyric(start=start, end=end, text=text))
    return items


def count_lrc_lines(lrc_text: str) -> int:
    return len(parse_lrc_items(lrc_text, 24 * 3600))


def _simplify_track_metadata(value: str) -> str:
    value = value.casefold()
    value = re.sub(r"[\(\[\{].*?[\)\]\}]", " ", value)
    value = re.sub(r"\b(?:feat(?:uring)?|ft|official|audio|video|lyrics?|mv)\b.*", " ", value)
    return re.sub(r"[^0-9a-z\u3040-\u30ff\u3400-\u9fff\uac00-\ud7a3]+", "", value)


def _metadata_similarity(left: str, right: str) -> float:
    left_key = _simplify_track_metadata(left)
    right_key = _simplify_track_metadata(right)
    if not left_key or not right_key:
        return 0.0
    if left_key in right_key or right_key in left_key:
        return min(len(left_key), len(right_key)) / max(len(left_key), len(right_key))
    return SequenceMatcher(None, left_key, right_key).ratio()


def _lrclib_request(params: dict[str, str]) -> list[dict]:
    query = urllib.parse.urlencode(params)
    url = f"https://lrclib.net/api/search?{query}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "band-lyric-sync-tool/1.1 (https://github.com/koom104/band-lyric-sync-tool)"
        },
    )
    with urllib.request.urlopen(req, timeout=12) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return payload if isinstance(payload, list) else []


def _title_search_variants(song_title: str) -> list[str]:
    variants = [song_title.strip()]
    without_suffix = re.split(r"\s*[|｜]\s*", song_title, maxsplit=1)[0].strip()
    variants.append(without_suffix)
    bracket_values = re.findall(
        r"[\(\[\{【「『]([^)\]\}】」』]+)[\)\]\}】」』]",
        without_suffix,
    )
    variants.extend(value.strip() for value in bracket_values)
    variants.extend(
        value.strip()
        for value in re.findall(r"[A-Za-z0-9][A-Za-z0-9 '&.,!?\-]+", without_suffix)
    )
    result: list[str] = []
    seen: set[str] = set()
    for value in variants:
        value = re.sub(
            r"\b(?:official|audio|video|lyrics?|translation|mv)\b.*",
            "",
            value,
            flags=re.IGNORECASE,
        ).strip(" -_.,! ")
        key = value.casefold()
        if len(value) >= 2 and key not in seen:
            seen.add(key)
            result.append(value)
    return result


def search_lrclib_candidates(artist: str, song_title: str) -> tuple[list[dict], str]:
    artist = artist.strip()
    song_title = song_title.strip()
    if not song_title:
        return [], "LRCLIB lookup skipped: song title is empty."

    title_variants = _title_search_variants(song_title)
    attempts = [
        {"track_name": song_title, "artist_name": artist},
        {"q": f"{artist} {song_title}".strip()},
    ]
    attempts.extend({"track_name": variant} for variant in title_variants)

    records_by_key: dict[str, dict] = {}
    errors: list[str] = []
    unique_attempts: list[dict[str, str]] = []
    seen_attempts: set[str] = set()
    for params in attempts:
        key = urllib.parse.urlencode(params)
        if key not in seen_attempts:
            seen_attempts.add(key)
            unique_attempts.append(params)

    for attempt_idx, params in enumerate(unique_attempts[:5]):
        if not all(params.values()):
            continue
        try:
            records = _lrclib_request(params)
        except urllib.error.HTTPError as exc:
            errors.append(f"HTTP {exc.code}")
            if exc.code == 429:
                break
            continue
        except Exception as exc:
            errors.append(str(exc))
            continue
        for record in records:
            key = str(
                record.get("id")
                or (
                    record.get("artistName"),
                    record.get("trackName"),
                    record.get("albumName"),
                    record.get("duration"),
                )
            )
            records_by_key[key] = record
        if attempt_idx + 1 < min(5, len(unique_attempts)):
            time.sleep(0.25)

    if records_by_key:
        return list(records_by_key.values()), ""
    if errors:
        return [], f"LRCLIB lookup failed: {errors[-1]}"
    return [], "LRCLIB returned no candidates."


def rank_lrclib_candidates(
    records: list[dict],
    artist: str,
    song_title: str,
    duration: float | None,
    expected_lines: int | None,
    *,
    include_plain: bool = False,
) -> list[tuple[float, dict]]:
    ranked: list[tuple[float, dict]] = []
    for record in records:
        synced = str(record.get("syncedLyrics") or "").strip()
        if not synced and not (include_plain and str(record.get("plainLyrics") or "").strip()):
            continue
        track = str(record.get("trackName") or "")
        found_artist = str(record.get("artistName") or "")
        title_score = _metadata_similarity(song_title, track)
        artist_score = _metadata_similarity(artist, found_artist) if artist.strip() else 0.75

        duration_score = 0.5
        if duration is not None and duration > 0:
            try:
                record_duration = float(record.get("duration") or 0)
            except (TypeError, ValueError):
                record_duration = 0
            if record_duration > 0:
                duration_tolerance = max(12.0, duration * 0.08)
                duration_score = max(0.0, 1.0 - abs(record_duration - duration) / duration_tolerance)
        cross_script_duration_match = (
            duration is not None
            and title_score >= 0.58
            and duration_score >= 0.70
        )
        if title_score < 0.42 or (
            expected_lines is None and artist.strip() and artist_score < 0.55
        ) or (
            artist_score < 0.20
            and title_score < 0.82
            and not cross_script_duration_match
        ):
            continue

        line_score = 0.5
        if expected_lines:
            lrc_lines = count_lrc_lines(synced)
            line_score = max(
                0.0,
                1.0 - abs(lrc_lines - expected_lines) / max(lrc_lines, expected_lines),
            )
        score = (
            0.56 * title_score
            + 0.24 * artist_score
            + 0.15 * duration_score
            + 0.05 * line_score
        )
        ranked.append((score, record))
    return sorted(ranked, key=lambda item: item[0], reverse=True)


def _lyric_script(text: str) -> str:
    if re.search(r"[\u3041-\u3096\u30a1-\u30fa]", text):
        return "일본어 원문 포함"
    if re.search(r"[가-힣]", text):
        return "한글 포함"
    if re.search(r"[\u3400-\u9fff]", text):
        return "한자 포함"
    if re.search(r"[A-Za-z]", text):
        return "라틴 문자 · 로마자 발음 또는 번역"
    return "기타 표기"


def _studio_lyric_preview(candidate: dict | None) -> str:
    if not candidate:
        return ""
    text = candidate["text"]
    if not candidate["timed"]:
        return text
    timestamp = r"\d{1,2}:\d{2}(?:[.:]\d{1,3})?"
    text = re.sub(rf"(?m)^[ \t\ufeff]*(?:\[{timestamp}\][ \t]*)+", "", text)
    return re.sub(rf"<{timestamp}>", "", text).strip()


def _catalog_track_names(artist_names: list[str], title: str) -> list[tuple[str, str]]:
    artists = set().union(*(_reference_names(name, channel=True) for name in artist_names))
    titles = _reference_names(title)
    releases: dict[int, list[tuple[str, str]]] = {}
    confirmed_ids = set()
    for country in ("JP", "US"):
        params = urllib.parse.urlencode({
            "term": f"{artist_names[0]} {title}", "country": country, "entity": "song", "limit": 8,
        })
        try:
            with urllib.request.urlopen(f"https://itunes.apple.com/search?{params}", timeout=5) as response:
                tracks = json.load(response).get("results", [])
        except (OSError, ValueError):
            continue
        for track in tracks:
            track_id = track.get("trackId")
            name = str(track.get("artistName") or "").strip()
            track_title = str(track.get("trackName") or "").strip()
            if (not track_id or not name or not track_title
                    or _reference_version_marker({"title": track_title}, titles)
                    or re.search(r"\bfrom the first take\b", track_title, re.IGNORECASE)):
                continue
            releases.setdefault(track_id, []).append((name, track_title))
            if artists & _reference_names(name, channel=True) and titles & _reference_names(track_title):
                confirmed_ids.add(track_id)
    # Storefronts can localize both fields for the same track ID.
    return list(dict.fromkeys(pair for track_id, names in releases.items() if track_id in confirmed_ids for pair in names))


def _hangul_matches_latin(local: str, candidate: str) -> bool:
    if not re.search(r"[가-힣]", local) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9\s.'’-]*", candidate):
        return False
    initials = "g kk n d tt r m b pp s ss _ j jj ch k t p h".split()
    vowels = "a ae ya yae eo e yeo ye o wa wae oe yo u wo we wi yu eu ui i".split()
    finals = "_ k k k n n n t l k m p l l p l m p p t t ng t t k t p t".split()
    romanized = []
    for syllable in local:
        code = ord(syllable) - ord("가")
        if 0 <= code < 11172:
            initial, remainder = divmod(code, 21 * 28)
            medial, final = divmod(remainder, 28)
            romanized.extend((initials[initial], vowels[medial], finals[final]))

    def sound_key(text: str) -> str:
        text = re.sub("[^a-z]", "", text.casefold())
        text = text.replace("qu", "kw").replace("ph", "f").replace("ck", "k")
        text = re.sub(r"c(?=[eiy])", "s", text)
        text = text.translate(str.maketrans("crby", "klpi"))
        return re.sub(r"(.)\1+", r"\1", text)

    left, right = sound_key("".join(romanized)), sound_key(candidate)
    if not left or not right:
        return False
    left_consonants, right_consonants = (re.sub("[aeiou]", "", key) for key in (left, right))
    similarity = SequenceMatcher(None, left, right).ratio()
    return similarity >= 0.72 or (
        len(left_consonants) >= 2 and left_consonants == right_consonants and similarity >= 0.45
    )


def _lyric_video_head(part: str) -> str:
    part = re.sub(r"^\s*(?:\[[^\]]+\]\s*)+", "", part)
    return re.split(
        r"[\[\(【]|\s+(?:MV|official|cover|lyrics?)\b|\s*ㅣ", part, maxsplit=1, flags=re.I
    )[0].strip(" 「」『』\"'")


def _lyric_channel_artist(channel: str) -> str:
    return re.sub(r"\s+(?:-\s*Topic|official(?:\s+YouTube\s+channel)?)\s*$", "", channel, flags=re.I)


def _lyric_metadata_pairs(artist: str, title: str, *, entries: list[dict] | None = None) -> list[tuple[str, str]]:
    if not artist:
        return []
    from_reference_search = entries is not None
    if entries is None:
        try:
            entries = _youtube_json_rows([f"ytsearch12:{artist} {title}"], flat=True)
        except (RuntimeError, OSError, ValueError):
            return []

    artist_keys = _reference_names(artist, channel=True)
    title_keys = _reference_names(title)
    artist_names = {artist: None}
    for entry in entries:
        if entry.get("channel_is_verified"):
            channel = str(entry.get("channel") or entry.get("uploader") or "")
            name = _lyric_channel_artist(channel)
            if _hangul_matches_latin(artist, name):
                artist_names[name] = None
        video_title = str(entry.get("title") or "")
        for part in _REFERENCE_PARTS.split(video_title):
            for left, right in _REFERENCE_PAIR.findall(part):
                for local, alternative in ((left, right), (right, left)):
                    alt_keys = _reference_names(alternative, channel=True)
                    if (artist_keys & _reference_names(local, channel=True)
                            and alt_keys and not (alt_keys & (artist_keys | title_keys))
                            and not _REFERENCE_NOT_STUDIO.search(alternative)):
                        artist_names[alternative.strip()] = None
    all_artist_keys = set().union(*(_reference_names(name, channel=True) for name in artist_names))

    explicit_titles = {}
    votes: dict[str, set[str]] = {}
    spellings: dict[str, str] = {}
    verified_titles: dict[str, tuple[str, str]] = {}
    phonetic_titles = {}
    for index, entry in enumerate(entries):
        video_title = str(entry.get("title") or "")
        channel = str(entry.get("channel") or entry.get("uploader") or "")
        channel_matches = bool(all_artist_keys & _reference_artist_keys(entry))
        if not (channel_matches or all_artist_keys & _reference_names(video_title)):
            continue
        for part in _REFERENCE_PARTS.split(video_title):
            for left, right in _REFERENCE_PAIR.findall(part):
                for local, alternative in ((left, right), (right, left)):
                    alt_keys = _reference_names(alternative)
                    if (title_keys & _reference_names(local)
                            and alt_keys and not (alt_keys & (title_keys | all_artist_keys))
                            and not _REFERENCE_NOT_STUDIO.search(alternative)):
                        explicit_titles[alternative.strip()] = None
            if index >= 6 or not channel:
                continue
            # A title with no bilingual label needs corroboration from independent uploads.
            head = _lyric_video_head(part)
            key = normalize_for_lyric_match(head)
            if (not key or key in all_artist_keys or key in title_keys or len(head) > 80
                    or _REFERENCE_NOT_STUDIO.search(head)):
                continue
            votes.setdefault(key, set()).add(str(entry.get("channel_id") or channel))
            spellings.setdefault(key, head)
            if channel_matches and entry.get("channel_is_verified"):
                official_label = re.search(r"\bofficial\s+(?:lyric\s+)?(?:video|audio)\b", video_title, re.I)
                if official_label or not _reference_version_marker(entry, title_keys):
                    verified_titles[key] = (_lyric_channel_artist(channel), head)
                if _hangul_matches_latin(title, head):
                    phonetic_titles[head] = None

    inferred = [key for key, channels in votes.items() if len(channels) >= 3 and key in verified_titles]
    inferred.sort(key=lambda key: len(votes[key]), reverse=True)
    fallback_titles = list(phonetic_titles)[:1] or [spellings[key] for key in inferred[:1]]
    if from_reference_search and not (explicit_titles or fallback_titles or len(artist_names) > 1):
        return []
    suggestions = list(explicit_titles)[:2] or fallback_titles or [title]
    # Prefer an alternate artist name if a bilingual label supplies one.
    names = [*list(artist_names)[1:], artist]
    pairs = [pair for suggestion in suggestions for pair in _catalog_track_names(names, suggestion)]
    if not pairs and suggestions == fallback_titles:
        for suggestion in suggestions:
            if pair := verified_titles.get(normalize_for_lyric_match(suggestion)):
                pairs.append(pair)
    return list(dict.fromkeys(pairs))


def search_studio_lyrics(artist: str | None, song_title: str | None):
    artist, title = (artist or "").strip(), (song_title or "").strip()
    if not title:
        return None, gr.update(choices=[], value=None, visible=False), "", gr.update(interactive=False), "곡 제목을 입력하세요."

    queries = dict.fromkeys([(artist, title), *_lyric_metadata_pairs(artist, title)])
    prefer_japanese = any(_lyric_script(query_title) == "일본어 원문 포함" for _, query_title in queries)

    instrumental_suffix = re.compile(r"\b(?:inst|instrumental)\.?\s*[)\]]?\s*$", re.IGNORECASE)
    requested_instrumental = instrumental_suffix.search(title)
    matches: dict[tuple, tuple[float, dict]] = {}
    statuses = []
    for query_artist, query_title in list(queries)[:6]:
        records, note = search_lrclib_candidates(query_artist, query_title)
        if note:
            statuses.append(note)
        for score, record in rank_lrclib_candidates(records, query_artist, query_title, None, None, include_plain=True):
            track = str(record.get("trackName") or "")
            if record.get("instrumental") or (not requested_instrumental and instrumental_suffix.search(track)):
                continue
            key = (record.get("id"), record.get("trackName"), record.get("artistName"),
                   record.get("albumName"), record.get("duration"), record.get("syncedLyrics"), record.get("plainLyrics"))
            if key not in matches or score > matches[key][0]:
                matches[key] = (score, record)

    candidates = []
    for score, record in matches.values():
        synced = str(record.get("syncedLyrics") or "").strip()
        plain = str(record.get("plainLyrics") or "").strip()
        for text, timed in ((synced, True), (plain, False)):
            if not text or (not timed and synced and _lyric_script(synced) == _lyric_script(plain)):
                continue
            script = _lyric_script(text)
            try:
                seconds = max(0, round(float(record.get("duration") or 0)))
            except (ValueError, TypeError, OverflowError):
                seconds = 0
            length = f"{seconds // 60}:{seconds % 60:02d}" if seconds else "길이 미상"
            timing = "LRC" if timed else "일반 가사"
            label = (f"{record.get('artistName') or artist} – {record.get('trackName') or title} / "
                     f"{record.get('albumName') or '앨범 미상'} / {length} / {timing} / {script}")
            candidates.append({"text": text, "timed": timed, "label": label, "script": script, "score": score})

    candidates.sort(key=lambda item: (prefer_japanese and item["script"] == "일본어 원문 포함",
                                      item["score"], item["timed"]), reverse=True)
    if not candidates and artist and (match := _search_melon_lyrics([(artist, title)], allow_cover=True)):
        text, found_artist, found_title = match
        script = _lyric_script(text)
        candidates.append({
            "text": text, "timed": False, "script": script,
            "label": f"{found_artist} – {found_title} / Melon 일반 가사 / {script}",
        })
    if not candidates:
        failed = next((note for note in statuses if note.startswith("LRCLIB lookup failed")), None)
        message = f"LRCLIB 검색에 실패했습니다. {failed}" if failed else "가사 후보가 없습니다. 아티스트와 곡 제목을 확인하거나 가사를 붙여넣으세요."
        return None, gr.update(choices=[], value=None, visible=False), "", gr.update(interactive=False), message
    choices = [(f"{index + 1}. {item['label']}", str(index)) for index, item in enumerate(candidates)]
    state = {"query": (artist.casefold(), title.casefold()), "candidates": candidates}
    message = f"가사 후보 {len(candidates)}개를 찾았습니다. 미리보기를 확인하고 적용하세요."
    if prefer_japanese and candidates[0]["script"] != "일본어 원문 포함":
        message += " 일본어 원문 후보를 찾지 못했습니다."
    return (state, gr.update(choices=choices, value="0", visible=True),
            _studio_lyric_preview(candidates[0]), gr.update(interactive=True), message)


def _studio_lyric_choice(state: dict | None, choice: str | None) -> dict | None:
    candidates = state["candidates"] if state else []
    return candidates[int(choice)] if choice and choice.isdecimal() and int(choice) < len(candidates) else None


def preview_studio_lyrics(state: dict | None, choice: str | None):
    candidate = _studio_lyric_choice(state, choice)
    return _studio_lyric_preview(candidate), gr.update(interactive=bool(candidate))


def apply_studio_lyrics(state: dict | None, choice: str | None, artist: str | None, title: str | None):
    candidate = _studio_lyric_choice(state, choice)
    query = ((artist or "").strip().casefold(), (title or "").strip().casefold())
    if candidate is None or state["query"] != query:
        return gr.skip(), gr.skip(), gr.skip(), gr.skip(), "현재 아티스트·곡 제목으로 가사를 다시 검색한 뒤 선택하세요."
    timed = candidate["timed"]
    return (candidate["text"], gr.skip() if timed else "Every non-empty line",
            gr.skip() if timed else "All lines", False, f"선택한 가사를 적용했습니다. {candidate['label']}")


def search_studio_song(artist: str | None, title: str | None):
    with ThreadPoolExecutor(max_workers=2) as workers:
        lyric_search = workers.submit(search_studio_lyrics, artist, title)
        reference_search = workers.submit(search_studio_references, artist, title)
        lyric_state, lyric_choice, lyric_preview, lyric_button, lyric_status = lyric_search.result()
        ref_state, ref_choice, ref_preview, ref_button, ref_status = reference_search.result()

    lyrics, grouping, sync_line, use_lrclib, reference_url = (gr.skip(),) * 5
    if lyric_state:
        lyrics, grouping, sync_line, use_lrclib, lyric_status = apply_studio_lyrics(
            lyric_state, lyric_choice["value"], artist, title,
        )
    if ref_button["interactive"]:
        reference_url, applied = apply_studio_reference(ref_state, ref_choice["value"], artist, title)
        ref_status = f"{ref_status} {applied}"
    lyric_summary = "가사 적용됨" if lyric_state else "가사 검색 결과 확인"
    ref_summary = "레퍼런스 적용됨" if ref_button["interactive"] else "레퍼런스 검색 결과 확인"
    return (lyric_state, lyric_choice, lyric_preview, lyric_button, lyric_status,
            ref_state, ref_choice, ref_preview, ref_button, ref_status,
            lyrics, grouping, sync_line, use_lrclib, reference_url, f"{lyric_summary} · {ref_summary}")


def fetch_lrclib_synced_lyrics(
    artist: str,
    song_title: str,
    duration: float,
    expected_lines: int | None = None,
) -> tuple[str | None, str]:
    if not artist.strip() or not song_title.strip():
        return None, "LRCLIB lookup skipped: artist or song title is empty."
    records, search_status = search_lrclib_candidates(artist, song_title)
    ranked = rank_lrclib_candidates(
        records,
        artist,
        song_title,
        duration,
        expected_lines,
    )
    if not ranked:
        return None, search_status or "LRCLIB synced lyrics not found."

    confidence, record = ranked[0]
    synced = str(record["syncedLyrics"]).strip()
    track = str(record.get("trackName") or song_title)
    found_artist = str(record.get("artistName") or artist)
    status_prefix = "LRCLIB synced lyrics found"
    if (
        _metadata_similarity(artist, found_artist) < 0.98
        or _metadata_similarity(song_title, track) < 0.98
    ):
        status_prefix = (
            f'LRCLIB auto-matched "{artist} - {song_title}" '
            f'to "{found_artist} - {track}"'
        )
    else:
        status_prefix += f": {found_artist} - {track}"
    status = f"{status_prefix} / confidence {confidence:.2f}"
    if expected_lines is not None:
        status += (
            f" / LRC lines {count_lrc_lines(synced)}, "
            f"input blocks {expected_lines}"
        )
    return synced, status


def _catalog_lyrics(artist: str, title: str, album: str, duration: float) -> tuple[str, str]:
    keys = tuple(normalize_for_lyric_match(value) for value in (artist, title, album))
    if not all(keys) or duration <= 0:
        raise gr.Error("가사 자동 조회에는 아티스트·곡명·앨범·길이가 확인되는 원곡이 필요합니다.")
    records, _ = search_lrclib_candidates(artist, title)
    candidates = []
    for record in records:
        identity = tuple(normalize_for_lyric_match(str(record.get(field) or ""))
                         for field in ("artistName", "trackName", "albumName"))
        if identity != keys or not record.get("syncedLyrics"):
            continue
        try:
            delta = abs(float(record.get("duration") or 0) - duration)
        except (TypeError, ValueError):
            continue
        if delta <= 6.0:
            candidates.append((delta, record))
    if not candidates:
        raise gr.Error("아티스트·곡명·앨범·길이가 맞는 LRCLIB 시간 가사를 찾지 못했습니다. 다른 버전으로 대체하지 않았습니다.")
    delta, record = min(candidates, key=lambda item: item[0])
    return str(record["syncedLyrics"]), (
        f"LRCLIB 버전 확인: {artist} - {title} / {album} (길이 차이 {delta:.1f}초)"
    )


def _catalog_reference_metadata(job: Path, artist: str, title: str) -> tuple[str, str, str]:
    info = next((job / "youtube_reference").glob("reference_download*.info.json"), None)
    payload = json.loads(info.read_text(encoding="utf-8")) if info else {}
    artist_keys = _reference_names(artist, channel=True)
    title_keys = _reference_names(title)
    if payload:
        title_aliases = _title_aliases([payload], artist_keys | _reference_artist_keys(payload), title_keys)
        title_keys.update(normalize_for_lyric_match(v) for v in title_aliases.values())
        artist_aliases = _artist_aliases([payload], artist_keys, title_keys)
        artist_keys.update(k for v in artist_aliases.values() for k in _reference_names(v, channel=True))
    if not _is_official_reference(payload, artist_keys, title_keys, allow_translated_art_track=True):
        raise gr.Error("가사를 자동으로 가져오려면 앨범 정보가 있는 YouTube 공식 음원을 지정하세요.")
    return artist, title, str(payload.get("album") or "").strip()


def _fetch_youtube_subtitle_lyrics(youtube_url: str) -> tuple[str, str] | None:
    """Fetch creator-provided YouTube subtitles as plain lyrics when other sources lack them."""
    if not youtube_url or not youtube_url.strip():
        return None
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        out_tmpl = str(Path(tmp) / "sub.%(ext)s")
        try:
            run([
                sys.executable, "-m", "yt_dlp",
                "--skip-download", "--no-playlist", "--no-warnings",
                "--write-subs", "--sub-langs", "ko,ja,en,ja-JP,en-US",
                "--sub-format", "vtt/srt", "-o", out_tmpl, "--", youtube_url.strip(),
            ])
        except (RuntimeError, OSError):
            return None
        sub_files = sorted(
            p for p in Path(tmp).iterdir()
            if p.is_file() and p.suffix.lower() in {".vtt", ".srt"}
        )
        if not sub_files:
            return None
        raw = sub_files[0].read_text(encoding="utf-8", errors="replace")
    lines: list[str] = []
    for raw_line in raw.splitlines():
        line = re.sub(r"<[^>]+>", "", raw_line).strip()
        if (
            not line
            or line.upper() == "WEBVTT"
            or line.startswith(("Kind:", "Language:", "NOTE"))
            or re.fullmatch(r"\d+", line)
            or "-->" in line
            or re.fullmatch(r"[\[(](?:음악|박수|환호|music|applause|laughter|♪+)[\])]", line, re.I)
            or re.fullmatch(r"[♪\s]+", line)
        ):
            continue
        if not lines or lines[-1] != line:
            lines.append(line)
    if len(lines) < 6:
        return None
    return "\n".join(lines), "YouTube 자막"


def _fetch_auto_plain_lyrics(
    artist: str,
    song_title: str,
    source_artist: str,
    source_title: str,
    duration: float | None,
    youtube_url: str = "",
) -> tuple[str, str, str, str] | None:
    """Fetch verified plain lyrics from LRCLIB or Melon when synced lyrics are unavailable."""
    queries = list(dict.fromkeys([
        (source_artist.strip(), source_title.strip()),
        (artist.strip(), song_title.strip()),
    ]))
    best_lrclib: tuple[float, str, str, str] | None = None
    for q_artist, q_title in queries:
        if not q_artist or not q_title:
            continue
        try:
            records, _ = search_lrclib_candidates(q_artist, q_title)
        except Exception:
            records = []
        for record in records:
            plain = str(record.get("plainLyrics") or "").strip()
            if not plain:
                continue
            r_artist = str(record.get("artistName") or "")
            r_title = str(record.get("trackName") or "")
            if _metadata_similarity(q_artist, r_artist) < 0.72 or _metadata_similarity(q_title, r_title) < 0.72:
                continue
            if duration and record.get("duration"):
                try:
                    delta = abs(float(record["duration"]) - duration)
                except (TypeError, ValueError):
                    continue
                if delta > 8.0:
                    continue
            else:
                delta = 0.0
            if best_lrclib is None or delta < best_lrclib[0]:
                best_lrclib = (delta, plain, r_artist, r_title)
    if best_lrclib is not None:
        _, plain, found_artist, found_title = best_lrclib
        return plain, "LRCLIB 일반 가사", found_artist, found_title
    if match := _search_melon_lyrics(queries, allow_cover=True):
        plain, found_artist, found_title = match
        return plain, f"Melon 가사: {found_artist} - {found_title}", found_artist, found_title
    if match := _fetch_youtube_subtitle_lyrics(youtube_url):
        return *match, source_artist, source_title
    return None


def _search_melon_lyrics(
    queries: list[tuple[str, str]], *, allow_cover: bool = False,
) -> tuple[str, str, str] | None:
    from html import unescape

    artist_keys = set().union(*(_reference_names(a, channel=True) for a, _ in queries if a))
    title_keys = set().union(*(_reference_names(t) for _, t in queries if t))
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

    def read(url):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=8) as response:
                return response.read().decode("utf-8", errors="replace")
        except (OSError, ValueError):
            return ""

    def search(query, sections=("song",)):
        encoded = urllib.parse.quote(query)
        for section in sections:
            page = read(f"https://www.melon.com/search/{section}/index.htm?q={encoded}")
            yield from re.findall(r"goSongDetail\('(\d+)'\)", page)

    def candidates(ids):
        for sid in list(dict.fromkeys(ids))[:6]:
            page = read(f"https://www.melon.com/song/detail.htm?songId={sid}")
            title_match = re.search(r'<div class="song_name">.*?</strong>\s*(.*?)\s*</div>', page, re.S)
            artist_match = re.search(r'<div class="artist">(.*?)</div>', page, re.S)
            lyric_match = re.search(r'<div class="lyric"[^>]*id="d_video_summary"[^>]*>(.*?)</div>', page, re.S)
            if not (title_match and artist_match and lyric_match):
                continue
            found_title = unescape(re.sub(r"<[^>]+>", "", title_match[1])).strip()
            found_artist = unescape(re.sub(r"<[^>]+>", "", artist_match[1])).strip()
            if _reference_version_marker({"title": found_title}, title_keys):
                continue
            raw = unescape(re.sub(r"<[^>]+>", "", re.sub(r"<br\s*/?>", "\n", lyric_match[1], flags=re.I)))
            lines = [line.strip() for line in raw.splitlines() if line.strip()]
            if len(lines) >= 4:
                yield "\n".join(lines), found_artist, found_title

    ids = (sid for artist, title in queries if artist and title
           for sid in search(f"{artist} {title}", ("song", "lyric")))
    for lyrics, found_artist, found_title in candidates(ids):
        title_ok = bool(_reference_names(found_title) & title_keys) or any(
            _metadata_similarity(found_title, title) >= 0.78
            or _hangul_matches_latin(title, found_title) or _hangul_matches_latin(found_title, title)
            for _, title in queries if title
        )
        artist_ok = bool(_reference_names(found_artist, channel=True) & artist_keys) or any(
            _metadata_similarity(found_artist, artist) >= 0.78 for artist, _ in queries if artist
        )
        if title_ok and artist_ok:
            return lyrics, found_artist, found_title

    if not allow_cover:
        return None
    for _, title in queries:
        words = re.findall(r"[^\W_]+", title.casefold())
        if len(words) < 4 or sum(map(len, words)) < 12:
            continue
        variants = [title]
        short_word = min(range(1, len(words) - 1), key=lambda index: len(words[index]))
        if len(words[short_word]) <= 2:
            variants.append(" ".join(words[:short_word] + words[short_word + 1:]))
        found = {}
        for lyrics, found_artist, found_title in candidates(sid for variant in variants for sid in search(variant)):
            target = re.findall(r"[^\W_]+", found_title.casefold())
            blocks = SequenceMatcher(None, words, target, autojunk=False).get_matching_blocks()
            matched = [word for start, _, count in blocks for word in words[start:start + count]]
            if len(matched) >= max(3, 0.75 * len(words)) and sum(map(len, matched)) >= 10:
                found.setdefault(normalize_for_lyric_match(lyrics), (lyrics, found_artist, found_title))
        if len(found) == 1:
            return next(iter(found.values()))
    return None


def _catalog_overrides(lyrics: str) -> list[tuple[str, str]] | None:
    lines = [line.strip() for line in lyrics.splitlines() if line.strip()]
    if any(not line.casefold().startswith("[replace]") for line in lines):
        return None
    pairs = []
    for line in lines:
        before, divider, after = line[len("[replace]"):].partition("=>")
        if not divider or not before.strip() or not after.strip():
            raise gr.Error("가사 수정은 [replace] 원문 => 바꿀 문구 형식으로 입력하세요.")
        pairs.append((before.strip(), after.strip()))
    return pairs


_CATALOG_VOCABLE = r"(?:who+a*|wo+a+h*|o+h+|a+h+|h+m+|o+h+-o+h+)"


def _catalog_captions(lrc: str, duration: float, overrides: list[tuple[str, str]]) -> list[CaptionLine]:
    events = sorted(_lrc_events(lrc), key=lambda event: event[0])
    applied = [False] * len(overrides)
    cues = []
    for index, (start, text) in enumerate(events):
        text = re.sub(rf"^(?:{_CATALOG_VOCABLE}[\s,!.()-]+)+", "", text, flags=re.I)
        text = re.sub(rf"(?:[\s,!.()-]+{_CATALOG_VOCABLE})+[\s,!.()-]*$", "", text, flags=re.I).strip()
        if not text or re.fullmatch(rf"{_CATALOG_VOCABLE}(?:[\s,!.()-]+{_CATALOG_VOCABLE})*", text, re.I):
            continue
        for correction, (before, after) in enumerate(overrides):
            text, count = re.subn(re.escape(before), lambda _: after, text, flags=re.I)
            applied[correction] |= count > 0 or after.casefold() in text.casefold()
        next_start = events[index + 1][0] if index + 1 < len(events) else start + 3.5
        end = min(duration, next_start)
        if end > start + 0.15:
            cues.append(CaptionLine(start, end, text, sync_text=text, lyric_index=index + 1))
    if not all(applied):
        raise gr.Error("자동 조회한 가사에서 수정할 원문을 찾지 못했습니다. [replace] 입력을 확인하세요.")
    if not cues:
        raise gr.Error("버전이 맞는 시간 가사에 사용할 수 있는 가사 줄이 없습니다.")
    return cues


def lookup_lrclib_metadata(
    artist: str | None,
    song_title: str | None,
    reference_youtube_url: str | None,
) -> str:
    artist = (artist or "").strip()
    song_title = (song_title or "").strip()
    reference_youtube_url = (reference_youtube_url or "").strip()
    search_pairs = [(artist, song_title, "입력값")]
    detected_artist, detected_title, detected_duration = probe_youtube_reference_details(
        reference_youtube_url,
        artist,
        song_title,
    )
    if (
        _metadata_similarity(artist, detected_artist) < 0.98
        or _metadata_similarity(song_title, detected_title) < 0.98
    ):
        search_pairs.insert(0, (detected_artist, detected_title, "YouTube 메타데이터"))

    ranked_matches: list[tuple[float, dict, str]] = []
    statuses: list[str] = []
    queried = set()

    def lookup(pairs: list[tuple[str, str, str]]) -> None:
        for lookup_artist, lookup_title, source in pairs:
            key = (lookup_artist.casefold(), lookup_title.casefold())
            if key in queried:
                continue
            queried.add(key)
            records, search_status = search_lrclib_candidates(lookup_artist, lookup_title)
            if search_status:
                statuses.append(search_status)
            ranked = rank_lrclib_candidates(
                records, lookup_artist, lookup_title,
                detected_duration if source == "YouTube 메타데이터" else None, None,
            )
            if ranked:
                confidence, record = ranked[0]
                ranked_matches.append((confidence, record, source))
                if confidence >= 0.88:
                    break

    lookup(search_pairs)
    if not ranked_matches and artist and song_title:
        lookup([(name, track, "음악 카탈로그") for name, track in _lyric_metadata_pairs(artist, song_title)])

    if not ranked_matches:
        return statuses[-1] if statuses else "LRCLIB 후보를 찾지 못했습니다."
    confidence, record, source = max(ranked_matches, key=lambda item: item[0])
    found_artist = str(record.get("artistName") or artist)
    track = str(record.get("trackName") or song_title)
    return f'LRCLIB 검색 결과({source}): "{found_artist} - {track}" / confidence {confidence:.2f}'


def choose_sync_text(display_text: str, sync_source: str) -> str:
    lines = [line.strip() for line in display_text.split("\n") if line.strip()]
    if not lines:
        return display_text
    if sync_source == "Line 1":
        return lines[0]
    if sync_source == "Line 2":
        return lines[min(1, len(lines) - 1)]
    if sync_source == "Line 3":
        return lines[min(2, len(lines) - 1)]
    if sync_source == "Last line":
        return lines[-1]
    return " ".join(lines)


def split_lyric_blocks(lyrics: str, grouping: str, sync_source: str) -> list[LyricBlock]:
    cleaned = re.sub(r"\[[^\]]+\]", "", lyrics).replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"[\u200b-\u200d\u2060\ufeff]", "", cleaned)
    cleaned = "\n".join(
        line if any(char.isprintable() and not char.isspace() for char in line) else ""
        for line in cleaned.split("\n")
    )
    if grouping == "Every non-empty line":
        texts = [line.strip() for line in cleaned.split("\n") if line.strip()]
        return [LyricBlock(text=text, sync_text=choose_sync_text(text, sync_source)) for text in texts]

    blocks = []
    for block in re.split(r"\n\s*\n+", cleaned):
        lines = [line.strip() for line in block.split("\n") if line.strip()]
        if lines:
            text = "\n".join(lines)
            blocks.append(LyricBlock(text=text, sync_text=choose_sync_text(text, sync_source)))
    return blocks


def split_lyrics(lyrics: str, grouping: str) -> list[str]:
    return [block.text for block in split_lyric_blocks(lyrics, grouping, "All lines")]


def _cover_sync_blocks(blocks: list[LyricBlock], language: str, sync_source: str) -> list[LyricBlock]:
    if sync_source != "All lines" or language not in ("auto", "ja"):
        return blocks
    lines_by_block = [block.text.splitlines() for block in blocks]
    annotated = sum(bool(lines and _SUBTITLE_KANA.search(lines[0])) and any(_SUBTITLE_HANGUL.search(line) for line in lines[1:])
                    for lines in lines_by_block)
    if not annotated or annotated * 2 < len(blocks):
        return blocks
    return [replace(block, sync_text=" ".join(line for line in lines if not _SUBTITLE_HANGUL.search(line)))
            if any(_SUBTITLE_KANA.search(line) for line in lines) else block
            for block, lines in zip(blocks, lines_by_block, strict=True)]


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^0-9a-z\u3040-\u30ff\u3400-\u9fff\uac00-\ud7a3\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_for_lyric_match(text: str) -> str:
    text = text.lower()
    # Keep CJK/kana/hangul/latin/numbers and remove punctuation. This works better for Japanese LRC.
    text = re.sub(r"[^\u3040-\u30ff\u3400-\u9fff\uac00-\ud7a30-9a-z]+", "", text)
    return text


_HANGUL_CHOSEONG = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
_HANGUL_JUNGSEONG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
_HANGUL_JONGSEONG = ("", *"ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ")


def _phonetic_jamo_key(text: str) -> str:
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            idx = code - 0xAC00
            cho = idx // 588
            jung = (idx % 588) // 28
            jong = idx % 28
            # Omit silent initial 'ㅇ' so resyllabification and liaison match across words.
            if _HANGUL_CHOSEONG[cho] != "ㅇ":
                out.append(_HANGUL_CHOSEONG[cho])
            out.append(_HANGUL_JUNGSEONG[jung])
            if jong:
                out.append(_HANGUL_JONGSEONG[jong])
        else:
            out.append(ch)
    return "".join(out)


def _lyric_phrase_match(phrase: str, content: str) -> tuple[float, bool]:
    matcher = SequenceMatcher(None, phrase, content, autojunk=False)
    ratio = matcher.ratio()
    edge_ok = (
        content[:2] == phrase[:2]
        or content[-2:] == phrase[-2:]
        or matcher.find_longest_match().size >= max(4, 0.45 * len(phrase))
    )
    jamo_phrase = _phonetic_jamo_key(phrase)
    jamo_content = _phonetic_jamo_key(content)
    if jamo_phrase != phrase or jamo_content != content:
        jamo_matcher = SequenceMatcher(None, jamo_phrase, jamo_content, autojunk=False)
        jamo_ratio = jamo_matcher.ratio() * 0.96
        jamo_edge = (
            jamo_content[:3] == jamo_phrase[:3]
            or jamo_content[-3:] == jamo_phrase[-3:]
            or jamo_matcher.find_longest_match().size >= max(5, 0.42 * len(jamo_phrase))
        )
        if jamo_ratio > ratio:
            return jamo_ratio, (edge_ok or jamo_edge)
    return ratio, edge_ok


def similarity(left: str, right: str) -> float:
    left_norm = normalize_for_lyric_match(left) or normalize_text(left)
    right_norm = normalize_for_lyric_match(right) or normalize_text(right)
    if not left_norm or not right_norm:
        return 0.0
    return SequenceMatcher(None, left_norm, right_norm).ratio()


def remove_duplicate_full_lyrics(lyrics: str) -> tuple[str, bool]:
    """Remove an accidentally pasted second full-song copy, preserving the first."""
    allowed = re.compile(r"[0-9a-z\u3040-\u30ff\u3400-\u9fff\uac00-\ud7a3]")
    normalized_chars: list[str] = []
    source_positions: list[int] = []
    for source_idx, char in enumerate(lyrics.lower()):
        if allowed.fullmatch(char):
            normalized_chars.append(char)
            source_positions.append(source_idx)
    normalized = "".join(normalized_chars)
    if len(normalized) < 240:
        return lyrics, False

    prefix_length = min(300, max(100, len(normalized) // 5))
    prefix = normalized[:prefix_length]
    search_start = int(len(normalized) * 0.40)
    search_end = int(len(normalized) * 0.60)
    candidates: set[int] = set()

    candidate = normalized.find(prefix, search_start, search_end + prefix_length)
    while candidate != -1 and candidate <= search_end:
        candidates.add(candidate)
        candidate = normalized.find(prefix, candidate + 1, search_end + prefix_length)

    # A second paste often differs by a few characters, so the complete prefix
    # may not occur verbatim. Locate it from several shorter internal anchors.
    anchor_length = min(48, max(24, prefix_length // 6))
    anchor_step = max(12, anchor_length // 2)
    for anchor_offset in range(0, prefix_length - anchor_length + 1, anchor_step):
        anchor = prefix[anchor_offset : anchor_offset + anchor_length]
        occurrence = normalized.find(
            anchor,
            search_start + anchor_offset,
            search_end + anchor_offset + anchor_length,
        )
        while occurrence != -1:
            candidate_start = occurrence - anchor_offset
            if search_start <= candidate_start <= search_end:
                candidates.add(candidate_start)
            occurrence = normalized.find(
                anchor,
                occurrence + 1,
                search_end + anchor_offset + anchor_length,
            )

    # Last-resort fuzzy prefix scan covers edits distributed across every anchor.
    scan_step = max(4, prefix_length // 50)
    for candidate_start in range(search_start, search_end + 1, scan_step):
        window = normalized[candidate_start : candidate_start + prefix_length]
        if len(window) >= prefix_length * 0.9:
            prefix_score = SequenceMatcher(None, prefix, window).ratio()
            if prefix_score >= 0.88:
                candidates.add(candidate_start)

    best: tuple[float, int] | None = None
    for candidate in candidates:
        first_copy = normalized[:candidate]
        second_copy = normalized[candidate:]
        length_ratio = min(len(first_copy), len(second_copy)) / max(len(first_copy), len(second_copy))
        duplicate_score = SequenceMatcher(None, first_copy, second_copy).ratio()
        if length_ratio >= 0.92 and duplicate_score >= 0.97:
            quality = duplicate_score + 0.1 * length_ratio
            if best is None or quality > best[0]:
                best = (quality, candidate)

    if best is not None:
        cutoff = source_positions[best[1]]
        while cutoff > 0 and lyrics[cutoff - 1].isspace():
            cutoff -= 1
        if cutoff > 0 and lyrics[cutoff - 1] in "\"'([{\u300c\u300e\u201c\u2018":
            cutoff -= 1
        return lyrics[:cutoff].rstrip(), True
    return lyrics, False


def transcribe(
    audio: Path,
    model_size: str,
    language: str,
    initial_prompt: str = "",
) -> list[WhisperSegment]:
    import ctranslate2
    from faster_whisper import WhisperModel

    def recognize(device: str, compute_type: str) -> list[WhisperSegment]:
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
        segments, _info = model.transcribe(
            str(audio),
            language=language if language != "auto" else None,
            vad_filter=True,
            beam_size=5,
            word_timestamps=False,
            condition_on_previous_text=True,
            initial_prompt=initial_prompt[:1600] or None,
        )
        return [
            WhisperSegment(start=float(seg.start), end=float(seg.end), text=seg.text.strip())
            for seg in segments
            if seg.text and seg.text.strip()
        ]

    try:
        if ctranslate2.get_cuda_device_count():
            return recognize("cuda", "float16")
    except (RuntimeError, OSError, ValueError):
        pass
    return recognize("cpu", "int8")


def distribute_blocks(blocks: list[LyricBlock], duration: float) -> list[CaptionLine]:
    if not blocks:
        return []
    usable_start = 0.5
    usable_end = max(usable_start + 1.0, duration - 0.5)
    step = (usable_end - usable_start) / len(blocks)
    captions = []
    for idx, block in enumerate(blocks):
        start = usable_start + idx * step
        next_start = usable_start + (idx + 1) * step if idx + 1 < len(blocks) else usable_end
        end = min(usable_end, max(start + 0.2, next_start - 0.05))
        captions.append(CaptionLine(start, end, block.text, 0.0))
    return captions


def _openvino_vocal_words(audio: Path, model_size: str, language: str) -> list[VocalWord]:
    configured = os.environ.get("BAND_LYRIC_SYNC_OPENVINO_PYTHON")
    python = Path(configured).expanduser() if configured else ROOT / ".venv-openvino" / "Scripts" / "python.exe"
    if not python.is_file():
        raise RuntimeError("OpenVINO 환경이 설치되어 있지 않습니다.")
    raw = run_output([
        str(python), "-I", str(ROOT / "openvino_asr.py"), str(audio), model_size, language,
        str(DATA_ROOT / "cache" / "openvino-whisper"),
    ])
    return [VocalWord(float(start), float(end), text, None) for start, end, text in json.loads(raw)]


def transcribe_vocal_words(
    audio: Path, model_size: str, language: str, backend: str = "faster-whisper"
) -> tuple[list[VocalWord], str]:
    fallback_note = ""
    if backend == "openvino":
        try:
            if words := _openvino_vocal_words(audio, model_size, language):
                return words, "Intel Arc GPU (OpenVINO)"
            fallback_note = " (OpenVINO 단어 타임스탬프 없음)"
        except (RuntimeError, OSError, ValueError):
            fallback_note = " (OpenVINO 실패 후 전환)"
    if _needs_vocal_timing_worker():
        payload = _run_vocal_timing_worker("recognize", {
            "audio": str(audio), "model_size": model_size, "language": language, "backend": "faster-whisper",
        })
        return [VocalWord(**row) for row in payload["words"]], payload["device"] + fallback_note

    import ctranslate2
    from faster_whisper import WhisperModel

    def recognize(device: str, compute_type: str) -> list[VocalWord]:
        model = _preloaded_vocal_model
        if model is None:
            model = WhisperModel(model_size, device=device, compute_type=compute_type)
        segments, _ = model.transcribe(
            str(audio),
            language=None if language == "auto" else language,
            word_timestamps=True,
            condition_on_previous_text=False,
            vad_filter=False,
            beam_size=5,
        )
        return [
            VocalWord(float(word.start), float(word.end), word.word, float(word.probability))
            for segment in segments
            if segment.no_speech_prob < 0.6
            for word in (segment.words or [])
        ]

    if _preloaded_vocal_device:
        return recognize(_preloaded_vocal_device, ""), _preloaded_vocal_device.upper() + fallback_note
    try:
        if ctranslate2.get_cuda_device_count():
            return recognize("cuda", "float16"), "CUDA" + fallback_note
    except (RuntimeError, OSError, ValueError):
        # Missing CUDA libraries or a device error may only appear during iteration.
        pass
    return recognize("cpu", "int8"), "CPU" + fallback_note


def _chorus_wordless_windows(captions, duration):
    keys = [normalize_for_lyric_match(cue.sync_text or cue.text) for cue in captions]
    counts = Counter(key for key in keys if len(key) >= 9)
    spans = []
    for cue, key in zip(captions, keys):
        if counts[key] < 2:
            continue
        if spans and cue.start - spans[-1][1] <= 4 and cue.end - spans[-1][0] <= 25:
            spans[-1] = (spans[-1][0], cue.end)
        else:
            spans.append((cue.start, cue.end))
    return [(max(0, start), min(duration, end)) for start, end in spans[:9]]


def _wordless_runs(words):
    vocable = re.compile(r"(?:[oaue]h{1,5}|o{2,}h*|a{2,}h*|h+m+|m{2,}|wh?o+a+h*|[아오우으음흠워]+)")
    groups, current = [], []
    collapsed = Counter()
    for word in words:
        key = normalize_for_lyric_match(word.text)
        if key and vocable.fullmatch(key) and word.end <= word.start + 0.02:
            collapsed[round(word.start, 2)] += 1
        if not key or word.end <= word.start or word.end - word.start > 4:
            continue
        if current and (not vocable.fullmatch(key) or word.start - current[-1].end > 0.55):
            groups.append(current)
            current = []
        if vocable.fullmatch(key) and (word.probability or 0) >= 0.20:
            current.append(word)
    if current:
        groups.append(current)
    # Decoder loops can assign the same instant to many repeated syllables.
    collapsed_times = [time for time, count in collapsed.items() if count >= 4]
    return [(group[0].start, group[-1].end, max(w.probability or 0 for w in group)) for group in groups
            if group[-1].end - group[0].start >= (0.60 if len(group) > 1 else 0.76)
            and not any(group[0].start - 0.02 <= time <= group[-1].end + 0.02 for time in collapsed_times)
            and (len(group) > 1 or (group[0].probability or 0) >= 0.38)]


def _scan_wordless_performance(audio: Path, mix: Path, model_size: str, language: str, windows, *, recheck=False):
    if _needs_vocal_timing_worker():
        return _run_vocal_timing_worker("wordless", {"audio": str(audio), "mix": str(mix),
            "model_size": model_size, "language": language, "windows": windows, "recheck": recheck})
    from faster_whisper.audio import decode_audio

    model = _preloaded_vocal_model or _preload_vocal_model(model_size)[0]
    samples = decode_audio(str(audio))
    mixed = decode_audio(str(mix)) if mix.is_file() and mix != audio else samples
    views = ((samples, 1.25, 3.0, 3), (mixed, 2.8, 4.2, 3))
    if recheck:
        # Longer context and a different beam can recover words from a repetitive decode.
        views = ((mixed, 7.0, 9.0, 3), (samples, 7.0, 9.0, 6),
                 (mixed, 5.5, 5.0, 3), (samples, 5.5, 5.0, 3),
                 (mixed, 2.5, 4.0, 3), (samples, 2.5, 4.0, 3))
    analyses = []
    for start, stop in windows:
        pair = []
        for data, pad, tail, beam in views:
            a, b = max(0, start - pad), min(stop + tail, len(data) / 16000)
            if b - a < 0.55:
                pair.append([])
                continue
            segments, _ = model.transcribe(data[round(a * 16000):round(b * 16000)],
                language=language if language != "auto" else None, temperature=0.0, beam_size=beam,
                condition_on_previous_text=False, no_speech_threshold=None, word_timestamps=True, max_new_tokens=105)
            words = [VocalWord(w.start + a, w.end + a, w.word, w.probability)
                     for section in segments for w in (section.words or [])]
            pair.append([w.__dict__ for w in words])
        analyses.append(pair)
    return {"analyses": analyses}


def _sung_lyric_span(cue, expected, words):
    """Find timed, ordered words that independently support a current lyric."""
    tokens, transcript = [], ""
    for word in words:
        if (word.end <= cue.start + 0.12 or word.start >= cue.end - 0.12
                or not 0.07 <= word.end - word.start <= 3.5):
            continue
        key = normalize_for_lyric_match(word.text)
        if key:
            tokens.append((word, len(transcript), len(transcript) + len(key)))
            transcript += key

    blocks = SequenceMatcher(None, expected, transcript, autojunk=False).get_matching_blocks()
    matches = []
    for word, start, end in tokens:
        matched = sum(max(0, min(end, b + count) - max(start, b)) for _, b, count in blocks)
        if (word.probability or 0) >= 0.40 and matched >= max(2, (end - start) * 0.60):
            matches.append((word, matched))
    letters = sum(count for _, count in matches)
    if ((len(matches) >= 3 and letters >= max(6, len(expected) * 0.55))
            or (len(matches) >= 2 and letters == len(expected) >= 5)):
        return max(cue.start, matches[0][0].start), min(cue.end, matches[-1][0].end)
    return None


def _wordless_caption_guard(captions, analyses, *, repeat_keys=(), keep_uncertain=False, recheck=()):
    pairs = [[[VocalWord(**w) for w in words] for words in pair] for pair in analyses]
    lexical_views = [words for pair in pairs for words in pair]
    lexical_views.extend([VocalWord(**w) for w in words] for group in recheck for words in group)
    shared, one_sided = [], []
    for left, right in pairs:
        a_runs, b_runs = _wordless_runs(left), _wordless_runs(right)
        for a, b, _ in a_runs:
            for c, d, _ in b_runs:
                start, end = max(a, c), min(b, d)
                if end - start >= 0.42:
                    shared.append((start, end))
        one_sided.extend((start, end, opposite) for runs, opposite in ((a_runs, right), (b_runs, left))
                         for start, end, score in runs if score >= 0.60)

    trimmed, omitted, changes = [], [], []
    inferred = {"interpolated", "music-consensus", "vocal-region", "reference", "context-agreement"}
    reference_only = {"interpolated", "music-consensus", "vocal-region", "reference"}

    def nearby_text(words, start, end):
        return "".join(normalize_for_lyric_match(w.text) for w in words
                       if w.end > start + 0.12 and w.start < end - 0.12)

    def matches_words(expected, text):
        match = SequenceMatcher(None, expected, text, autojunk=False).find_longest_match()
        return match.size >= max(5, len(expected) * 0.25)

    def prefix_anchors(expected, cue, words):
        for i, first in enumerate(words[:-1]):
            if not cue.start - 1.4 <= first.start <= cue.start + 2.1:
                continue
            joined, end = "", first.start
            for j, word in enumerate(words[i:i + 5]):
                if word.start - end > 0.7 or word.end - first.start > 3:
                    break
                joined += normalize_for_lyric_match(word.text)
                end = word.end
                if not joined or not expected.startswith(joined):
                    break
                if j >= 2 and len(joined) >= 10:
                    yield first.start, words[i + 1].start
                    break

    for cue in captions:
        humming_blockers = list(shared)
        pickup_blockers = []
        expected = normalize_for_lyric_match(cue.sync_text or cue.text)
        unsupported_repeat = False
        if expected in repeat_keys:
            for left, right in pairs:
                for earlier, next_word in prefix_anchors(expected, cue, left):
                    for later, other_next in prefix_anchors(expected, cue, right):
                        onset = max(earlier, later)
                        if (abs(next_word - other_next) <= 0.25 and abs(earlier - later) <= 0.82
                                and onset <= min(next_word, other_next) - 0.08
                                and 0.5 <= onset - cue.start <= 1.8 and cue.end - onset >= 1):
                            # The first token can be stretched backwards over the pickup.
                            pickup_blockers.append((cue.start, onset))
        if cue.timing_source in inferred:
            for start, end, words in one_sided:
                if min(cue.end, end) - max(cue.start, start) < 0.55:
                    continue
                simultaneous = nearby_text(words, max(cue.start, start), min(cue.end, end))
                if not matches_words(expected, simultaneous):
                    humming_blockers.append((start, end))
            if cue.timing_source in reference_only and expected in repeat_keys:
                around = [words for pair in pairs for words in pair if nearby_text(words, cue.start - 5, cue.end + 5)]
                # A vocal tone or the original beat alone does not establish that the lyric was sung.
                unsupported_repeat = bool(around) and not any(
                    matches_words(expected, nearby_text(words, cue.start - 0.3, cue.end + 0.3)) for words in around
                )
        if unsupported_repeat or any(
            min(cue.end, end) - max(cue.start, start) >= 0.30 for start, end in humming_blockers
        ):
            sung_spans = [span for words in lexical_views if (span := _sung_lyric_span(cue, expected, words))]
            if sung_spans:
                unsupported_repeat = False
                humming_blockers = [
                    (start, end) for start, end in humming_blockers
                    if not any(min(end, sung_end) - max(start, sung_start) >= 0.30
                               for sung_start, sung_end in sung_spans)
                ]
        fragments = [] if unsupported_repeat else [(cue.start, cue.end)]
        for a, b in sorted(humming_blockers + pickup_blockers):
            next_fragments = []
            for start, end in fragments:
                if min(b, end) - max(a, start) < 0.30:
                    next_fragments.append((start, end))
                else:
                    if a - start >= 0.48:
                        next_fragments.append((start, a))
                    if end - b >= 0.48:
                        next_fragments.append((b, end))
            fragments = next_fragments
        if not fragments:
            if (keep_uncertain and not unsupported_repeat
                    and not any(min(cue.end, end) - max(cue.start, start) >= 0.42 for start, end in shared)):
                trimmed.append(replace(cue, review_reason="허밍 여부가 불확실한 구간"))
                continue
            reason = ("공연에서 가사 단어를 확인하지 못한 반복 후렴 (추정 자막 제외)" if unsupported_repeat
                      else "공연에서 가사 대신 허밍·추임새가 들리는 구간")
            omitted.append({"lyric_index": cue.lyric_index, "text": cue.text, "start": None, "end": None,
                            "review_reason": reason})
            changes.append({"lyric_index": cue.lyric_index, "before": [cue.start, cue.end], "after": None,
                            "reason": "unsupported-repeat" if unsupported_repeat else "wordless"})
            continue
        new = max(fragments, key=lambda span: span[1] - span[0])
        if new != (cue.start, cue.end):
            changes.append({"lyric_index": cue.lyric_index, "before": [cue.start, cue.end], "after": new})
        trimmed.append(replace(cue, start=new[0], end=new[1]))
    return trimmed, omitted, changes


def align_cover_vocal_anchors(
    captions: list[CaptionLine],
    words: list[VocalWord],
    duration: float,
    activity: list[tuple[float, float]] | None = None,
    *,
    preserve_reference_within: float = 0.0,
    frozen_prefix: int = 0,
) -> list[CaptionLine]:
    """Match independently recognized phrases, then interpolate only within a section."""
    transcript = sorted(
        (
            (word, normalize_for_lyric_match(word.text))
            for word in words
            if 0 <= word.start < word.end <= duration
            and (word.probability is None or word.probability >= 0.15)
        ),
        key=lambda item: item[0].start,
    )
    transcript = [item for item in transcript if item[1]]
    word_starts = [word.start for word, _ in transcript]
    matches: list[tuple[int, VocalAnchor]] = []
    for index, caption in enumerate(captions):
        if index < frozen_prefix:
            continue
        phrase = normalize_for_lyric_match(caption.sync_text or caption.text)
        if len(phrase) < 4:
            continue
        radius = min(12.0, max(5.0, (caption.end - caption.start) * 2))
        first = bisect_left(word_starts, caption.start - radius)
        last = bisect_right(word_starts, caption.start + radius)
        candidates: list[VocalAnchor] = []
        for begin in range(first, last):
            joined = ""
            probability = 0.0
            confidence_known = True
            first_word = transcript[begin][0]
            start = first_word.start
            if activity and first_word.end - start >= 0.75:
                # Whisper can stretch the first word backwards across an instrumental gap.
                # Only prefer a later acoustic onset when it also fits the reference better.
                onsets = [
                    onset for onset, end in activity
                    if start + 0.25 < onset <= first_word.end - 0.10
                    and end >= first_word.end
                ]
                if onsets:
                    onset = min(onsets, key=lambda time: abs(time - caption.start))
                    if abs(onset - caption.start) + 0.25 < abs(start - caption.start):
                        start = onset
            end = start
            best = None
            for offset in range(begin, len(transcript)):
                word, text = transcript[offset]
                if word.start - end > 2.0 or word.end - start > max(4.0, (caption.end - caption.start) * 2):
                    break
                end = max(end, word.end)
                joined += text
                if len(joined) > len(phrase) * 1.25:
                    break
                if word.probability is None:
                    confidence_known = False
                else:
                    probability += word.probability
                if len(joined) < len(phrase) * 0.8 or end - start < 0.16:
                    continue
                score = SequenceMatcher(None, phrase, joined, autojunk=False).ratio()
                confidence = probability / (offset - begin + 1)
                # OpenVINO has no word confidence; require a closer lyric match instead.
                min_score = 1.0 if len(phrase) < 8 else (0.86 if confidence_known else 0.94)
                if score < min_score or (confidence_known and confidence < 0.45):
                    continue
                if not (joined.startswith(phrase[:2]) and joined.endswith(phrase[-2:])):
                    continue
                candidate = VocalAnchor(start, end, score * (0.85 + 0.15 * confidence))
                if best is None or candidate.score > best.score:
                    best = candidate
            if best is not None:
                candidates.append(best)

        candidates.sort(key=lambda match: (-match.score, abs(match.start - caption.start)))
        if not candidates:
            continue
        best = candidates[0]
        if any(best.score - item.score <= 0.06 and abs(best.start - item.start) >= 0.75 for item in candidates[1:]):
            continue
        if abs(best.start - caption.start) <= preserve_reference_within and caption.start + 0.16 < best.end:
            best = replace(best, start=caption.start)
        matches.append((index, best))

    # Choose the strongest chronological chain. Overlapping words cannot anchor two lines.
    scores = [match.score for _, match in matches]
    previous: list[int | None] = [None] * len(matches)
    for right, (_, later) in enumerate(matches):
        for left in range(right):
            earlier = matches[left][1]
            total = scores[left] + later.score
            if earlier.end <= later.start + 0.08 and total > scores[right]:
                scores[right] = total
                previous[right] = left
    anchors: dict[int, VocalAnchor] = {}
    cursor = max(range(len(scores)), key=scores.__getitem__) if scores else None
    while cursor is not None:
        index, anchor = matches[cursor]
        anchors[index] = anchor
        cursor = previous[cursor]

    # Re-evaluate interpolation if a conflict forces an anchor back to its baseline.
    while True:
        refined = [replace(caption, timing_source="reference") for caption in captions]
        for index, anchor in anchors.items():
            refined[index] = replace(
                captions[index], start=anchor.start, end=anchor.end, timing_source="vocal"
            )
        ordered = sorted(anchors)
        for left, right in zip(ordered, ordered[1:]):
            span = captions[right].start - captions[left].start
            if not (0 < span <= 24) or right - left < 2:
                continue
            if any(captions[i + 1].start - captions[i].end >= 3 for i in range(left, right)):
                continue
            speed = (anchors[right].start - anchors[left].start) / span
            if not 0.7 <= speed <= 1.35:
                continue
            for index in range(left + 1, right):
                caption = captions[index]
                start = anchors[left].start + (caption.start - captions[left].start) * speed
                end = start + (caption.end - caption.start) * speed
                refined[index] = replace(caption, start=start, end=end, timing_source="interpolated")

        conflict = next(
            (
                index
                for index, (left, right) in enumerate(zip(refined, refined[1:]))
                if right.start - left.start < min(0.16, captions[index + 1].start - captions[index].start) - 1e-6
            ),
            None,
        )
        if conflict is None:
            break
        involved = [index for index in (conflict, conflict + 1) if index in anchors]
        if not involved:
            # Two lines within the same affine interval are still ordered.
            involved = [
                index for index in ordered
                if index == max((key for key in ordered if key < conflict), default=-1)
                or index == min((key for key in ordered if key > conflict + 1), default=-1)
            ]
        if not involved:
            return [replace(caption, timing_source="reference") for caption in captions]
        del anchors[min(involved, key=lambda index: anchors[index].score)]

    for index, caption in enumerate(refined):
        limit = refined[index + 1].start if index + 1 < len(refined) else duration
        refined[index] = replace(caption, end=min(caption.end, limit))
    return refined


def distribute_lines(lines: list[str], duration: float) -> list[CaptionLine]:
    return distribute_blocks([LyricBlock(text=line, sync_text=line) for line in lines], duration)


def align_blocks_to_segments(blocks: list[LyricBlock], segments: list[WhisperSegment], duration: float) -> list[CaptionLine]:
    if not blocks:
        return []
    if not segments:
        return distribute_blocks(blocks, duration)

    # Dynamic programming over monotonic lyric-line to whisper-segment spans.
    n = len(blocks)
    m = len(segments)
    max_span = 6
    penalty_unmatched = -0.18
    dp = [[float("-inf")] * (m + 1) for _ in range(n + 1)]
    back: list[list[tuple[int, int] | None]] = [[None] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0

    for i in range(n):
        for j in range(m + 1):
            if dp[i][j] == float("-inf"):
                continue
            # Allow one lyric line to be inferred between recognized regions.
            if dp[i][j] + penalty_unmatched > dp[i + 1][j]:
                dp[i + 1][j] = dp[i][j] + penalty_unmatched
                back[i + 1][j] = (j, j)
            for k in range(j + 1, min(m, j + max_span) + 1):
                span_text = " ".join(seg.text for seg in segments[j:k])
                span_seconds = max(0.1, segments[k - 1].end - segments[j].start)
                duration_penalty = min(0.18, abs(span_seconds - 3.2) * 0.015)
                score = similarity(blocks[i].sync_text, span_text) - duration_penalty
                if dp[i][j] + score > dp[i + 1][k]:
                    dp[i + 1][k] = dp[i][j] + score
                    back[i + 1][k] = (j, k)

    end_j = max(range(m + 1), key=lambda j: dp[n][j] - 0.03 * (m - j))
    spans: list[tuple[int, int]] = []
    i, j = n, end_j
    while i > 0:
        prev = back[i][j]
        if prev is None:
            spans.append((j, j))
            i -= 1
            continue
        spans.append(prev)
        j = prev[0]
        i -= 1
    spans.reverse()

    captions: list[CaptionLine] = []
    last_end = 0.0
    for idx, (start_idx, end_idx) in enumerate(spans):
        block = blocks[idx]
        if start_idx < end_idx:
            start = max(0.0, segments[start_idx].start)
            end = min(duration, segments[end_idx - 1].end)
            score = similarity(block.sync_text, " ".join(seg.text for seg in segments[start_idx:end_idx]))
        else:
            prev_end = captions[-1].end if captions else 0.5
            next_start = duration - 0.5
            for seg_idx in range(start_idx, len(segments)):
                if segments[seg_idx].start > prev_end:
                    next_start = segments[seg_idx].start
                    break
            gap = max(1.2, next_start - prev_end)
            start = prev_end
            end = min(duration, start + min(2.8, gap))
            score = 0.0
        if start < last_end:
            start = last_end + 0.03
        if end <= start:
            end = min(duration, start + 1.4)
        last_end = end
        captions.append(CaptionLine(start=start, end=end, text=block.text, score=score))
    return captions


def select_best_block_lines_for_transcript(
    blocks: list[LyricBlock],
    segments: list[WhisperSegment],
) -> list[LyricBlock]:
    if not segments:
        return blocks
    transcript_spans: list[str] = []
    for start_idx in range(len(segments)):
        for span_length in range(1, 4):
            end_idx = start_idx + span_length
            if end_idx <= len(segments):
                transcript_spans.append(
                    " ".join(segment.text for segment in segments[start_idx:end_idx])
                )

    selected: list[LyricBlock] = []
    for block in blocks:
        candidates = [line.strip() for line in block.text.splitlines() if line.strip()]
        if block.sync_text not in candidates:
            candidates.append(block.sync_text)
        best_text = block.sync_text
        best_score = max(
            (similarity(best_text, span) for span in transcript_spans),
            default=0.0,
        )
        for candidate in candidates:
            candidate_score = max(
                (similarity(candidate, span) for span in transcript_spans),
                default=0.0,
            )
            if candidate_score > best_score + 0.03:
                best_text = candidate
                best_score = candidate_score
        selected.append(LyricBlock(text=block.text, sync_text=best_text))
    return selected


def align_lines_to_segments(lines: list[str], segments: list[WhisperSegment], duration: float) -> list[CaptionLine]:
    return align_blocks_to_segments([LyricBlock(text=line, sync_text=line) for line in lines], segments, duration)


def active_time_at(intervals: list[tuple[float, float]], fraction: float) -> float:
    total = sum(end - start for start, end in intervals)
    if total <= 0:
        return intervals[0][0] if intervals else 0.0
    target = min(max(fraction, 0.0), 1.0) * total
    elapsed = 0.0
    for start, end in intervals:
        span = end - start
        if elapsed + span >= target:
            return start + max(0.0, target - elapsed)
        elapsed += span
    return intervals[-1][1]


def detect_vocal_activity(audio: Path, work_dir: Path, media_duration: float) -> list[tuple[float, float]]:
    work_dir.mkdir(parents=True, exist_ok=True)
    analysis_wav = work_dir / "activity_mono.wav"
    run(["ffmpeg", "-y", "-i", str(audio), "-vn", "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", str(analysis_wav)])
    with wave.open(str(analysis_wav), "rb") as wav:
        sample_rate = wav.getframerate()
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16).astype(np.float32)
    if samples.size == 0:
        return []
    samples /= 32768.0
    win = max(1, int(sample_rate * 0.20))
    hop = max(1, int(sample_rate * 0.10))
    rms = []
    times = []
    for start in range(0, max(1, samples.size - win + 1), hop):
        chunk = samples[start : start + win]
        rms.append(float(np.sqrt(np.mean(chunk * chunk) + 1e-12)))
        times.append(start / sample_rate)
    if not rms:
        return []
    values = np.array(rms)
    if values.size >= 5:
        kernel = np.ones(5, dtype=np.float32) / 5.0
        values = np.convolve(values, kernel, mode="same")
    floor = float(np.percentile(values, 35))
    high = float(np.percentile(values, 92))
    threshold = max(floor * 1.8, floor + (high - floor) * 0.22, 0.006)
    active = values >= threshold

    intervals: list[tuple[float, float]] = []
    current_start: float | None = None
    for idx, is_active in enumerate(active):
        t = times[idx]
        if is_active and current_start is None:
            current_start = t
        elif not is_active and current_start is not None:
            intervals.append((current_start, t + 0.2))
            current_start = None
    if current_start is not None:
        intervals.append((current_start, min(media_duration, times[-1] + 0.2)))

    merged: list[tuple[float, float]] = []
    for start, end in intervals:
        start = max(0.0, start - 0.12)
        end = min(media_duration, end + 0.20)
        if end - start < 0.35:
            continue
        if merged and start - merged[-1][1] <= 0.75:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def align_blocks_by_activity(blocks: list[LyricBlock], audio: Path, work_dir: Path, duration: float) -> list[CaptionLine]:
    if not blocks:
        return []
    intervals = detect_vocal_activity(audio, work_dir, duration)
    if not intervals:
        return distribute_blocks(blocks, duration)
    captions: list[CaptionLine] = []
    last_end = 0.0
    for idx, block in enumerate(blocks):
        start = active_time_at(intervals, idx / len(blocks))
        end = active_time_at(intervals, (idx + 1) / len(blocks))
        if idx + 1 < len(blocks):
            end = min(end, active_time_at(intervals, (idx + 1) / len(blocks)) - 0.04)
        if start < last_end:
            start = last_end + 0.03
        end = max(end, start + 0.8)
        end = min(duration, end)
        if end <= start:
            end = min(duration, start + 0.2)
        last_end = end
        captions.append(CaptionLine(max(0.0, start), end, block.text, 0.0))
    return captions


def align_blocks_to_reference_without_lrc(
    blocks: list[LyricBlock],
    reference_audio: Path,
    work_dir: Path,
    duration: float,
    model_size: str,
    language: str,
    separate_first: bool,
) -> tuple[list[CaptionLine], list[WhisperSegment], float, str]:
    alignment_audio = reference_audio
    notes: list[str] = []
    if separate_first:
        try:
            alignment_audio = separate_vocals(
                reference_audio,
                work_dir / "reference_forced_alignment",
            )
            notes.append("Demucs reference vocals")
        except Exception as exc:
            notes.append(f"Demucs fallback to full mix ({type(exc).__name__})")

    prompt = " ".join(block.text.replace("\n", " ") for block in blocks)
    segments: list[WhisperSegment] = []
    try:
        segments = transcribe(
            alignment_audio,
            model_size,
            language,
            initial_prompt=prompt,
        )
    except Exception as exc:
        notes.append(f"Whisper failed ({type(exc).__name__})")

    if segments:
        adaptive_blocks = select_best_block_lines_for_transcript(blocks, segments)
        captions = align_blocks_to_segments(adaptive_blocks, segments, duration)
        average_score = sum(caption.score for caption in captions) / max(1, len(captions))
        coverage = sum(caption.score >= 0.15 for caption in captions) / max(1, len(captions))
        if average_score >= 0.18 or coverage >= 0.45:
            notes.append(
                f"Whisper reference alignment {len(segments)} segments, "
                f"score {average_score:.2f}, coverage {coverage:.0%}"
            )
            return captions, segments, average_score, " / ".join(notes)
        notes.append(
            f"Whisper confidence low (score {average_score:.2f}, coverage {coverage:.0%})"
        )

    captions = align_blocks_by_activity(
        blocks,
        alignment_audio,
        work_dir / "reference_activity",
        duration,
    )
    notes.append("vocal-activity sequential fallback")
    return captions, segments, 0.0, " / ".join(notes)


def apply_global_offset(captions: list[CaptionLine], offset_seconds: float, duration: float) -> list[CaptionLine]:
    if abs(offset_seconds) < 0.001:
        return captions
    shifted = []
    for caption in captions:
        start = min(max(0.0, caption.start + offset_seconds), duration)
        end = min(max(start + 0.2, caption.end + offset_seconds), duration)
        shifted.append(replace(caption, start=start, end=end))
    return shifted


def apply_subtitle_preroll(captions: list[CaptionLine], pre_roll: float) -> list[CaptionLine]:
    """Advance subtitle starts and shorten the previous cue if it would overlap."""
    if pre_roll <= 0.001 or not captions:
        return captions
    adjusted: list[CaptionLine] = []
    for cue in captions:
        start = max(0.0, cue.start - pre_roll)
        if adjusted:
            previous = adjusted[-1]
            earliest = min(previous.end, previous.start + 0.05, cue.start)
            start = max(start, earliest)
            if previous.end > start:
                adjusted[-1] = replace(previous, end=start)
        adjusted.append(replace(cue, start=start))
    return adjusted


def warp_captions_to_span(
    captions: list[CaptionLine],
    source_start: float,
    source_end: float,
    target_start: float,
    target_end: float,
    duration: float,
) -> list[CaptionLine]:
    source_span = max(0.1, source_end - source_start)
    target_span = max(0.1, target_end - target_start)
    warped: list[CaptionLine] = []
    for caption in captions:
        start = target_start + (caption.start - source_start) / source_span * target_span
        end = target_start + (caption.end - source_start) / source_span * target_span
        start = min(max(0.0, start), duration)
        end = min(max(start + 0.2, end), duration)
        warped.append(CaptionLine(start, end, caption.text, caption.score, caption.sync_text))
    return warped


def auto_fit_captions_to_vocal_span(
    captions: list[CaptionLine],
    audio: Path,
    work_dir: Path,
    duration: float,
    fit_mode: str,
) -> tuple[list[CaptionLine], str]:
    if len(captions) < 2:
        return captions, "auto-fit skipped: not enough captions"
    intervals = detect_vocal_activity(audio, work_dir / "auto_fit", duration)
    if not intervals:
        return captions, "auto-fit skipped: no vocal activity detected"
    source_start = captions[0].start
    source_end = captions[-1].end
    target_start = source_start if fit_mode == "Keep LRC start, fit end" else intervals[0][0]
    target_end = intervals[-1][1]
    if source_end - source_start < 1 or target_end - target_start < 1:
        return captions, "auto-fit skipped: invalid timing span"
    fitted = warp_captions_to_span(captions, source_start, source_end, target_start, target_end, duration)
    ratio = (target_end - target_start) / max(0.1, source_end - source_start)
    return fitted, f"auto-fit {fit_mode}: {target_start:.2f}s-{target_end:.2f}s, scale {ratio:.3f}x"


def _path_to_time_axes(
    ref_frames: np.ndarray,
    perf_frames: np.ndarray,
    feature_rate: float,
) -> tuple[np.ndarray, np.ndarray]:
    ref_times = np.asarray(ref_frames, dtype=np.float64) / feature_rate
    perf_times = np.asarray(perf_frames, dtype=np.float64) / feature_rate
    order = np.argsort(ref_times)
    ref_times = ref_times[order]
    perf_times = perf_times[order]
    unique_ref: list[float] = []
    mapped_perf: list[float] = []
    for ref_time in np.unique(ref_times):
        values = perf_times[ref_times == ref_time]
        unique_ref.append(float(ref_time))
        mapped_perf.append(float(np.median(values)))
    return (
        np.asarray(unique_ref, dtype=np.float64),
        np.maximum.accumulate(np.asarray(mapped_perf, dtype=np.float64)),
    )


def _legacy_dtw_time_map(
    y_ref: np.ndarray,
    y_perf: np.ndarray,
    sample_rate: int,
) -> tuple[np.ndarray, np.ndarray]:
    import librosa

    hop_length = 2048
    ref_chroma = librosa.feature.chroma_cens(y=y_ref, sr=sample_rate, hop_length=hop_length)
    perf_chroma = librosa.feature.chroma_cens(y=y_perf, sr=sample_rate, hop_length=hop_length)
    ref_chroma /= np.maximum(1e-6, np.linalg.norm(ref_chroma, axis=0, keepdims=True))
    perf_chroma /= np.maximum(1e-6, np.linalg.norm(perf_chroma, axis=0, keepdims=True))
    length_delta = abs(ref_chroma.shape[1] - perf_chroma.shape[1]) / max(
        ref_chroma.shape[1], perf_chroma.shape[1]
    )
    band_radius = min(0.20, max(0.08, length_delta + 0.04))
    _cost, path = librosa.sequence.dtw(
        X=ref_chroma,
        Y=perf_chroma,
        metric="cosine",
        subseq=False,
        backtrack=True,
        global_constraints=True,
        band_rad=band_radius,
        step_sizes_sigma=np.asarray([[1, 1], [1, 2], [2, 1]], dtype=np.uint32),
        weights_add=np.asarray([0.0, 0.08, 0.08]),
    )
    path = np.asarray(path[::-1])
    feature_rate = sample_rate / hop_length
    return _path_to_time_axes(path[:, 0], path[:, 1], feature_rate)


def _first_audio_entry(audio: np.ndarray, sample_rate: int) -> float:
    frame_size = max(1, round(sample_rate * 0.01))
    frames = len(audio) // frame_size
    if not frames:
        return 0.0
    levels = np.sqrt(np.mean(audio[:frames * frame_size].reshape(frames, frame_size) ** 2, axis=1))
    threshold = max(0.0007, min(0.005, float(levels.max()) * 0.007))
    audible = np.flatnonzero(levels >= threshold)
    return float(audible[0] * frame_size / sample_rate) if audible.size else 0.0


def _music_sync_features(
    audio: np.ndarray,
    sample_rate: int,
    hop_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    import librosa
    from scipy.ndimage import maximum_filter1d
    from synctoolbox.feature.chroma import quantize_chroma

    chroma = librosa.feature.chroma_stft(
        y=audio,
        sr=sample_rate,
        hop_length=hop_length,
        n_fft=4096,
        n_chroma=12,
        norm=2,
    )
    chroma /= np.maximum(1e-8, np.linalg.norm(chroma, axis=0, keepdims=True))
    quantized = quantize_chroma(chroma)

    onset = np.maximum(0.0, np.diff(chroma, axis=1, prepend=chroma[:, :1]))
    local_max = maximum_filter1d(onset, size=40, axis=1, mode="nearest")
    onset = np.log1p(100.0 * onset) / (np.log1p(100.0 * local_max) + 1e-8)
    decayed = np.zeros_like(onset)
    for decay_idx in range(10):
        decayed[:, decay_idx:] += (
            1.0 / np.sqrt(decay_idx + 1)
        ) * onset[:, : onset.shape[1] - decay_idx]
    decayed /= np.maximum(1e-8, np.linalg.norm(decayed, axis=0, keepdims=True))
    return quantized, decayed


def _multiscale_dtw_time_map(
    ref_chroma: np.ndarray,
    ref_onset: np.ndarray,
    perf_chroma: np.ndarray,
    perf_onset: np.ndarray,
    feature_rate: int,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]:
    from synctoolbox.dtw.mrmsdtw import sync_via_mrmsdtw
    from synctoolbox.dtw.utils import (
        compute_optimal_chroma_shift,
        make_path_strictly_monotonic,
        shift_chroma_vectors,
    )
    from synctoolbox.feature.chroma import quantized_chroma_to_CENS

    ref_cens = quantized_chroma_to_CENS(ref_chroma, 201, 50, feature_rate)[0]
    perf_cens = quantized_chroma_to_CENS(perf_chroma, 201, 50, feature_rate)[0]
    chroma_shift = compute_optimal_chroma_shift(ref_cens, perf_cens)
    shifted_perf_chroma = shift_chroma_vectors(perf_chroma, chroma_shift)
    shifted_perf_onset = shift_chroma_vectors(perf_onset, chroma_shift)
    path = sync_via_mrmsdtw(
        f_chroma1=ref_chroma,
        f_chroma2=shifted_perf_chroma,
        f_onset1=ref_onset,
        f_onset2=shifted_perf_onset,
        input_feature_rate=feature_rate,
        step_weights=np.asarray([1.5, 1.5, 2.0]),
        threshold_rec=10**6,
        alpha=0.65,
        verbose=False,
    )
    path = make_path_strictly_monotonic(path)
    ref_axis, perf_axis = _path_to_time_axes(path[0], path[1], feature_rate)
    return ref_axis, perf_axis, int(chroma_shift), shifted_perf_chroma, shifted_perf_onset


def _alignment_feature_cost(
    ref_chroma: np.ndarray,
    ref_onset: np.ndarray,
    perf_chroma: np.ndarray,
    perf_onset: np.ndarray,
    ref_axis: np.ndarray,
    perf_axis: np.ndarray,
    feature_rate: int,
) -> float:
    ref_times = np.arange(ref_chroma.shape[1], dtype=np.float64) / feature_rate
    mapped_times = np.interp(ref_times, ref_axis, perf_axis)
    perf_indices = np.clip(
        np.rint(mapped_times * feature_rate).astype(int),
        0,
        perf_chroma.shape[1] - 1,
    )

    def cosine_cost(left: np.ndarray, right: np.ndarray) -> float:
        left_norm = np.linalg.norm(left, axis=0)
        right_norm = np.linalg.norm(right, axis=0)
        active = (left_norm > 1e-6) & (right_norm > 1e-6)
        if int(active.sum()) < 20:
            return 1.0
        similarities = np.sum(left[:, active] * right[:, active], axis=0)
        similarities /= left_norm[active] * right_norm[active]
        return float(np.mean(1.0 - np.clip(similarities, -1.0, 1.0)))

    chroma_cost = cosine_cost(ref_chroma, perf_chroma[:, perf_indices])
    onset_cost = cosine_cost(ref_onset, perf_onset[:, perf_indices])
    return 0.75 * chroma_cost + 0.25 * onset_cost


def _time_map_stats(
    ref_axis: np.ndarray,
    perf_axis: np.ndarray,
) -> tuple[float, float, float, float]:
    offsets = perf_axis - ref_axis
    low, median, high = np.percentile(offsets, [5, 50, 95])
    return float(low), float(median), float(high), float(high - low)


def _choose_alignment_method(
    multiscale_quality: float,
    legacy_quality: float,
    multiscale_spread: float,
    legacy_spread: float,
    max_stable_spread: float,
) -> str:
    multiscale_stable = multiscale_spread <= max_stable_spread
    legacy_stable = legacy_spread <= max_stable_spread
    if multiscale_stable and not legacy_stable:
        return "multiscale"
    if legacy_stable and not multiscale_stable:
        return "legacy"
    if not multiscale_stable and not legacy_stable:
        return "invalid"
    return "multiscale" if multiscale_quality <= legacy_quality + 0.025 else "legacy"


def _detect_performance_lead_in(
    ref_chroma: np.ndarray, perf_chroma: np.ndarray, feature_rate: int, max_delay: float,
) -> float:
    from scipy.ndimage import uniform_filter1d

    # Local music matches must agree across separated windows before ignoring the lead-in.
    stride = max(1, round(feature_rate / 5))
    rate = feature_rate / stride
    last_frame = (perf_chroma.shape[1] - 1) // stride
    base_reference_frame = round(47 * rate) - 1
    max_frame = min(round(max_delay * rate), last_frame - round(0.9 * base_reference_frame))
    if max_frame < round(3 * rate) or (ref_chroma.shape[1] - 1) // stride < round(47 * rate):
        return 0.0

    ref_total_sec = (ref_chroma.shape[1] - 1) / feature_rate
    windows: list[tuple[int, int]] = [(3, 17), (18, 32), (33, 47)]
    if ref_total_sec >= 70:
        upper = min(ref_total_sec - 17, 165.0)
        count = min(5, max(1, int((upper - 48) // 20) + 1))
        for start_val in np.linspace(48, upper, num=count):
            s_int = int(round(float(start_val)))
            if s_int >= windows[-1][1] + 1 and s_int + 14 <= ref_total_sec - 1:
                windows.append((s_int, s_int + 14))

    def normalize(chroma: np.ndarray) -> np.ndarray:
        smooth = uniform_filter1d(chroma, max(1, round(0.74 * feature_rate)), axis=1)[:, ::stride]
        return smooth / np.maximum(1e-8, np.linalg.norm(smooth, axis=0, keepdims=True))

    reference = normalize(ref_chroma)
    performance = normalize(perf_chroma)
    delays = np.arange(max_frame + 1)
    tempo_ratios = np.linspace(0.9, 1.1, 9)

    if len(windows) < 5:
        eligible = np.rint(tempo_ratios * base_reference_frame).astype(int)[:, None] + delays <= last_frame
        trials = []
        for start, end in windows:
            frames = np.arange(round(start * rate), round(end * rate))
            positions = np.rint(tempo_ratios[:, None] * frames).astype(int)[:, :, None] + delays
            trials.append((reference[:, frames], performance[:, np.minimum(positions, last_frame)]))
        per_window = np.asarray([
            [np.einsum("ft,frtd->rd", source, np.roll(target, pitch, axis=0)) / source.shape[1]
             for source, target in trials]
            for pitch in range(ref_chroma.shape[0])
        ])
        per_window = np.where(eligible, per_window, -np.inf)
        mean_score = per_window.mean(axis=1)
        pitch, tempo, delay = np.unravel_index(mean_score.argmax(), mean_score.shape)
        best = mean_score[pitch, tempo, delay]
        estimates = per_window[pitch].max(axis=1).argmax(axis=1)
        far = np.abs(delays - delay) > round(2 * rate)
        if (
            delay < round(3 * rate) or per_window[pitch, :, tempo, delay].min() < 0.74
            or np.max(np.abs(estimates - delay)) > round(2 * rate)
            or best - mean_score[:, :, 0].max() < 0.065
            or (far.any() and best - mean_score[:, :, far].max() < 0.035)
        ):
            return 0.0
        return float(delay / rate)

    window_scores = []
    window_elig = []
    for start, end in windows:
        frames = np.arange(round(start * rate), round(end * rate))
        elig = (np.rint(tempo_ratios * frames[-1]).astype(int)[:, None] + delays) <= last_frame
        positions = np.rint(tempo_ratios[:, None] * frames).astype(int)[:, :, None] + delays
        target = performance[:, np.minimum(positions, last_frame)]
        source = reference[:, frames]
        scores_p = np.asarray([
            np.einsum("ft,frtd->rd", source, np.roll(target, pitch, axis=0)) / source.shape[1]
            for pitch in range(ref_chroma.shape[0])
        ])
        window_scores.append(scores_p)
        window_elig.append(elig)

    per_window = np.stack(window_scores, axis=1)
    elig_mask = np.stack(window_elig, axis=0)[None, :, :, :]
    valid_counts = elig_mask.sum(axis=1)
    k = len(windows) - 2
    masked = np.where(elig_mask, per_window, -1.0)
    top_k = np.partition(masked, len(windows) - k, axis=1)[:, -k:, :, :]
    agg_score = np.where(valid_counts >= k, top_k.mean(axis=1), -np.inf)
    min_in_top = top_k.min(axis=1)

    pitch, tempo, delay = np.unravel_index(agg_score.argmax(), agg_score.shape)
    best = agg_score[pitch, tempo, delay]
    if not np.isfinite(best):
        return 0.0
    w_at_pt = masked[pitch, :, tempo, :]
    w_valid = elig_mask[0, :, tempo, delay]
    w_est = w_at_pt.argmax(axis=1)
    agree = w_valid & (np.abs(w_est - delay) <= round(2.5 * rate)) & (w_at_pt[:, delay] >= 0.68)
    far = np.abs(delays - delay) > round(2.5 * rate)
    if (
        delay < round(3 * rate)
        or min_in_top[pitch, tempo, delay] < 0.70
        or int(agree.sum()) < min(3, k)
        or best - agg_score[:, :, 0].max() < 0.055
        or (far.any() and best - agg_score[:, :, far].max() < 0.035)
    ):
        return 0.0
    return float(delay / rate)


def _detect_performance_lead_out(
    ref_chroma: np.ndarray, perf_chroma: np.ndarray, feature_rate: int, max_trim: float,
) -> float:
    ref_dur = ref_chroma.shape[1] / feature_rate
    perf_dur = perf_chroma.shape[1] / feature_rate
    extra = perf_dur - ref_dur
    if extra < 4.0 or ref_dur < 47.0:
        return 0.0
    return _detect_performance_lead_in(
        ref_chroma[:, ::-1], perf_chroma[:, ::-1], feature_rate, min(max_trim, extra + 8.0),
    )


def _locate_song_in_long_video(
    ref_chroma: np.ndarray, perf_chroma: np.ndarray, feature_rate: int,
) -> tuple[float, float] | None:
    """Locate a single song inside a long multi-song video via coarse chroma correlation."""
    from scipy.ndimage import uniform_filter1d

    stride = max(1, round(feature_rate * 0.5))
    rate = feature_rate / stride
    ref_dur = ref_chroma.shape[1] / feature_rate
    if ref_dur < 30.0 or perf_chroma.shape[1] <= ref_chroma.shape[1]:
        return None

    def coarse(chroma: np.ndarray) -> np.ndarray:
        sm = uniform_filter1d(chroma, max(1, round(1.5 * feature_rate)), axis=1)[:, ::stride]
        return sm / np.maximum(1e-8, np.linalg.norm(sm, axis=0, keepdims=True))

    ref_c = coarse(ref_chroma)
    perf_c = coarse(perf_chroma)
    win_len = ref_c.shape[1]
    if perf_c.shape[1] <= win_len + 4:
        return None
    # Subsample every 2 frames (1 Hz) inside the window for fast cross-correlation across 1-hour videos.
    step = 2
    ref_sub = ref_c[:, ::step]
    n_lags = perf_c.shape[1] - win_len + 1
    scores = np.empty((ref_c.shape[0], n_lags), dtype=np.float32)
    for pitch in range(ref_c.shape[0]):
        rolled = np.roll(perf_c, pitch, axis=0)
        acc = np.zeros(n_lags, dtype=np.float32)
        for col_idx in range(ref_sub.shape[1]):
            offset = col_idx * step
            acc += ref_sub[:, col_idx] @ rolled[:, offset : offset + n_lags]
        scores[pitch] = acc / max(1, ref_sub.shape[1])
    best_per_lag = scores.max(axis=0)
    best_lag = int(best_per_lag.argmax())
    best_score = float(best_per_lag[best_lag])
    far = np.abs(np.arange(n_lags) - best_lag) > round(20.0 * rate)
    margin = best_score - float(best_per_lag[far].max()) if far.any() else best_score
    if best_score < 0.65 or margin < 0.035:
        return None
    start_sec = max(0.0, best_lag / rate - 12.0)
    end_sec = min(perf_chroma.shape[1] / feature_rate, best_lag / rate + ref_dur * 1.12 + 12.0)
    return start_sec, end_sec


def build_dtw_time_map(reference_audio: Path, performance_audio: Path, work_dir: Path) -> tuple[np.ndarray, np.ndarray, str]:
    import librosa

    work_dir.mkdir(parents=True, exist_ok=True)
    sample_rate = 22050
    feature_rate = 50
    hop_length = sample_rate // feature_rate
    y_ref, _ = librosa.load(str(reference_audio), sr=sample_rate, mono=True)
    y_perf, _ = librosa.load(str(performance_audio), sr=sample_rate, mono=True)
    if y_ref.size < sample_rate or y_perf.size < sample_rate:
        raise gr.Error("Reference audio DTW failed: audio is too short.")
    reference_duration = y_ref.size / sample_rate
    performance_duration = y_perf.size / sample_rate
    max_lead_in = 180.0
    max_lead_out = 120.0

    def duration_error() -> gr.Error:
        return gr.Error(
            f"레퍼런스({reference_duration:.1f}초)와 공연({performance_duration:.1f}초)의 길이 차이가 너무 커서 "
            "안전하게 정렬할 수 없습니다. 오프닝을 제외할 근거가 부족하거나 본편 길이 차이가 큽니다."
        )

    if reference_duration > performance_duration * 1.18:
        raise duration_error()
    ref_chroma, ref_onset = _music_sync_features(y_ref, sample_rate, hop_length)
    perf_chroma, perf_onset = _music_sync_features(y_perf, sample_rate, hop_length)
    lead_in = 0.0
    lead_out = 0.0
    if performance_duration > reference_duration * 1.18 + max_lead_in + max_lead_out:
        located = _locate_song_in_long_video(ref_chroma, perf_chroma, feature_rate)
        if located is None:
            raise duration_error()
        coarse_start, coarse_end = located
        start_frame = round(coarse_start * feature_rate)
        end_frame = min(perf_chroma.shape[1], round(coarse_end * feature_rate))
        lead_in = start_frame / feature_rate
        lead_out = (perf_chroma.shape[1] - end_frame) / feature_rate
        y_perf = y_perf[start_frame * hop_length : min(y_perf.size, end_frame * hop_length)]
        perf_chroma = perf_chroma[:, start_frame:end_frame]
        perf_onset = perf_onset[:, start_frame:end_frame]
        performance_duration = perf_chroma.shape[1] / feature_rate + lead_in
    extra = (perf_chroma.shape[1] / feature_rate) - reference_duration
    if extra >= 5.0:
        proposed = _detect_performance_lead_in(
            ref_chroma, perf_chroma, feature_rate, min(max_lead_in, extra + 8),
        )
        frames = round(proposed * feature_rate)
        if frames and reference_duration <= (perf_chroma.shape[1] / feature_rate - frames / feature_rate) * 1.18:
            lead_in += frames / feature_rate
            y_perf = y_perf[frames * hop_length:]
            perf_chroma = perf_chroma[:, frames:]
            perf_onset = perf_onset[:, frames:]
    aligned_performance_duration = perf_chroma.shape[1] / feature_rate
    remaining_extra = aligned_performance_duration - reference_duration
    if remaining_extra >= 4.0:
        proposed_out = _detect_performance_lead_out(
            ref_chroma, perf_chroma, feature_rate, min(max_lead_out, remaining_extra + 8),
        )
        out_frames = round(proposed_out * feature_rate)
        if out_frames and out_frames < perf_chroma.shape[1] and reference_duration <= (aligned_performance_duration - out_frames / feature_rate) * 1.18:
            lead_out += out_frames / feature_rate
            y_perf = y_perf[: max(sample_rate, y_perf.size - out_frames * hop_length)]
            perf_chroma = perf_chroma[:, : perf_chroma.shape[1] - out_frames]
            perf_onset = perf_onset[:, : perf_onset.shape[1] - out_frames]
            aligned_performance_duration -= out_frames / feature_rate
    if max(reference_duration, aligned_performance_duration) > min(reference_duration, aligned_performance_duration) * 1.18:
        raise duration_error()
    multiscale_result = None
    multiscale_error = ""
    try:
        multiscale_result = _multiscale_dtw_time_map(
            ref_chroma,
            ref_onset,
            perf_chroma,
            perf_onset,
            feature_rate,
        )
    except Exception as exc:
        multiscale_error = f"{type(exc).__name__}: {exc}"

    legacy_result = None
    legacy_error = ""
    try:
        legacy_result = _legacy_dtw_time_map(y_ref, y_perf, sample_rate)
    except Exception as exc:
        legacy_error = f"{type(exc).__name__}: {exc}"

    if multiscale_result is None and legacy_result is None:
        raise gr.Error(
            "새 정렬과 기존 정렬이 모두 실패했습니다. "
            f"multiscale={multiscale_error}; legacy={legacy_error}"
        )

    chroma_shift = 0
    shifted_perf_chroma = perf_chroma
    shifted_perf_onset = perf_onset
    multiscale_quality = float("inf")
    multiscale_spread = float("inf")
    multi_low = multi_median = multi_high = 0.0
    if multiscale_result is not None:
        (
            multiscale_ref,
            multiscale_perf,
            chroma_shift,
            shifted_perf_chroma,
            shifted_perf_onset,
        ) = multiscale_result
        multiscale_quality = _alignment_feature_cost(
            ref_chroma,
            ref_onset,
            shifted_perf_chroma,
            shifted_perf_onset,
            multiscale_ref,
            multiscale_perf,
            feature_rate,
        )
        multi_low, multi_median, multi_high, multiscale_spread = _time_map_stats(
            multiscale_ref, multiscale_perf
        )

    legacy_quality = float("inf")
    legacy_spread = float("inf")
    legacy_low = legacy_median = legacy_high = 0.0
    if legacy_result is not None:
        legacy_ref, legacy_perf = legacy_result
        legacy_quality = _alignment_feature_cost(
            ref_chroma,
            ref_onset,
            shifted_perf_chroma,
            shifted_perf_onset,
            legacy_ref,
            legacy_perf,
            feature_rate,
        )
        legacy_low, legacy_median, legacy_high, legacy_spread = _time_map_stats(
            legacy_ref, legacy_perf
        )

    max_stable_spread = max(
        12.0, min(reference_duration, aligned_performance_duration) * 0.10
    )
    if multiscale_result is None:
        selected = "legacy" if legacy_spread <= max_stable_spread else "invalid"
    elif legacy_result is None:
        selected = "multiscale" if multiscale_spread <= max_stable_spread else "invalid"
    else:
        selected = _choose_alignment_method(
            multiscale_quality,
            legacy_quality,
            multiscale_spread,
            legacy_spread,
            max_stable_spread,
        )
    if selected == "invalid":
        raise gr.Error(
            "새 정렬과 기존 정렬 모두 시간축 변동이 너무 큽니다. "
            "반복 구간을 잘못 연결할 가능성이 있어 결과 생성을 중단했습니다."
        )

    disagreement_95 = 0.0
    if multiscale_result is not None and legacy_result is not None:
        comparison_times = np.linspace(
            0.0,
            min(multiscale_ref[-1], legacy_ref[-1]),
            num=500,
        )
        disagreement = np.abs(
            np.interp(comparison_times, multiscale_ref, multiscale_perf)
            - np.interp(comparison_times, legacy_ref, legacy_perf)
        )
        disagreement_95 = float(np.percentile(disagreement, 95))
        np.savez(work_dir / "timing_consensus.npz", reference=comparison_times,
                 first=np.interp(comparison_times, multiscale_ref, multiscale_perf) + lead_in,
                 second=np.interp(comparison_times, legacy_ref, legacy_perf) + lead_in)
    if selected == "multiscale":
        ref_axis, perf_axis = multiscale_ref, multiscale_perf
        offset_low, offset_mid, offset_high = multi_low, multi_median, multi_high
    else:
        ref_axis, perf_axis = legacy_ref, legacy_perf
        offset_low, offset_mid, offset_high = legacy_low, legacy_median, legacy_high

    if lead_in:
        perf_axis = perf_axis + lead_in
        offset_low += lead_in
        offset_mid += lead_in
        offset_high += lead_in
    diagnostics = {
        "selected": selected,
        "chroma_shift": chroma_shift,
        "performance_lead_in_seconds": lead_in,
        "performance_lead_out_seconds": lead_out,
        "performance_song_start_seconds": map_reference_time(
            _first_audio_entry(y_ref, sample_rate), ref_axis, perf_axis, y_perf.size / sample_rate + lead_in,
        ),
        "multiscale_quality": (
            multiscale_quality if np.isfinite(multiscale_quality) else None
        ),
        "legacy_quality": legacy_quality if np.isfinite(legacy_quality) else None,
        "multiscale_offset_spread": (
            multiscale_spread if np.isfinite(multiscale_spread) else None
        ),
        "legacy_offset_spread": (
            legacy_spread if np.isfinite(legacy_spread) else None
        ),
        "candidate_disagreement_95_seconds": disagreement_95,
        "multiscale_error": multiscale_error,
        "legacy_error": legacy_error,
    }
    (work_dir / "alignment_candidates.json").write_text(
        json.dumps(diagnostics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    status = (
        f"alignment {selected}, chroma shift {chroma_shift:+d}, "
        f"quality multi {multiscale_quality:.3f} / legacy {legacy_quality:.3f}, "
        f"candidate diff95 {disagreement_95:.2f}s, "
        f"offset median {offset_mid:+.2f}s "
        f"(5-95% {offset_low:+.2f}s to {offset_high:+.2f}s)"
    )
    if lead_in:
        status += f" / 공연 선행 구간 {lead_in:.2f}초는 정렬에서만 제외"
    if lead_out:
        status += f" / 공연 후행 구간 {lead_out:.2f}초는 정렬에서만 제외"
    return ref_axis, perf_axis, status


def map_reference_time(seconds: float, ref_axis: np.ndarray, perf_axis: np.ndarray, performance_duration: float) -> float:
    if ref_axis.size == 0:
        return min(max(0.0, seconds), performance_duration)
    mapped = float(np.interp(seconds, ref_axis, perf_axis, left=perf_axis[0], right=perf_axis[-1]))
    return min(max(0.0, mapped), performance_duration)


def warp_captions_with_dtw(
    captions: list[CaptionLine],
    reference_audio: Path,
    performance_audio: Path,
    work_dir: Path,
    performance_duration: float,
    *,
    isolate: bool = False,
) -> tuple[list[CaptionLine], str]:
    dtw_dir = work_dir / "dtw"
    if isolate:
        dtw_dir.mkdir(parents=True, exist_ok=True)
        result = dtw_dir / "time_map.npz"
        try:
            run([sys.executable, str(Path(__file__).resolve()), "--dtw-worker",
                 str(reference_audio.resolve()), str(performance_audio.resolve()), str(dtw_dir.resolve())])
            with np.load(result, allow_pickle=False) as payload:
                ref_axis, perf_axis, status = payload["reference"], payload["performance"], str(payload["status"].item())
        except (OSError, RuntimeError, ValueError) as exc:
            (dtw_dir / "worker_error.txt").write_text(str(exc), encoding="utf-8")
            raise gr.Error("원곡 오디오 정렬 프로세스가 완료되지 않았습니다.") from exc
    else:
        ref_axis, perf_axis, status = build_dtw_time_map(reference_audio, performance_audio, dtw_dir)
    return _warp_caption_intervals(captions, ref_axis, perf_axis, performance_duration), status


def _warp_caption_intervals(captions, ref_axis, perf_axis, performance_duration):
    raw_starts: list[float] = []
    raw_ends: list[float] = []
    for caption in captions:
        raw_starts.append(map_reference_time(caption.start, ref_axis, perf_axis, performance_duration))
        raw_ends.append(map_reference_time(caption.end, ref_axis, perf_axis, performance_duration))

    starts: list[float] = []
    for raw_start in raw_starts:
        start = raw_start if not starts else max(raw_start, starts[-1] + 0.12)
        starts.append(min(start, performance_duration))

    warped: list[CaptionLine] = []
    for idx, caption in enumerate(captions):
        start = starts[idx]
        end = min(performance_duration, max(start + 0.20, raw_ends[idx]))
        if idx + 1 < len(starts):
            end = min(end, starts[idx + 1] - 0.04)
        if end <= start:
            raise gr.Error(f"DTW produced an invalid subtitle interval at block {idx + 1}.")
        warped.append(replace(caption, start=start, end=end))
    return warped


def _forced_alignment_chunks(item_count: int) -> list[tuple[int, int]]:
    chunks: set[tuple[int, int]] = set()
    for size, stride in ((6, 6), (8, 4)):
        for start in range(0, item_count, stride):
            end = min(item_count, start + size)
            if end - start >= 3:
                chunks.add((start, end))
        if item_count >= 3:
            chunks.add((max(0, item_count - size), item_count))
    return sorted(chunks)


def _select_forced_timing_consensus(
    caption: CaptionLine,
    candidates: list[ForcedTimingCandidate],
) -> tuple[float, float] | None:
    valid = [
        candidate
        for candidate in candidates
        if abs(candidate.start - caption.start) <= 3.0
        and candidate.end > candidate.start + 0.08
    ]
    if len(valid) < 2:
        return None

    pairs: list[tuple[float, ForcedTimingCandidate, ForcedTimingCandidate]] = []
    for left_index, left in enumerate(valid):
        for right in valid[left_index + 1 :]:
            if left.source == right.source:
                continue
            start_difference = abs(left.start - right.start)
            end_difference = abs(left.end - right.end)
            pairs.append((start_difference + 0.15 * end_difference, left, right))
    if not pairs:
        return None

    _, left, right = min(pairs, key=lambda pair: pair[0])
    if abs(left.start - right.start) > 0.60:
        return None
    if (
        left.collapsed_ratio >= 0.75
        and right.collapsed_ratio >= 0.75
        and max(left.confidence, right.confidence) < 0.04
    ):
        return None

    start = float(np.median([left.start, right.start]))
    support = [
        candidate
        for candidate in valid
        if abs(candidate.start - start) <= 0.45
        and candidate.confidence >= 0.08
        and candidate.collapsed_ratio < 0.70
    ]
    source_count = len({candidate.source for candidate in support})
    strong_pair = (
        abs(left.start - right.start) <= 0.15
        and min(left.confidence, right.confidence) >= 0.25
        and max(left.collapsed_ratio, right.collapsed_ratio) < 0.50
    )
    max_adjustment = 2.8 if source_count >= 3 or strong_pair else 1.0
    if abs(start - caption.start) > max_adjustment:
        return None

    end = caption.end
    if (
        abs(left.end - right.end) <= 1.0
        and min(left.end, right.end) > start + 0.35
    ):
        proposed_end = float(np.median([left.end, right.end]))
        if abs(proposed_end - caption.end) <= 3.0:
            end = proposed_end
    return start, end


def _select_first_line_acoustic_start(
    caption: CaptionLine,
    next_start: float,
    candidates: list[ForcedTimingCandidate],
) -> float | None:
    if caption.start > 1.5:
        return None
    pairs: list[tuple[float, ForcedTimingCandidate, ForcedTimingCandidate]] = []
    for left_index, left in enumerate(candidates):
        for right in candidates[left_index + 1 :]:
            if left.source == right.source:
                continue
            if min(left.confidence, right.confidence) < 0.15:
                continue
            if max(left.collapsed_ratio, right.collapsed_ratio) >= 0.60:
                continue
            difference = abs(left.start - right.start)
            if difference <= 0.35:
                pairs.append((difference, left, right))
    if not pairs:
        return None

    _, left, right = min(pairs, key=lambda pair: pair[0])
    start = float(np.median([left.start, right.start]))
    if start <= caption.start + 0.35 or start > caption.start + 4.0:
        return None
    if start >= next_start - 0.35:
        return None
    return start


def _candidate_source_bounds(source: str) -> tuple[int, int] | None:
    match = re.fullmatch(r"(\d+)-(\d+)", source)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def _select_interlude_boundary_timing(
    index: int,
    captions: list[CaptionLine],
    candidates: list[ForcedTimingCandidate],
) -> tuple[float, float] | None:
    caption = captions[index]
    gap_before = index > 0 and caption.start - captions[index - 1].end >= 4.0
    gap_after = index + 1 < len(captions) and captions[index + 1].start - caption.end >= 4.0
    if not gap_before and not gap_after:
        return None

    valid = [
        candidate
        for candidate in candidates
        if candidate.confidence >= 0.015
        and candidate.collapsed_ratio < 0.70
        and candidate.end > candidate.start + 0.35
    ]
    if gap_before:
        line_number = index + 1
        anchored = [
            candidate
            for candidate in valid
            if (bounds := _candidate_source_bounds(candidate.source)) is not None
            and bounds[0] == line_number
        ]
        if len(anchored) >= 2 and max(c.start for c in anchored) - min(c.start for c in anchored) <= 0.35:
            start = float(np.median([candidate.start for candidate in anchored]))
            end = float(np.median([candidate.end for candidate in anchored]))
            if abs(start - caption.start) <= 3.0:
                return start, end

    if gap_after and len(valid) >= 3:
        starts = [candidate.start for candidate in valid]
        if max(starts) - min(starts) <= 2.0:
            start = float(np.median(starts))
            end = float(np.median([candidate.end for candidate in valid]))
            if abs(start - caption.start) <= 2.5:
                return start, end
    return None


def _select_contextual_pair_timing(
    index: int,
    caption: CaptionLine,
    candidates: list[ForcedTimingCandidate],
) -> tuple[float, float] | None:
    line_number = index + 1
    contextual = [
        candidate
        for candidate in candidates
        if (bounds := _candidate_source_bounds(candidate.source)) is not None
        and bounds[0] < line_number
        and candidate.confidence >= 0.07
        and candidate.collapsed_ratio < 0.70
        and candidate.end > candidate.start + 0.35
    ]
    pairs: list[tuple[float, ForcedTimingCandidate, ForcedTimingCandidate]] = []
    for left_index, left in enumerate(contextual):
        for right in contextual[left_index + 1 :]:
            if left.source == right.source:
                continue
            difference = abs(left.start - right.start)
            if difference <= 0.60:
                pairs.append((difference, left, right))
    if not pairs:
        return None

    _, left, right = min(pairs, key=lambda pair: pair[0])
    start = float(np.median([left.start, right.start]))
    if not 1.0 < abs(start - caption.start) <= 2.5:
        return None
    end = float(np.median([left.end, right.end]))
    return start, end


@lru_cache(maxsize=2)
def _load_forced_alignment_model(device: str):
    import stable_whisper

    return stable_whisper.load_model("base", device=device)


def infer_lyric_language(blocks: list[LyricBlock], configured_language: str) -> str | None:
    if configured_language != "auto":
        return configured_language
    text = "\n".join(block.sync_text for block in blocks)
    hangul_count = len(re.findall(r"[\uac00-\ud7a3]", text))
    kana_count = len(re.findall(r"[\u3040-\u30ff]", text))
    latin_count = len(re.findall(r"[A-Za-z]", text))
    if hangul_count >= max(1, kana_count, latin_count):
        return "ko"
    if kana_count >= max(1, hangul_count):
        return "ja"
    if latin_count:
        return "en"
    return None


def refine_captions_with_performance_vocals(
    captions: list[CaptionLine],
    blocks: list[LyricBlock],
    vocal_audio: Path,
    work_dir: Path,
    duration: float,
    language: str,
) -> tuple[list[CaptionLine], str]:
    if len(captions) < 3 or len(captions) != len(blocks):
        return captions, "vocal refinement skipped: caption/block count mismatch"

    try:
        import librosa

        samples, sample_rate = librosa.load(vocal_audio, sr=16000, mono=True)
        device = "cuda" if torch_cuda_available() else "cpu"
        model = _load_forced_alignment_model(device)
        candidates: list[list[ForcedTimingCandidate]] = [[] for _ in captions]
        diagnostics: list[dict[str, object]] = []

        align_language = infer_lyric_language(blocks, language)
        for start_index, end_index in _forced_alignment_chunks(len(captions)):
            window_start = max(0.0, captions[start_index].start - 1.5)
            window_end = min(duration, captions[end_index - 1].end + 1.5)
            clip = samples[
                int(window_start * sample_rate) : int(window_end * sample_rate)
            ]
            text = "\n".join(
                captions[index].sync_text or blocks[index].sync_text
                for index in range(start_index, end_index)
            )
            result = model.align(
                clip,
                text,
                language=align_language,
                original_split=True,
                nonspeech_skip=2.0,
                failure_threshold=0.5,
            )
            segments = result.to_dict().get("segments", []) if result else []
            if len(segments) != end_index - start_index:
                diagnostics.append(
                    {
                        "source": f"{start_index + 1}-{end_index}",
                        "error": f"expected {end_index - start_index} segments, got {len(segments)}",
                    }
                )
                continue

            source = f"{start_index + 1}-{end_index}"
            for offset, segment in enumerate(segments):
                words = segment.get("words") or []
                probabilities = [
                    float(word.get("probability") or 0.0) for word in words
                ]
                collapsed_ratio = sum(
                    float(word.get("end") or 0.0) - float(word.get("start") or 0.0) < 0.04
                    for word in words
                ) / max(1, len(words))
                candidate = ForcedTimingCandidate(
                    start=window_start + float(segment.get("start") or 0.0),
                    end=window_start + float(segment.get("end") or 0.0),
                    confidence=sum(probabilities) / max(1, len(probabilities)),
                    collapsed_ratio=collapsed_ratio,
                    source=source,
                )
                candidates[start_index + offset].append(candidate)

        proposed = [
            _select_forced_timing_consensus(caption, line_candidates)
            for caption, line_candidates in zip(captions, candidates)
        ]
        interlude_boundaries = 0
        for index, timing in enumerate(proposed):
            if timing is not None:
                continue
            boundary_timing = _select_interlude_boundary_timing(
                index, captions, candidates[index]
            )
            if boundary_timing is not None:
                proposed[index] = boundary_timing
                interlude_boundaries += 1
        contextual_corrections = 0
        for index, timing in enumerate(proposed):
            if timing is not None:
                continue
            contextual_timing = _select_contextual_pair_timing(
                index, captions[index], candidates[index]
            )
            if contextual_timing is not None:
                proposed[index] = contextual_timing
                contextual_corrections += 1
        first_line_anchor = None
        if proposed and len(captions) > 1 and proposed[0] is None:
            first_line_anchor = _select_first_line_acoustic_start(
                captions[0], captions[1].start, candidates[0]
            )
            if first_line_anchor is not None:
                proposed[0] = (first_line_anchor, captions[0].end)
        starts = [
            timing[0] if timing is not None else caption.start
            for caption, timing in zip(captions, proposed)
        ]
        for index in range(1, len(starts)):
            if starts[index] <= starts[index - 1] + 0.12:
                starts[index] = captions[index].start
            if starts[index] <= starts[index - 1] + 0.12:
                starts[index] = starts[index - 1] + 0.12

        refined: list[CaptionLine] = []
        accepted = 0
        extended_local = 0
        for index, caption in enumerate(captions):
            start = min(duration, max(0.0, starts[index]))
            next_start = starts[index + 1] if index + 1 < len(starts) else duration
            proposed_end = proposed[index][1] if proposed[index] is not None else caption.end
            end = min(duration, proposed_end, next_start - 0.05)
            if end <= start + 0.20:
                end = min(duration, max(start + 0.20, next_start - 0.05))
            refined.append(
                CaptionLine(start, end, caption.text, caption.score, caption.sync_text)
            )
            if proposed[index] is not None:
                accepted += 1
                if abs(start - caption.start) > 1.0:
                    extended_local += 1
            diagnostics.append(
                {
                    "index": index + 1,
                    "dtw_start": caption.start,
                    "refined_start": start,
                    "accepted": proposed[index] is not None,
                    "candidates": [
                        candidate.__dict__ for candidate in candidates[index]
                    ],
                }
            )

        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "vocal_refinement.json").write_text(
            json.dumps(diagnostics, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return (
            refined,
            f"LRC-text forced-alignment consensus {accepted}/{len(captions)} lines ({device})"
            + f" / extended local correction {extended_local} lines"
            + f" / interlude boundary correction {interlude_boundaries} lines"
            + f" / contextual correction {contextual_corrections} lines"
            + (
                f" / first-line acoustic anchor {first_line_anchor:.2f}s"
                if first_line_anchor is not None
                else ""
            ),
        )
    except Exception as exc:
        return captions, f"vocal refinement fallback to DTW: {type(exc).__name__}: {exc}"


def validate_caption_sequence(captions: list[CaptionLine], expected_count: int) -> None:
    if len(captions) != expected_count:
        raise gr.Error(
            f"입력 가사 블록은 {expected_count}개지만 생성된 자막은 {len(captions)}개입니다. "
            "입력 블록을 잃지 않도록 생성을 중단했습니다."
        )
    for idx, caption in enumerate(captions):
        if caption.end <= caption.start:
            raise gr.Error(f"{idx + 1}번 자막의 종료 시각이 시작 시각보다 빠릅니다.")
        if idx and caption.start < captions[idx - 1].end - 1e-6:
            raise gr.Error(
                f"{idx}번과 {idx + 1}번 자막 시간이 겹칩니다. 잘못된 결과 생성을 중단했습니다."
            )


def parse_time_value(value: str) -> float:
    value = value.strip()
    if not value:
        raise ValueError("empty time")
    parts = value.split(":")
    if len(parts) == 1:
        return float(parts[0])
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    raise ValueError(f"invalid time: {value}")


def parse_timing_anchors(anchor_text: str, block_count: int, duration: float) -> list[tuple[int, float]]:
    anchors: list[tuple[int, float]] = []
    for raw in anchor_text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = re.match(r"^(\d+)\s*(?:=|:|,)\s*([0-9:.]+)\s*$", line)
        if not match:
            raise gr.Error(f"Timing anchors 형식이 잘못됐습니다: {line}")
        index = int(match.group(1))
        if index < 1 or index > block_count:
            raise gr.Error(f"Timing anchor 번호 {index}가 자막 블록 범위를 벗어났습니다. 현재 블록 수: {block_count}")
        seconds = parse_time_value(match.group(2))
        if seconds < 0 or seconds > duration:
            raise gr.Error(f"Timing anchor 시간이 영상 범위를 벗어났습니다: {line}")
        anchors.append((index - 1, seconds))
    if not anchors:
        raise gr.Error("Manual anchors 모드에서는 Timing anchors에 최소 1개 이상의 기준점을 입력해야 합니다.")
    anchors = sorted(set(anchors))
    for prev, current in zip(anchors, anchors[1:]):
        if current[1] <= prev[1]:
            raise gr.Error("Timing anchors 시간은 블록 번호가 커질수록 증가해야 합니다.")
    return anchors


def align_blocks_by_anchors(blocks: list[LyricBlock], anchor_text: str, duration: float) -> list[CaptionLine]:
    if not blocks:
        return []
    anchors = parse_timing_anchors(anchor_text, len(blocks), duration)
    n = len(blocks)
    starts = [0.0] * n

    first_idx, first_time = anchors[0]
    if first_idx == 0:
        for i in range(0, first_idx + 1):
            starts[i] = first_time
    else:
        step = min(3.0, first_time / max(1, first_idx))
        for i in range(0, first_idx + 1):
            starts[i] = max(0.0, first_time - (first_idx - i) * step)

    for (left_idx, left_time), (right_idx, right_time) in zip(anchors, anchors[1:]):
        span = max(1, right_idx - left_idx)
        for i in range(left_idx, right_idx + 1):
            ratio = (i - left_idx) / span
            starts[i] = left_time + (right_time - left_time) * ratio

    last_idx, last_time = anchors[-1]
    if last_idx < n - 1:
        remaining = n - 1 - last_idx
        step = max(0.5, (max(last_time + 0.5, duration - 0.5) - last_time) / max(1, remaining))
        for i in range(last_idx, n):
            starts[i] = min(duration, last_time + (i - last_idx) * step)

    captions = []
    for idx, block in enumerate(blocks):
        start = min(max(0.0, starts[idx]), duration)
        if idx + 1 < n:
            end = min(duration, max(start + 0.2, starts[idx + 1] - 0.05))
        else:
            end = min(duration, start + 3.0)
        captions.append(CaptionLine(start, end, block.text, 1.0))
    return captions


def _expand_lrc_items_for_blocks(blocks: list[LyricBlock], items: list[TimedLyric]) -> list[TimedLyric]:
    """Create one timing slot per block without combining display text."""
    if len(blocks) <= len(items):
        return items

    counts = [1] * len(items)
    text_lengths = np.asarray(
        [max(1, len(normalize_for_lyric_match(item.text))) for item in items], dtype=float
    )
    durations = np.asarray([max(0.2, item.end - item.start) for item in items], dtype=float)
    median_text = max(1.0, float(np.median(text_lengths)))
    median_duration = max(0.2, float(np.median(durations)))

    for _ in range(len(blocks) - len(items)):
        priorities = [
            (text_lengths[idx] / counts[idx]) / median_text
            + 0.20 * min(2.0, (durations[idx] / counts[idx]) / median_duration)
            for idx in range(len(items))
        ]
        counts[int(np.argmax(priorities))] += 1

    expanded: list[TimedLyric] = []
    block_cursor = 0
    for item, part_count in zip(items, counts):
        assigned = blocks[block_cursor : block_cursor + part_count]
        weights = np.sqrt(
            np.asarray(
                [max(1, len(normalize_for_lyric_match(block.sync_text))) for block in assigned],
                dtype=float,
            )
        )
        weights /= max(1e-9, float(weights.sum()))
        boundaries = [item.start]
        for fraction in np.cumsum(weights)[:-1]:
            boundaries.append(item.start + (item.end - item.start) * float(fraction))
        boundaries.append(item.end)
        for part_idx in range(part_count):
            start = boundaries[part_idx]
            end = max(start + 0.20, boundaries[part_idx + 1])
            expanded.append(TimedLyric(start, min(item.end, end), item.text, part_count > 1))
        block_cursor += part_count
    return expanded


def _compress_lrc_items_for_blocks(blocks: list[LyricBlock], items: list[TimedLyric]) -> list[TimedLyric]:
    if len(blocks) >= len(items):
        return items
    compressed: list[TimedLyric] = []
    for block_idx in range(len(blocks)):
        start_idx = round(block_idx * len(items) / len(blocks))
        end_idx = round((block_idx + 1) * len(items) / len(blocks))
        grouped = items[start_idx : max(start_idx + 1, end_idx)]
        compressed.append(
            TimedLyric(grouped[0].start, grouped[-1].end, " ".join(item.text for item in grouped))
        )
    return compressed


def _match_blocks_and_lrc_groups(
    blocks: list[LyricBlock],
    items: list[TimedLyric],
) -> tuple[list[TimedLyric] | None, float]:
    """Match skipped LRC rows and split/combined lyric rows using text similarity."""
    n = len(blocks)
    m = len(items)
    negative = -1e9
    dp = [[negative] * (m + 1) for _ in range(n + 1)]
    back: list[list[tuple[int, int, str, int, int, float] | None]] = [
        [None] * (m + 1) for _ in range(n + 1)
    ]
    dp[0][0] = 0.0

    for block_idx in range(n + 1):
        for item_idx in range(m + 1):
            current = dp[block_idx][item_idx]
            if current <= negative / 2:
                continue
            if item_idx < m and current - 0.12 > dp[block_idx][item_idx + 1]:
                dp[block_idx][item_idx + 1] = current - 0.12
                back[block_idx][item_idx + 1] = (block_idx, item_idx, "skip", 0, 1, 0.0)

            for block_count in range(1, min(3, n - block_idx) + 1):
                for item_count in range(1, min(3, m - item_idx) + 1):
                    if block_count > 1 and item_count > 1:
                        continue
                    block_text = " ".join(
                        block.sync_text for block in blocks[block_idx : block_idx + block_count]
                    )
                    item_text = " ".join(item.text for item in items[item_idx : item_idx + item_count])
                    score = similarity(block_text, item_text)
                    candidate = current + score - 0.04 * (block_count + item_count - 2)
                    next_block = block_idx + block_count
                    next_item = item_idx + item_count
                    if candidate > dp[next_block][next_item]:
                        dp[next_block][next_item] = candidate
                        back[next_block][next_item] = (
                            block_idx,
                            item_idx,
                            "align",
                            block_count,
                            item_count,
                            score,
                        )

    block_idx, item_idx = n, m
    groups: list[tuple[int, int, int, int, float]] = []
    while block_idx or item_idx:
        previous = back[block_idx][item_idx]
        if previous is None:
            return None, 0.0
        prev_block, prev_item, kind, _block_count, _item_count, score = previous
        if kind == "align":
            groups.append((prev_block, block_idx, prev_item, item_idx, score))
        block_idx, item_idx = prev_block, prev_item
    groups.reverse()

    average_score = sum(group[4] for group in groups) / max(1, len(groups))
    if average_score < 0.22:
        return None, average_score

    timing_items: list[TimedLyric] = []
    for block_start, block_end, item_start, item_end, _score in groups:
        grouped_items = items[item_start:item_end]
        grouped_blocks = blocks[block_start:block_end]
        start = grouped_items[0].start
        end = grouped_items[-1].end
        if len(grouped_blocks) == 1:
            timing_items.append(
                TimedLyric(start, end, " ".join(item.text for item in grouped_items))
            )
            continue

        weights = np.sqrt(
            np.asarray(
                [max(1, len(normalize_for_lyric_match(block.sync_text))) for block in grouped_blocks],
                dtype=float,
            )
        )
        weights /= max(1e-9, float(weights.sum()))
        boundaries = [start]
        for fraction in np.cumsum(weights)[:-1]:
            boundaries.append(start + (end - start) * float(fraction))
        boundaries.append(end)
        item_text = " ".join(item.text for item in grouped_items)
        for part_idx in range(len(grouped_blocks)):
            timing_items.append(TimedLyric(boundaries[part_idx], boundaries[part_idx + 1], item_text, True))
    return timing_items, average_score


def align_blocks_to_lrc(blocks: list[LyricBlock], lrc_text: str, duration: float) -> tuple[list[CaptionLine], float, int]:
    lrc_items = parse_lrc_items(lrc_text, duration)
    if not blocks or not lrc_items:
        return [], 0.0, 0

    timing_items, structural_score = _match_blocks_and_lrc_groups(blocks, lrc_items)
    if timing_items is None:
        timing_items = _expand_lrc_items_for_blocks(blocks, lrc_items)
        timing_items = _compress_lrc_items_for_blocks(blocks, timing_items)
    captions: list[CaptionLine] = []
    scores: list[float] = []
    for block, item in zip(blocks, timing_items):
        score = similarity(block.sync_text, item.text)
        scores.append(score)
        captions.append(
            CaptionLine(
                item.start,
                min(duration, item.end),
                block.text,
                score,
                block.sync_text if item.shared_text else item.text,
            )
        )
    avg_score = structural_score if structural_score >= 0.22 else sum(scores) / max(1, len(scores))
    return captions, avg_score, len(lrc_items)


def verified_lrclib_timing(
    blocks: list[LyricBlock], lrc: str | None, duration: float,
) -> tuple[list[CaptionLine], float, int]:
    if not lrc:
        return [], 0.0, 0
    captions, score, count = align_blocks_to_lrc(blocks, lrc, duration)
    # A metadata match is not evidence that the LRC belongs to these lyrics.
    line_matches = sum(caption.score >= 0.42 for caption in captions)
    if not captions or len(captions) != len(blocks) or score < 0.60 or (
        score < 0.82 and line_matches * 2 < len(blocks)
    ):
        return [], score, count
    return [replace(caption, sync_text=block.sync_text) for caption, block in zip(captions, blocks, strict=True)], score, count


def ass_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    cs = int(round(seconds * 100))
    h = cs // 360000
    cs %= 360000
    m = cs // 6000
    cs %= 6000
    s = cs // 100
    cs %= 100
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def srt_time(seconds: float) -> str:
    ms = int(round(max(0.0, seconds) * 1000))
    h = ms // 3600000
    ms %= 3600000
    m = ms // 60000
    ms %= 60000
    s = ms // 1000
    ms %= 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def ass_color(hex_color: str, alpha: str = "00") -> str:
    value = hex_color.strip().lstrip("#")
    if len(value) != 6:
        value = "FFFFFF"
    rr, gg, bb = value[0:2], value[2:4], value[4:6]
    return f"&H{alpha}{bb}{gg}{rr}"


def ass_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}").replace("\n", "\\N")


JAPANESE_SUBTITLE_FONT = "Pretendard JP"
_SUBTITLE_KANA = re.compile(r"[\u3041-\u3096\u309d-\u309f\u30a1-\u30fa\u30fd-\u30ff\uff66-\uff9d]")
_SUBTITLE_HANGUL = re.compile(r"[\u1100-\u11ff\u3130-\u318f\uac00-\ud7af]")
_JAPANESE_SUBTITLE_RUN = re.compile(
    r"([\u3005-\u3007\u3041-\u309f\u30a1-\u30ff\u31f0-\u31ff"
    r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff66-\uff9f\U00020000-\U000323af]+)"
)


def _subtitle_script_runs(text: str, japanese_context: bool):
    for line in text.splitlines(keepends=True):
        if _SUBTITLE_KANA.search(line) or (japanese_context and not _SUBTITLE_HANGUL.search(line)):
            for index, part in enumerate(_JAPANESE_SUBTITLE_RUN.split(line)):
                if part:
                    yield part, bool(index % 2)
        else:
            yield line, False


def _ass_subtitle_text(text: str, japanese_context: bool, inline_font: str = "") -> str:
    use_japanese = rf"{{\fn{JAPANESE_SUBTITLE_FONT}}}"
    restore_font = rf"{{\fn{inline_font}}}"
    return "".join(
        use_japanese + ass_escape(part) + restore_font if japanese else ass_escape(part)
        for part, japanese in _subtitle_script_runs(text, japanese_context)
    )


def subtitle_font_name(font: str | None) -> str:
    return re.sub(r"[,\x00-\x1f]", " ", font or "").strip() or "Malgun Gothic"


def _bundled_subtitle_fonts_dir() -> Path:
    if (ROOT.parent / "BandLyricSync.exe").is_file():
        return ROOT.parent / "fonts"
    return ROOT / "packaging" / "fonts"


def _bundled_font_names(directory: Path) -> set[str]:
    if not directory.is_dir():
        return set()
    from fontTools.ttLib import TTFont, TTLibError

    families = set()
    for path in directory.glob("*tf"):
        try:
            with TTFont(path, lazy=True) as font:
                for name in font["name"].names:
                    if name.nameID in (1, 16):  # Font family and typographic family, including localized names.
                        families.add(name.toUnicode())
        except (OSError, ValueError, TTLibError, KeyError):
            continue
    return families


@lru_cache(maxsize=1)
def installed_subtitle_fonts() -> tuple[str, ...]:
    fallback = ("Malgun Gothic", "Segoe UI", "Arial", "Yu Gothic")
    try:
        if os.name == "nt":
            powershell = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
            script = """
                [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
                Add-Type -AssemblyName System.Drawing
                $fonts = [System.Drawing.Text.InstalledFontCollection]::new()
                try { ConvertTo-Json -InputObject @($fonts.Families | ForEach-Object { $_.Name }) -Compress }
                finally { $fonts.Dispose() }
            """
            raw = json.loads(run_output([
                str(powershell), "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-Command", script,
            ]))
        else:
            raw = re.split(r"[,\n]", run_output(["fc-list", "--format=%{family}\n"]))
    except (OSError, RuntimeError, ValueError):
        raw = fallback
    names = {name.strip().casefold(): name.strip() for name in [*raw, *_bundled_font_names(_bundled_subtitle_fonts_dir())]
             if name.strip() and not name.startswith("@")}
    return tuple(names[key] for key in sorted(names)) or fallback


def subtitle_placement(
    position: str, margin_v: float, x_percent: float, y_percent: float, anchor: str,
) -> tuple[int, float, float]:
    if position == "Custom":
        alignment = int(anchor) if re.fullmatch(r"[1-9]", str(anchor)) else 2
        return alignment, max(0, min(100, float(x_percent))), max(0, min(100, float(y_percent)))
    alignment = PRESET_ALIGNMENTS.get(position, 2)
    margin_percent = float(margin_v) * 100 / ASS_HEIGHT
    return alignment, 50.0, {2: 100 - margin_percent, 5: 50.0, 8: margin_percent}[alignment]


def _build_overlay_config(
    enabled: bool,
    x_percent: float,
    y_percent: float,
    line_gap: float,
    primary_color: str,
    outline_color: str,
    outline: float,
    shadow: float,
    shadow_blur: float,
    duration_sec: float,
    fade_ms: int,
    text1: str,
    font1: str,
    size1: float,
    text2: str,
    font2: str,
    size2: float,
    text3: str,
    font3: str,
    size3: float,
    shadow_style: str = "Drop shadow",
    shadow_color: str = "#000000",
) -> dict:
    return {
        "enabled": bool(enabled),
        "x_percent": float(x_percent),
        "y_percent": float(y_percent),
        "line_gap": float(line_gap),
        "primary_color": primary_color or "#FFFFFF",
        "outline_color": outline_color or "#000000",
        "outline": float(outline),
        "shadow": float(shadow),
        "shadow_blur": float(shadow_blur),
        "shadow_style": shadow_style or "Drop shadow",
        "shadow_color": shadow_color or "#000000",
        "duration_sec": float(duration_sec),
        "fade_ms": int(fade_ms),
        "lines": [
            {"text": text1 or "", "font": font1 or "", "size": int(size1)},
            {"text": text2 or "", "font": font2 or "", "size": int(size2)},
            {"text": text3 or "", "font": font3 or "", "size": int(size3)},
        ],
    }


def _resolve_overlay_config(overlay_config: dict | None, artist: str = "", song_title: str = "") -> dict | None:
    if not overlay_config or not overlay_config.get("enabled"):
        return None
    resolved_lines = []
    for item in overlay_config.get("lines", []):
        raw_text = str(item.get("text") or "")
        rendered = raw_text.replace("{artist}", artist.strip()).replace("{song_title}", song_title.strip())
        if rendered.strip():
            resolved_lines.append({**item, "text": rendered})
    if not resolved_lines:
        return None
    return {**overlay_config, "lines": resolved_lines}


SHADOW_STYLE_CHOICES = [
    ("기본 그림자", "Drop shadow"),
    ("부드러운 번짐 (후광)", "Soft halo"),
    ("입체 3D 그림자", "Hard 3D"),
    ("네온 글로우", "Neon glow"),
    ("대각선 롱 섀도우", "Long diagonal"),
    ("반투명 배경 박스", "Backdrop box"),
]


def _hex_rgb(color: str, fallback: str = "#000000") -> tuple[int, int, int]:
    cleaned = color if re.fullmatch(r"#[0-9a-fA-F]{6}", color or "") else fallback
    return int(cleaned[1:3], 16), int(cleaned[3:5], 16), int(cleaned[5:7], 16)


def _ass_color_alpha(color: str, alpha: int = 0) -> str:
    r, g, b = _hex_rgb(color)
    return f"&H{alpha:02X}{b:02X}{g:02X}{r:02X}"


def _ass_shadow_spec(
    shadow_style: str,
    outline: float,
    shadow: float,
    shadow_blur: float,
    outline_color: str,
    shadow_color: str,
) -> tuple[str, str, int, float, float, str]:
    style_key = shadow_style or "Drop shadow"
    blur_v = max(0.0, float(shadow_blur))
    shad_v = max(0.0, float(shadow))
    out_v = max(0.0, float(outline))
    if style_key == "Soft halo":
        halo_out = max(out_v, max(1.5, shad_v * 0.5))
        halo_blur = max(4.0, blur_v, shad_v * 0.8)
        return _ass_color_alpha(shadow_color, 0x40), _ass_color_alpha(shadow_color, 0x88), 1, halo_out, 0.0, rf"{{\blur{halo_blur:g}}}"
    if style_key == "Hard 3D":
        return ass_color(outline_color), _ass_color_alpha(shadow_color, 0x15), 1, out_v, max(2.0, shad_v), r"{\blur0}"
    if style_key == "Neon glow":
        neon_out = max(out_v, 1.5)
        neon_blur = max(6.0, blur_v * 1.5, shad_v * 1.2)
        return _ass_color_alpha(shadow_color, 0x25), _ass_color_alpha(shadow_color, 0x00), 1, neon_out, 0.0, rf"{{\blur{neon_blur:g}}}"
    if style_key == "Long diagonal":
        diag = max(2.0, shad_v)
        b_tag = rf"\blur{blur_v * 0.4:g}" if blur_v > 0 else ""
        return ass_color(outline_color), _ass_color_alpha(shadow_color, 0x55), 1, out_v, diag, rf"{{\xshad{diag * 1.6:g}\yshad{diag * 1.2:g}{b_tag}}}"
    if style_key == "Backdrop box":
        box_c = _ass_color_alpha(shadow_color, 0x66)
        return box_c, box_c, 3, max(4.0, out_v * 2.5), 0.0, ""
    blur_tag = rf"{{\blur{blur_v:g}}}" if blur_v > 0 else ""
    return ass_color(outline_color), _ass_color_alpha(shadow_color, 0x88), 1, out_v, shad_v, blur_tag


def write_ass(
    captions: list[CaptionLine],
    out_path: Path,
    title: str,
    font: str,
    font_size: int,
    position: str,
    primary_color: str,
    outline_color: str,
    outline: float,
    shadow: float,
    margin_v: int,
    x_percent: float = 50,
    y_percent: float = 90,
    anchor: str = "2",
    frame_aspect: float = DEFAULT_FRAME_ASPECT,
    shadow_blur: float = 0.0,
    fade_ms: int = 0,
    fade_gap: float = 1.0,
    overlay_config: dict | None = None,
    video_duration: float | None = None,
    shadow_style: str = "Drop shadow",
    shadow_color: str = "#000000",
    overlay_start: float = 0.0,
    language: str = "auto",
) -> None:
    alignment, x, y = subtitle_placement(position, margin_v, x_percent, y_percent, anchor)
    width = round(ASS_HEIGHT * frame_aspect)
    margin_h = round(width * 90 / 1920)
    placement = rf"{{\pos({width * x / 100:.2f},{ASS_HEIGHT * y / 100:.2f})}}" if position == "Custom" else ""
    out_c, back_c, b_style, eff_out, eff_shad, blur_tag = _ass_shadow_spec(
        shadow_style, outline, shadow, shadow_blur, outline_color, shadow_color,
    )
    font = subtitle_font_name(font)
    title = " ".join(title.splitlines())
    style_tail = (
        f",&H000000FF,{out_c},{back_c},0,0,0,0,100,100,0,0,{b_style},"
        f"{eff_out},{eff_shad},{alignment},{margin_h},{margin_h},{margin_v},1"
    )
    styles = [f"Style: Default,{font},{font_size},{ass_color(primary_color)}{style_tail}"]
    ov_inline_tag = ""
    if overlay_config and overlay_config.get("enabled") and any((item.get("text") or "").strip() for item in overlay_config.get("lines", [])):
        ov_primary = overlay_config.get("primary_color") or "#FFFFFF"
        ov_outline_c = overlay_config.get("outline_color") or "#000000"
        ov_outline = float(overlay_config.get("outline", 2.0))
        ov_shadow = float(overlay_config.get("shadow", 2.0))
        ov_blur_v = float(overlay_config.get("shadow_blur", 0.0))
        ov_out_c, ov_back_c, ov_bs, ov_eff_o, ov_eff_s, ov_inline_tag = _ass_shadow_spec(
            overlay_config.get("shadow_style", "Drop shadow"),
            ov_outline, ov_shadow, ov_blur_v, ov_outline_c,
            overlay_config.get("shadow_color", "#000000"),
        )
        styles.append(
            f"Style: Overlay,{font},48,{ass_color(ov_primary)},&H000000FF,{ov_out_c},{ov_back_c},"
            f"0,0,0,0,100,100,0,0,{ov_bs},{ov_eff_o},{ov_eff_s},8,{margin_h},{margin_h},20,1"
        )
    style_rows = "\n".join(styles)
    header = f"""[Script Info]
Title: {title}
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
PlayResX: {width}
PlayResY: {ASS_HEIGHT}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
{style_rows}

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    def _fade_tag(index: int, cap: CaptionLine) -> str:
        if int(fade_ms) <= 0:
            return ""
        gap_before = cap.start - captions[index - 1].end if index > 0 else float("inf")
        gap_after = captions[index + 1].start - cap.end if index + 1 < len(captions) else float("inf")
        fin = int(fade_ms) if gap_before >= float(fade_gap) else 0
        fout = int(fade_ms) if gap_after >= float(fade_gap) else 0
        if fin == 0 and fout == 0:
            return ""
        dur_ms = max(0, round((cap.end - cap.start) * 1000))
        if fin + fout > dur_ms > 0:
            scale = dur_ms / (fin + fout)
            fin = round(fin * scale)
            fout = round(fout * scale)
        return rf"{{\fad({fin},{fout})}}"

    japanese_context = language == "ja" or any(_SUBTITLE_KANA.search(cue.text) for cue in captions)
    lines = [
        f"Dialogue: 0,{ass_time(c.start)},{ass_time(c.end)},Default,"
        f",0,0,0,,{placement}{blur_tag}{_fade_tag(index, c)}"
        f"{_ass_subtitle_text(c.text, japanese_context)}"
        for index, c in enumerate(captions)
    ]
    if overlay_config and overlay_config.get("enabled"):
        ov_lines = [item for item in overlay_config.get("lines", []) if (item.get("text") or "").strip()]
        if ov_lines:
            ov_x = max(0.0, min(100.0, float(overlay_config.get("x_percent", 50.0))))
            ov_y = max(0.0, min(100.0, float(overlay_config.get("y_percent", 14.0))))
            ov_gap = float(overlay_config.get("line_gap", 10.0))
            ov_blur_tag = ov_inline_tag
            ov_fade_ms = max(0, int(overlay_config.get("fade_ms", 0)))
            ov_dur = float(overlay_config.get("duration_sec", 0.0))
            ov_start = max(0.0, overlay_start)
            cap_end = max((c.end for c in captions), default=0.0)
            video_end = video_duration or max(cap_end + 10.0, ov_start + max(60.0, ov_dur))
            ov_end = min(video_end, ov_start + ov_dur) if ov_dur > 0 else video_end
            ov_fade_tag = ""
            if ov_fade_ms > 0:
                max_half = max(0, round((ov_end - ov_start) * 500))
                f_ms = min(ov_fade_ms, max_half)
                if f_ms > 0:
                    ov_fade_tag = rf"{{\fad({f_ms},{f_ms})}}"
            px = width * ov_x / 100
            curr_y = ASS_HEIGHT * ov_y / 100
            for item in ov_lines:
                if ov_end <= ov_start:
                    break
                fn = subtitle_font_name(item.get("font") or font)
                fs = max(12, int(item.get("size") or 48))
                for sub_line in str(item.get("text") or "").splitlines():
                    if not sub_line.strip():
                        curr_y += fs * 0.6 + ov_gap
                        continue
                    lines.append(
                        f"Dialogue: 1,{ass_time(ov_start)},{ass_time(ov_end)},Overlay,,0,0,0,,"
                        rf"{{\an8\pos({px:.2f},{curr_y:.2f})\fn{fn}\fs{fs}}}{ov_blur_tag}{ov_fade_tag}"
                        f"{_ass_subtitle_text(sub_line, japanese_context, fn)}"
                    )
                    curr_y += fs * 1.12 + ov_gap
    out_path.write_text(header + "\n".join(lines) + "\n", encoding="utf-8-sig")


def write_srt(captions: list[CaptionLine], out_path: Path) -> None:
    chunks = []
    for idx, caption in enumerate(captions, start=1):
        chunks.append(f"{idx}\n{srt_time(caption.start)} --> {srt_time(caption.end)}\n{caption.text}\n")
    out_path.write_text("\n".join(chunks), encoding="utf-8")


def filter_escape_path(path: Path) -> str:
    value = path.resolve().as_posix()
    value = value.replace(":", "\\:")
    value = value.replace("'", "\\'")
    return value


SONG_TRIM_BEFORE = 3
TITLE_LEAD_IN = 4
SONG_TRIM_LABEL = f"곡 시작 전 {SONG_TRIM_BEFORE}초 남기기 (앞부분만)"


def _quiet_video_start(video: Path, duration: float) -> float:
    proc = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-hide_banner", "-i", str(video), "-map", "0:a:0",
            "-af", "silencedetect=noise=-45dB:d=3", "-f", "null", "-",
        ],
        capture_output=True, encoding="utf-8", errors="replace",
    )
    if proc.returncode != 0:
        return 0.0
    edges = re.findall(r"silence_(start|end):\s*(-?[\d.]+(?:e[+-]?\d+)?)", proc.stderr)
    silence_start = None
    for kind, value in edges:
        timestamp = float(value)
        if kind == "start":
            silence_start = timestamp
        elif silence_start is not None:
            if silence_start <= 0.1 and timestamp < duration - 0.5:
                return timestamp
            return 0.0
    return 0.0


def _performance_song_start(video: Path, job: Path, duration: float) -> float:
    diagnostics = job / "dtw" / "alignment_candidates.json"
    lead_in = 0.0
    if diagnostics.is_file():
        info = json.loads(diagnostics.read_text(encoding="utf-8"))
        lead_in = float(info.get("performance_song_start_seconds", info.get("performance_lead_in_seconds")) or 0.0)
    quiet_in = _quiet_video_start(video, duration)
    if lead_in:
        # A short vocal or instrument pickup can precede the corresponding reference section.
        return quiet_in if 0 < quiet_in <= lead_in <= quiet_in + TITLE_LEAD_IN else lead_in
    mix = job / "audio.wav"
    accompaniment = next(job.glob("performance_vocals/**/no_vocals.wav"), None)
    if mix.is_file():
        onset = _sustained_music_entry(accompaniment or mix, mix if accompaniment else None)
        if 0 < quiet_in <= onset <= quiet_in + TITLE_LEAD_IN:
            return quiet_in
        return onset or quiet_in
    return quiet_in


def _wav_frame_levels(path: Path) -> np.ndarray:
    from scipy.io import wavfile

    rate, samples = wavfile.read(path, mmap=True)
    hop = max(1, rate // 10)
    frames = len(samples) // hop
    if not frames:
        return np.empty(0)
    # Downsample inside each energy frame to keep the temporary array small on long stereo videos.
    part = samples[:frames * hop].reshape(frames, hop, -1)[:, ::max(1, hop // 200), :].astype(np.float32)
    return 10 * np.log10(np.mean(part * part, axis=(1, 2)) + 1e-12)


def _sustained_music_entry(audio: Path, mix: Path | None = None) -> float:
    """Find a persistent level change after a substantially quieter lead-in."""
    levels = _wav_frame_levels(audio)
    if len(levels) < 220:
        return 0.0
    typical = float(np.percentile(levels, 75))
    strong = levels >= typical - 7
    strength = np.r_[0, np.cumsum(strong, dtype=int)]
    distance = 120
    for index in range(50, len(levels) - distance, 5):
        if (strength[index + distance] - strength[index] < distance * 0.72
                or strength[index] > index * 0.18):
            continue
        before = levels[max(0, index - 80):index]
        after = levels[index:index + distance]
        floor, music = float(np.median(before)), float(np.median(after))
        if music - floor < (9 if mix else 12) or music < typical - 4:
            continue
        # Locate the first locally sustained onset instead of the beginning of the broad test window.
        active = levels[max(0, index - 25):index + 65] >= max(floor + 5, music - 10)
        starts = np.flatnonzero(np.convolve(active.astype(int), np.ones(8, dtype=int), mode="valid") >= 6)
        if not starts.size:
            continue
        onset = max(0, index - 25) + int(starts[0])
        if mix:
            mix_levels = _wav_frame_levels(mix)
            a, b = max(0, onset - 40), min(len(mix_levels), onset + 8)
            if b - a > 8 and a >= 25:
                floor = float(np.median(mix_levels[max(0, a - 50):a]))
                pickup = mix_levels[a:b] >= max(floor + 10, float(np.median(mix_levels[onset:b])) - 12)
                pickup_starts = np.flatnonzero(np.convolve(pickup.astype(int), np.ones(6, dtype=int), mode="valid") >= 5)
                if pickup_starts.size:
                    onset = min(onset, a + int(pickup_starts[0]))
        return onset / 10
    return 0.0


def _trim_video(video: Path, output: Path, start: float, end: float) -> None:
    run([
        "ffmpeg", "-y", "-ss", f"{start:.6f}", "-i", str(video), "-t", f"{end - start:.6f}",
        "-map", "0:V:0", "-map", "0:a:0?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(output),
    ])


def _subtitle_filter(ass_path: Path) -> str:
    settings = f"subtitles='{filter_escape_path(ass_path)}'"
    fonts = _bundled_subtitle_fonts_dir()
    return settings + f":fontsdir='{filter_escape_path(fonts)}'" if fonts.is_dir() else settings


def burn_subtitles(video: Path, ass_path: Path, output_path: Path) -> str:
    subtitle_filter = _subtitle_filter(ass_path)
    gpu_encoders = [
        ("h264_nvenc", subtitle_filter,
         ["-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", "20", "-b:v", "0"]),
        ("h264_qsv", f"{subtitle_filter},format=nv12", ["-global_quality", "20"]),
    ]
    for encoder, filters, options in gpu_encoders:
        if not ffmpeg_has_encoder(encoder):
            continue
        try:
            run([
                "ffmpeg", "-y", "-i", str(video), "-vf", filters,
                "-c:v", encoder, *options, "-c:a", "copy", str(output_path),
            ])
            return f"{encoder} GPU"
        except (RuntimeError, OSError):
            continue
    base_cpu_cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video),
        "-vf",
        subtitle_filter,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
    ]
    try:
        run([*base_cpu_cmd, "-c:a", "copy", str(output_path)])
        return "libx264 CPU fallback"
    except RuntimeError:
        run([*base_cpu_cmd, "-c:a", "aac", "-b:a", "192k", str(output_path)])
        return "libx264 CPU fallback (AAC audio)"


def safe_slug(text: str) -> str:
    slug = re.sub(r"[^0-9a-zA-Z가-힣_-]+", "_", text.strip())
    return slug.strip("_") or "subtitle"


def parse_cover_lrc(lyrics: str, sync_source: str) -> list[CaptionLine]:
    return [
        CaptionLine(item.start, item.end, item.text, sync_text=choose_sync_text(item.text, sync_source))
        for item in parse_lrc_items(lyrics, 24 * 3600, keep_continuation=True)
    ]


def _cover_vocal_audio(video: Path, job: Path, separate_first: bool, notes: list[str]) -> Path:
    audio = job / "audio.wav"
    extract_audio(video, audio)
    if separate_first:
        try:
            vocals, device = separate_vocals_with_device(audio, job / "performance_vocals")
            notes.append(f"보컬 분리 {device}")
            return vocals
        except (RuntimeError, OSError) as exc:
            notes.append(f"보컬 분리 실패로 원본 음성 사용: {exc}")
    return audio


def _review_direct_alignment(
    blocks: list[LyricBlock], segments: list[dict], duration: float,
) -> tuple[list[CaptionLine], list[dict]]:
    if len(blocks) != len(segments):
        raise gr.Error(f"가사 {len(blocks)}줄 중 {len(segments)}줄만 정렬되어 자동 생성을 중단했습니다.")
    captions = []
    diagnostics = []
    for index, (block, segment) in enumerate(zip(blocks, segments)):
        words = segment.get("words") or []
        start, end = float(segment["start"]), float(segment["end"])
        mean_probability = sum(float(word.get("probability") or 0) for word in words) / max(1, len(words))
        collapsed = sum(float(word["end"]) - float(word["start"]) < 0.04 for word in words)
        reasons = []
        expected = normalize_for_lyric_match(block.sync_text)
        if not expected or expected != normalize_for_lyric_match(segment["text"]):
            reasons.append("text mismatch")
        if not 0 <= start < end <= duration + 0.05 or end - start < 0.12:
            reasons.append("invalid timing")
        if not words or mean_probability < 0.25 or collapsed / len(words) > 0.25:
            reasons.append("low word evidence")
        if any(float(right["start"]) - float(left["end"]) > 2.5 for left, right in zip(words, words[1:])):
            reasons.append("gap inside line")
        if end - start > max(8.0, len(expected) * 0.65):
            reasons.append("overlong line")
        if index == 0 and words and (
            float(words[0].get("probability") or 0) < 0.20
            or float(words[0]["end"]) - float(words[0]["start"]) < 0.04
        ):
            reasons.append("uncertain opening word")
        if index and start < float(segments[index - 1]["end"]) - 0.06:
            reasons.append("overlap")
        diagnostics.append({
            "line": index + 1, "start": start, "end": end,
            "word_probability": mean_probability, "issues": reasons,
        })
        captions.append(CaptionLine(start, min(duration, end), block.text,
                                    mean_probability, block.sync_text, "forced"))
    return captions, diagnostics


def _review_reference_trial(
    blocks: list[LyricBlock], segments: list[dict], duration: float,
) -> tuple[list[CaptionLine], list[dict]]:
    adjusted = set()
    cleaned = []
    for index, segment in enumerate(segments):
        words = segment.get("words") or []
        if words and float(words[0]["end"]) - float(words[0]["start"]) > 2.5:
            onset = next((float(word["start"]) for word in words if
                          0.045 <= float(word["end"]) - float(word["start"]) <= 2.5
                          and float(word.get("probability") or 0) >= 0.18), None)
            if onset is not None and onset - float(segment["start"]) > 0.65:
                trimmed_words = [word for word in words if float(word["end"]) > onset + 0.02]
                segment = {**segment, "start": onset, **({"words": trimmed_words} if trimmed_words else {})}
                adjusted.add(index)
        cleaned.append(segment)
    captions, diagnostics = _review_direct_alignment(blocks, cleaned, duration)
    for index in adjusted:
        diagnostics[index]["issues"].append("stretched onset")
    return captions, diagnostics


def _plan_cover_opening(
    reference: list[CaptionLine], mapped: list[CaptionLine], duration: float,
) -> CoverOpeningPlan | None:
    if len(reference) != len(mapped) or len(reference) < 3:
        return None
    first = reference[0].start
    offsets = [
        cue.start - source.start for source, cue in zip(reference, mapped)
        if 20 <= source.start - first <= 60
    ]
    if len(offsets) < 3:
        return None
    low, offset, high = map(float, np.percentile(offsets, [20, 50, 80]))
    if high - low > 2 or abs(first + offset - mapped[0].start) < 4:
        return None

    return _cover_opening_windows(reference, offset, duration)


def _plan_sparse_cover_opening(reference, mapped, duration, ref_axis, perf_axis):
    if len(reference) < 2 or reference[0].lyric_index != 1:
        return None
    first = reference[0].start
    samples = (ref_axis >= first + 23) & (ref_axis <= first + 58)
    if np.count_nonzero(samples) < 8:
        return None
    low, offset, high = map(float, np.percentile((perf_axis - ref_axis)[samples], [20, 50, 80]))
    if high - low > 2 or abs(first + offset - mapped[0].start) < 4:
        return None
    return _cover_opening_windows(reference, offset, duration)


def _cover_opening_windows(reference, offset, duration):
    first = reference[0].start

    count = 0
    for index, cue in enumerate(reference[:5]):
        if cue.start - first > 20 or cue.end - first > 28:
            break
        if cue.lyric_index and cue.lyric_index != index + 1:
            break
        count += 1
    if count < 2:
        return None
    expected_start = first + offset
    expected_end = reference[count - 1].end + offset
    if not 0 <= expected_start < expected_end <= duration:
        return None
    wide = (max(0.0, expected_start - 10), min(duration, expected_end + 9))
    narrow = (max(0.0, expected_start - 7), min(duration, expected_end + 4))
    if wide == narrow:
        return None
    return CoverOpeningPlan(count, offset, (wide, narrow))


def _compare_cover_opening_trials(
    trials: list[tuple[list[CaptionLine], list[dict]]],
) -> tuple[list[CaptionLine], list[dict]]:
    if len(trials) != 2 or len(trials[0][0]) != len(trials[1][0]):
        return [], [{"issues": ["incomplete opening trial"]}]
    (wide, wide_checks), (narrow, narrow_checks) = trials
    diagnostics = []
    for a, b, a_check, b_check in zip(wide, narrow, wide_checks, narrow_checks, strict=True):
        issues = list(dict.fromkeys([*a_check["issues"], *b_check["issues"]]))
        if min(a.score, b.score) < 0.35:
            issues.append("low opening word evidence")
        if abs(a.start - b.start) > 0.75 or abs(a.end - b.end) > 1.0:
            issues.append("opening trials disagree")
        diagnostics.append({
            "wide": [a.start, a.end], "narrow": [b.start, b.end],
            "word_probability": min(a.score, b.score), "issues": issues,
        })
    # Prefer the narrower window once both trials identify the same phrase.
    return narrow, diagnostics


def _apply_cover_opening(
    reference: list[CaptionLine], captions: list[CaptionLine], plan: CoverOpeningPlan,
    candidates: list[CaptionLine], diagnostics: list[dict],
) -> tuple[list[CaptionLine], int]:
    verified = []
    for index, (cue, report) in enumerate(zip(candidates[:plan.count], diagnostics)):
        expected = reference[index].start + plan.offset
        if report["issues"] or abs(cue.start - expected) > 4 or cue.end - cue.start < 0.16:
            break
        if verified and cue.start < verified[-1].end:
            break
        verified.append(replace(captions[index], start=cue.start, end=cue.end, timing_source="opening-vocal"))

    # Never shorten a verified line or displace the next line to make the patch fit.
    while verified and len(verified) < len(captions) and verified[-1].end > captions[len(verified)].start:
        verified.pop()
    if len(verified) < 2 or abs(verified[0].start - captions[0].start) < 1:
        verified = []
    count = len(verified)
    updated = verified + captions[count:]
    for index in range(count, plan.count):
        cue = updated[index]
        if abs(cue.start - (reference[index].start + plan.offset)) >= 2:
            reason = "공연 보컬 두 구간에서 초반 시각을 확인하지 못함"
            updated[index] = replace(cue, review_reason=" · ".join(filter(None, (cue.review_reason, reason))))
    return updated, count


def _merge_context_opening(reference, baseline, plan, checked, reports, opening, opening_reports):
    verified = []
    for i, (cue, row) in enumerate(zip(opening, opening_reports)):
        if row["issues"] or cue.end - cue.start < 0.16:
            break
        if i < plan.count and abs(cue.start - reference[i].start - plan.offset) > 4:
            break
        if verified and not -0.06 <= cue.start - verified[-1].end <= (9 if i < plan.count else 3):
            break
        start = max(cue.start, verified[-1].end) if verified else cue.start
        if cue.end - start < 0.16:
            break
        verified.append(replace(baseline[i], start=start, end=cue.end, score=cue.score))

    # An unresolved estimate must not veto an otherwise verified opening.
    while verified and any(not row["issues"] and cue.start < verified[-1].end - 0.06
                           for cue, row in zip(checked[len(verified):], reports[len(verified):])):
        verified.pop()
    if len(verified) < 2 or abs(verified[0].start - baseline[0].start) < 1:
        return checked, reports, 0
    count = len(verified)
    return (verified + checked[count:], [{**row, "method": "context"} for row in opening_reports[:count]] + reports[count:], count)


def _draft_opening_scope(plan, reference, mapped, duration):
    first_gap = plan.count + 1
    next_known = next((cue for cue in reference if cue.lyric_index >= first_gap), None)
    next_index = next_known.lyric_index if next_known else len(mapped) + 1
    allowance = min(2, next_index - first_gap, len(mapped) - plan.count)
    if allowance <= 0:
        return plan.count, plan.windows
    stop = mapped[next_index - 1].start if next_known else duration
    windows = tuple((start, min(duration, stop - 0.25, end + 5 * allowance)) for start, end in plan.windows)
    if windows[0] != windows[1] and all(end >= original[1] + 2 for (_, end), original in zip(windows, plan.windows)):
        return plan.count + allowance, windows
    return plan.count, plan.windows


def _estimate_untimed_alignment(
    blocks: list[LyricBlock], audio: Path, job: Path, duration: float, model_size: str, language: str,
    *, draft: bool = False, opening_windows: tuple[tuple[float, float], tuple[float, float]] | None = None,
    catalog_groups: list[tuple[int, int, float, float]] | None = None,
    search_hints: list[tuple[float, float]] | None = None,
) -> tuple[list[CaptionLine], list[dict], str]:
    if _needs_vocal_timing_worker():
        payload = _run_vocal_timing_worker("estimate", {
            "blocks": [block.__dict__ for block in blocks], "audio": str(audio), "job": str(job),
            "duration": duration, "model_size": model_size, "language": language, "draft": draft,
            "opening_windows": opening_windows, "catalog_groups": catalog_groups, "search_hints": search_hints,
        })
        return [CaptionLine(**row) for row in payload["captions"]], payload["diagnostics"], payload["device"]

    import ctranslate2
    from faster_whisper import WhisperModel
    from faster_whisper.audio import decode_audio

    align_language = infer_lyric_language(blocks, language)
    if not align_language:
        raise gr.Error("시간 정보가 없는 가사는 보컬 언어를 지정해야 정렬할 수 있습니다.")
    sample_origin = 0.0
    if opening_windows is None:
        samples = decode_audio(str(audio))
    else:
        sample_origin, clip_end = opening_windows[0]
        with tempfile.TemporaryDirectory(prefix="band-opening-") as directory:
            clip_path = Path(directory) / "opening.wav"
            run([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{sample_origin:.6f}",
                "-i", str(audio), "-t", f"{clip_end - sample_origin:.6f}", "-vn",
                "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(clip_path),
            ])
            samples = decode_audio(str(clip_path))
    text = "\n".join(" ".join(block.sync_text.split()) for block in blocks)
    if opening_windows is None:
        timeout = min(900, max(90, (4 if search_hints is not None else 3 if draft else 2) * duration))
    else:
        timeout = min(180, max(90, 3 * (opening_windows[0][1] - opening_windows[0][0])))
    deadline = time.monotonic() + timeout

    def check_time(*_):
        if time.monotonic() > deadline:
            raise TimeoutError("가사 정렬 제한 시간을 넘었습니다.")

    def align(model, verification: bool = False) -> list[dict]:
        aligned = model.align(
            samples, text, language=align_language, original_split=True, regroup=False,
            token_step=80 if verification else 100, fast_mode=verification,
            nonspeech_skip=2.0, failure_threshold=0.45, progress_callback=check_time, verbose=None,
        )
        return aligned.to_dict()["segments"] if aligned else []

    def check_opening(model, caption: CaptionLine) -> CaptionLine:
        window_start = max(0.0, caption.start - 10)
        clip = samples[round(window_start * 16000):round((caption.end + 2.5) * 16000)]
        segments, _ = model.transcribe_original(
            clip, language=align_language, word_timestamps=True, vad_filter=False,
            condition_on_previous_text=False,
        )
        words = [
            VocalWord(word.start + window_start, word.end + window_start, word.word, word.probability)
            for segment in segments if segment.no_speech_prob < 0.6
            for word in (segment.words or [])
        ]
        return align_cover_vocal_anchors([caption], words, duration)[0]

    def compare_windows(model, part, windows):
        part_text = "\n".join(" ".join(block.sync_text.split()) for block in part)
        trials = []
        for start, end in windows:
            check_time()
            clip = samples[round((start - sample_origin) * 16000):round((end - sample_origin) * 16000)]
            matched = model.align(
                clip, part_text, language=align_language, original_split=True, regroup=False,
                nonspeech_skip=2.0, progress_callback=check_time, verbose=None,
            )
            segments = matched.to_dict()["segments"] if matched else []
            if len(segments) != len(part):
                break
            local, checks = _review_reference_trial(part, segments, len(clip) / 16000)
            trials.append(([replace(cue, start=cue.start + start, end=cue.end + start) for cue in local], checks))
        return _compare_cover_opening_trials(trials)

    def recognize_window(model, start, end, *, studio=False, use_vad=False):
        check_time()
        segments, _ = model.transcribe_original(
            samples[round(start * 16000):round(end * 16000)], language=align_language,
            word_timestamps=True, vad_filter=use_vad, condition_on_previous_text=False, beam_size=3,
            **({"no_speech_threshold": None} if studio else {}),
        )
        return [VocalWord(word.start + start, word.end + start, word.word, word.probability)
                for segment in segments if studio or segment.no_speech_prob < 0.8 for word in (segment.words or [])]

    def recognize_studio_words(model, regions):
        # VAD avoids hallucinations across long guitar/drum interludes; supplement any sparse vocal regions locally.
        words = recognize_window(model, 0, duration, studio=True, use_vad=True)
        if not regions:
            return words or recognize_window(model, 0, duration, studio=True, use_vad=False)
        merged = list(words)
        for reg_start, reg_end in regions:
            span = reg_end - reg_start
            if span < 3.5:
                continue
            existing = [w for w in words if reg_start - 0.2 <= w.start <= reg_end + 0.2]
            if len(existing) >= span * 0.45:
                continue
            merged = [w for w in merged if not (reg_start - 0.15 <= w.start <= reg_end + 0.15)]
            step = 24.0
            cursor = reg_start
            while cursor < reg_end - 0.8:
                clip_hi = min(reg_end, cursor + step)
                if reg_end - clip_hi < 5.0:
                    clip_hi = reg_end
                clip_words = recognize_window(
                    model, max(0.0, cursor - 0.3), min(duration, clip_hi + 0.3), studio=True, use_vad=False,
                )
                for w in clip_words:
                    if cursor - 0.2 <= w.start <= clip_hi + 0.2 and all(abs(w.start - m.start) > 0.08 or w.text != m.text for m in merged[-12:]):
                        merged.append(w)
                if clip_hi >= reg_end:
                    break
                cursor = clip_hi - 1.5
        merged.sort(key=lambda w: w.start)
        return merged

    if _preloaded_vocal_device:
        device_options = [(_preloaded_vocal_device, "")]
    else:
        device_options = [("cpu", "int8")]
        try:
            if ctranslate2.get_cuda_device_count():
                device_options.insert(0, ("cuda", "float16"))
        except (RuntimeError, OSError):
            pass
    for device, compute_type in device_options:
        try:
            # Initialize CTranslate2 before stable-ts brings in PyTorch's native libraries.
            model = _preloaded_vocal_model
            if model is None:
                model = WhisperModel(
                    model_size, device=device, compute_type=compute_type,
                    cpu_threads=min(4, os.cpu_count() or 1),
                )
            from stable_whisper.alignment import align as stable_align

            model.model_size_or_path = model_size
            model.transcribe_original = model.transcribe
            model.align = MethodType(stable_align, model)
            if opening_windows is not None:
                captions, diagnostics = compare_windows(model, blocks, opening_windows)
                break
            if catalog_groups is not None:
                captions = [CaptionLine(0, 0, block.text) for block in blocks]
                diagnostics = [{"issues": ["missing vocal evidence"]} for _ in blocks]
                for left, right, start, end in catalog_groups:
                    windows = ((max(0.0, start - 3.5), min(duration, end + 3)),
                               (max(0.0, start - 1.75), min(duration, end + 1.5)))
                    if windows[0] == windows[1]:
                        continue
                    try:
                        checked, checks = compare_windows(model, blocks[left:right], windows)
                    except TimeoutError:
                        if search_hints is None:
                            raise
                        break
                    if len(checked) == right - left:
                        captions[left:right], diagnostics[left:right] = checked, checks
                if search_hints is not None:
                    captions, diagnostics = _recover_cover_context(
                        blocks, search_hints, captions, diagnostics, duration,
                        lambda part, windows: compare_windows(model, part, windows),
                        lambda start, end: recognize_window(model, start, end),
                    )
                break
            if draft:
                studio_regions = _separated_vocal_regions(audio)
                words = recognize_studio_words(model, studio_regions)
                anchors = _draft_lyric_anchors(blocks, words, duration)
                if len(anchors) >= (2 if studio_regions else 3):
                    captions, diagnostics = _draft_from_anchors(
                        blocks, anchors, duration, lambda part, windows: compare_windows(model, part, windows),
                        vocal_regions=studio_regions,
                    )
                    if sum(not row["issues"] for row in diagnostics) >= max(3, len(anchors)):
                        break
            segments = align(model)
            if draft:
                captions, diagnostics = _review_reference_trial(blocks, segments, duration)
                verified = align(model, True)
                if len(verified) == len(segments):
                    check_captions, checks = _review_reference_trial(blocks, verified, duration)
                    unusable = {"invalid timing", "text mismatch"}
                    for index, (primary, check) in enumerate(zip(diagnostics, checks)):
                        if (unusable & set(primary["issues"])) and not (unusable & set(check["issues"])):
                            captions[index] = check_captions[index]
                            diagnostics[index] = {**check, "issues": [*check["issues"], "inconsistent timing"]}
                        elif check["issues"] or max(
                            abs(primary[key] - check[key]) for key in ("start", "end")
                        ) > 0.9:
                            primary["issues"].append("inconsistent timing")
                else:
                    for candidate in diagnostics:
                        candidate["issues"].append("inconsistent timing")
                if sum(not row["issues"] for row in diagnostics) * 2 < len(blocks):
                    captions, diagnostics = _recover_draft_context(
                        blocks, captions, diagnostics, duration,
                        lambda part, windows: compare_windows(model, part, windows),
                    )
                break
            captions, diagnostics = _review_direct_alignment(blocks, segments, duration)
            if diagnostics[0]["issues"] == ["uncertain opening word"] and not any(
                item["issues"] for item in diagnostics[1:]
            ):
                opening = check_opening(model, captions[0])
                if opening.timing_source == "vocal" and abs(opening.end - captions[0].end) <= 1:
                    captions[0] = replace(captions[0], start=opening.start)
                    diagnostics[0].update(start=opening.start, issues=[], opening="independent transcript match")
            if not any(item["issues"] for item in diagnostics):
                verified = align(model, True)
                for index, candidate in enumerate(diagnostics):
                    if len(verified) != len(segments) or max(
                        abs(candidate[key] - verified[index][key]) for key in ("start", "end")
                    ) > 1:
                        candidate["issues"].append("inconsistent timing")
            break
        except TimeoutError as exc:
            raise gr.Error(str(exc)) from exc
        except (RuntimeError, OSError, ValueError) as exc:
            if device == "cpu" or _preloaded_vocal_device:
                raise gr.Error(f"가사 원문 정렬에 실패했습니다: {exc}") from exc
    diagnostic_file = (
        "cover_opening_alignment.json" if opening_windows is not None else
        "catalog_vocal_alignment.json" if catalog_groups is not None else
        "original_alignment.json" if draft else "direct_alignment.json"
    )
    (job / diagnostic_file).write_text(
        json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    return captions, diagnostics, device


def _catalog_vocal_groups(captions: list[CaptionLine]) -> list[tuple[int, int, float, float]]:
    groups = []
    left = 0
    for right in range(1, len(captions) + 1):
        if right < len(captions):
            previous, upcoming = captions[right - 1:right + 1]
            if (right - left < 5 and upcoming.lyric_index == previous.lyric_index + 1
                    and upcoming.start - captions[left].start < 24 and upcoming.start - previous.end <= 2):
                continue
        groups.append((left, right, captions[left].start, captions[right - 1].end))
        left = right
    return groups


def _context_chain(candidates: dict[int, CaptionLine], hints=None) -> set[int]:
    """A timing needs a nearby lyric witness in the same chronological occurrence."""
    supported = set()
    ordered = sorted(candidates)
    for pos, left in enumerate(ordered):
        a = candidates[left]
        for right in ordered[pos + 1:pos + 3]:
            if right - left > 2:
                break
            b = candidates[right]
            gap = b.start - a.end
            if b.start - a.start < 0.22 or not -0.08 <= gap <= 9:
                continue
            if hints is not None:
                expected = hints[right][0] - hints[left][0]
                if abs(b.start - a.start - expected) > max(2.5, expected * 0.45):
                    continue
            supported.update((left, right))
    return supported


def _context_window_results(blocks, left, right, windows, compare):
    checked, reports = compare(blocks[left:right], windows)
    return {
        left + i: (cue, row) for i, (cue, row) in enumerate(zip(checked, reports))
        if not row["issues"] and cue.end - cue.start >= 0.16
    }


def _context_lexical_results(blocks, hints, left, right, duration, words):
    guide = [CaptionLine(*hints[i], blocks[i].text, sync_text=blocks[i].sync_text) for i in range(left, right)]
    return {left + i: (cue, {"issues": [], "word_probability": cue.score, "method": "transcript"})
            for i, cue in enumerate(align_cover_vocal_anchors(guide, words, duration))
            if cue.timing_source == "vocal" and cue.end - cue.start >= 0.16}


def _recover_cover_context(blocks, hints, checked, diagnostics, duration, compare, recognize):
    near = {i: cue for i, (cue, row) in enumerate(zip(checked, diagnostics))
            if not row["issues"] and abs(cue.start - hints[i][0]) <= 2.4}
    accepted = {i: (near[i], diagnostics[i]) for i in _context_chain(near, hints)}
    weak = [i for i in range(len(blocks)) if i not in accepted]
    while weak:
        start = weak.pop(0)
        stop = start + 1
        while weak and weak[0] == stop and stop - start < 3:
            weak.pop(0)
            stop += 1
        left, right = max(0, start - 2), min(len(blocks), stop + 2)
        pins = {i: cue for i, (cue, _) in accepted.items() if left <= i < right}
        shift = float(np.median([cue.start - hints[i][0] for i, cue in pins.items()])) if pins else 0.0
        lo = min(hints[left][0] + shift, *(cue.start for cue in pins.values())) if pins else hints[left][0]
        hi = max(hints[right - 1][1] + shift, *(cue.end for cue in pins.values())) if pins else hints[right - 1][1]
        windows = ((max(0, lo - 10), min(duration, hi + 9)), (max(0, lo - 6), min(duration, hi + 5)))
        if windows[0] == windows[1] or windows[1][1] - windows[1][0] < 1.5:
            continue
        try:
            found = _context_window_results(blocks, left, right, windows, compare)
        except TimeoutError:
            break
        if not all(i in found for i in range(start, stop)):
            word_start, word_end = windows[1]
            if word_end - word_start > 38:
                word_start = max(word_start, hints[start][0] - 10)
                word_end = min(word_end, hints[stop - 1][1] + 10)
            try:
                words = recognize(word_start, word_end)
            except TimeoutError:
                words = []
            for i, result in _context_lexical_results(blocks, hints, left, right, duration, words).items():
                found.setdefault(i, result)
        chain = {**{i: pair[0] for i, pair in found.items()}, **pins}
        support = _context_chain(chain, hints)
        for i in range(start, stop):
            if i not in found or i not in support:
                continue
            cue, row = found[i]
            before = max((item.start for k, (item, _) in accepted.items() if k < i), default=-1.0)
            after = min((item.start for k, (item, _) in accepted.items() if k > i), default=duration)
            if before + 0.18 <= cue.start <= after - 0.18:
                accepted[i] = (cue, {**row, "method": row.get("method", "context")})

    return (
        [accepted[i][0] if i in accepted else cue for i, cue in enumerate(checked)],
        [accepted[i][1] if i in accepted else {**row, "issues": [*row["issues"], "missing lyric context"]}
         for i, row in enumerate(diagnostics)],
    )


def _recover_draft_context(blocks, initial, diagnostics, duration, compare):
    # A failed full-song fit can attach later repeated lyrics to an earlier chorus.
    # Keep its clean opening, then move forward only on a locally corroborated group.
    accepted = {}
    for i, (cue, row) in enumerate(zip(initial, diagnostics)):
        if row["issues"] or (i and cue.start < accepted[i - 1][0].end - 0.06):
            break
        accepted[i] = (cue, row)
    if len(accepted) < 2:
        accepted.clear()
    for start in range(len(accepted), len(blocks), 4):
        stop = min(len(blocks), start + 4)
        lower = max((cue.end for cue, _ in accepted.values()), default=0.0)
        if lower + 1.5 >= duration:
            break
        windows = ((max(0, lower - 0.9), min(duration, lower + 55)),
                   (max(0, lower - 0.12), min(duration, lower + 47)))
        if windows[0] == windows[1]:
            continue
        try:
            found = _context_window_results(blocks, start, stop, windows, compare)
        except TimeoutError:
            break
        supported = _context_chain({i: pair[0] for i, pair in found.items()})
        for i in sorted(supported):
            cue, row = found[i]
            if cue.start >= lower - 0.06:
                accepted[i] = (replace(cue, start=max(lower, cue.start)), {**row, "method": "context"})
                lower = cue.end
    return (
        [accepted[i][0] if i in accepted else replace(cue, start=0, end=0) for i, cue in enumerate(initial)],
        [accepted[i][1] if i in accepted else {**row, "issues": ["invalid timing", "missing lyric context"]}
         for i, row in enumerate(diagnostics)],
    )


def _draft_lyric_anchors(blocks: list[LyricBlock], words: list[VocalWord], duration: float) -> dict[int, CaptionLine]:
    tokens = [(word, normalize_for_lyric_match(word.text)) for word in sorted(words, key=lambda w: w.start)
              if 0 <= word.start < word.end <= min(duration, word.start + 3.5)]
    tokens = [(word, text) for word, text in tokens if text]
    phrase_counts: dict[str, int] = {}
    for block in blocks:
        key = normalize_for_lyric_match(block.sync_text)
        phrase_counts[key] = phrase_counts.get(key, 0) + 1
    options = []
    for index, block in enumerate(blocks):
        phrase = normalize_for_lyric_match(block.sync_text)
        if len(phrase) < 4 or len(set(phrase)) <= 1:
            continue
        # Pure vocables like "음음음" or "음-음" have <= 2 distinct chars and repeat; leave them to bounded vocal regions.
        if len(set(phrase)) <= 2 and len(phrase) <= 6:
            continue
        candidates = []
        for left, (first, _) in enumerate(tokens):
            content, end, confidence, best = "", first.start, 0.0, None
            for right in range(left, min(left + 22, len(tokens))):
                word, token = tokens[right]
                if word.start - end > 1.85 or word.end - first.start > max(7, len(phrase) * 0.45):
                    break
                content += token
                end = max(end, word.end)
                confidence += word.probability if word.probability is not None else 0.5
                if len(content) > len(phrase) * 1.28:
                    break
                mean = confidence / (right - left + 1)
                if len(content) < len(phrase) * 0.68 or mean < 0.24 or end - first.start < 0.40:
                    continue
                sim, has_edge = _lyric_phrase_match(phrase, content)
                if not has_edge:
                    continue
                if sim < (0.82 if len(phrase) <= 6 else 0.72):
                    continue
                score = sim * 0.9 + mean * 0.1
                if best is None or score > best.score:
                    best = CaptionLine(first.start, end, block.text, score, block.sync_text, "draft-transcript")
            if best:
                candidates.append(best)
        distinct = []
        for cue in sorted(candidates, key=lambda c: -c.score):
            if all(abs(cue.start - other.start) > 0.75 for other in distinct):
                distinct.append(cue)
            if len(distinct) == 8:
                break
        options.extend((index, cue) for cue in distinct)

    if not options:
        return {}
    scores, parents = [], []
    for right, (i, cue) in enumerate(options):
        best, previous = 0.0, -1
        for left in range(right):
            j, prior = options[left]
            gap = cue.start - prior.end
            if not j < i or gap < -0.10 or cue.start - prior.start < 0.30:
                continue
            value = scores[left] + (0.16 if i - j <= 2 and gap <= 9 else 0)
            if value > best:
                best, previous = value, left
        parents.append(previous)
        scores.append(best + cue.score - 0.55)
    chain = {}
    cursor = max(range(len(scores)), key=scores.__getitem__)
    while cursor >= 0:
        index, cue = options[cursor]
        chain[index] = cue
        cursor = parents[cursor]
    supported = set(_context_chain(chain))
    for index, cue in chain.items():
        key = normalize_for_lyric_match(blocks[index].sync_text)
        if cue.score >= 0.78 and phrase_counts.get(key, 0) == 1 and len(key) >= 6:
            supported.add(index)
    return {i: chain[i] for i in sorted(supported)}


def _separated_vocal_regions(audio: Path) -> list[tuple[float, float]]:
    accompaniment = audio.with_name("no_vocals.wav")
    if audio.name != "vocals.wav" or not accompaniment.is_file():
        return []
    from scipy.io import wavfile

    try:
        rate, vocal = wavfile.read(audio, mmap=True)
        other_rate, instrumental = wavfile.read(accompaniment, mmap=True)
    except (OSError, ValueError):
        return []
    if rate != other_rate or rate < 1000 or vocal.dtype != instrumental.dtype:
        return []
    hop = rate // 10
    frames = min(len(vocal), len(instrumental)) // hop
    if frames < 30:
        return []

    def envelope(signal):
        signal = signal[:frames * hop].reshape(frames, -1).astype(np.float32)
        return np.sqrt(np.square(signal, out=signal).mean(axis=1))

    lead, backing = envelope(vocal), envelope(instrumental)
    peak = float(np.percentile(lead, 85))
    if peak <= 0:
        return []
    window = np.ones(5) / 5
    smoothed = np.convolve(lead, window, "same")
    active = (smoothed > 0.044 * peak) & (smoothed > 0.038 * np.convolve(backing, window, "same"))
    ranges = []
    for lo, hi in np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2):
        if hi - lo < 2:
            continue
        if ranges and lo - ranges[-1][1] <= 16:
            ranges[-1] = (ranges[-1][0], hi)
        else:
            ranges.append((lo, hi))
    return [(lo * hop / rate, hi * hop / rate) for lo, hi in ranges]


def _vocal_fraction(regions, start, end):
    if end <= start:
        return 0.0
    return sum(max(0.0, min(end, b) - max(start, a)) for a, b in regions) / (end - start)


def _dominant_vocal_island(regions, lo, hi, count):
    islands = [(max(a, lo), min(b, hi)) for a, b in regions if b > lo and a < hi]
    if not islands:
        return None
    start, stop = max(islands, key=lambda part: part[1] - part[0])
    span = stop - start
    if (span < max(5, 1.15 * count) or span < 0.7 * sum(b - a for a, b in islands)
            or max(start - lo, hi - stop) < 5):
        return None
    return start, stop


def _draft_island_agreement(trials, confirmed, regions):
    choices = {}
    soft = {"uncertain opening word", "low word evidence", "low opening word evidence"}
    for head, cues, reports in trials:
        for i, (cue, row) in enumerate(zip(cues, reports), head):
            wide, narrow = row.get("wide"), row.get("narrow")
            score = row.get("word_probability", 0)
            if (i not in confirmed and score >= 0.15 and set(row["issues"]) <= soft and wide and narrow
                    and abs(wide[0] - narrow[0]) <= 0.40 and abs(wide[1] - narrow[1]) <= 0.75
                    and 0.55 <= cue.end - cue.start <= 7 and _vocal_fraction(regions, cue.start, cue.end) >= 0.72):
                choices.setdefault(i, []).append((cue, score))
    corroborated = {}
    for i, alternatives in choices.items():
        for cue, _ in sorted(alternatives, key=lambda item: -item[1]):
            similar = [score for other, score in alternatives if abs(other.start - cue.start) <= 0.50
                       and abs(other.end - cue.end) <= 0.90]
            if (sum(score >= 0.20 for score in similar) >= 2 or len(similar) >= 3):
                corroborated[i] = replace(cue, score=max(similar), timing_source="draft-region")
                break
    # Weaker word evidence is never sufficient to make an entirely new section on its own.
    connected = set(confirmed)
    for _ in range(3):
        connected |= {i for i, cue in corroborated.items()
                      if any(0 < abs(i - other) <= 2 and _context_chain(
                          {i: cue, other: (confirmed if other in confirmed else corroborated)[other]}
                      ) for other in connected)}
    return {i: cue for i, cue in corroborated.items() if i in connected}


def _trim_vocal_gap_bounds(regions, lo, hi, count):
    if not regions or hi <= lo:
        return lo, hi, False
    island = _dominant_vocal_island(regions, lo, hi, count) if count >= 4 else None
    if island is not None:
        return island[0], island[1], True
    # Filter tiny boundary bleed (<1.8s) touching lo or hi when real vocal islands exist inside the gap.
    raw = [(max(a, lo), min(b, hi)) for a, b in regions if b > lo + 0.15 and a < hi - 0.15]
    substantial = [
        (a, b) for a, b in raw
        if b - a >= 1.8 or (a > lo + 0.8 and b < hi - 0.8 and b - a >= 0.7)
    ]
    islands = substantial or raw
    if not islands:
        return lo, hi, False
    total_vocal = sum(b - a for a, b in islands)
    if total_vocal < max(0.8, 0.45 * count):
        return lo, hi, False
    trimmed_lo = islands[0][0] if islands[0][0] - lo >= 2.5 else lo
    trimmed_hi = islands[-1][1] if hi - islands[-1][1] >= 2.5 else hi
    if trimmed_hi - trimmed_lo < max(0.8, 0.45 * count):
        return lo, hi, False
    return trimmed_lo, trimmed_hi, (trimmed_lo > lo + 1.0 or trimmed_hi < hi - 1.0)


def _draft_window_matches(blocks, left, right, windows, compare, vocal_regions):
    soft = {"uncertain opening word", "low word evidence", "low opening word evidence", "stretched onset"}
    checked, reports = compare(blocks[left:right], windows)
    accepted = {}
    for offset, (cue, row) in enumerate(zip(checked, reports)):
        idx = left + offset
        dur = cue.end - cue.start
        if dur < 0.16:
            continue
        if not row["issues"]:
            accepted[idx] = (replace(cue, timing_source="draft-context"), row, True)
            continue
        if not vocal_regions or not set(row["issues"]) <= soft:
            continue
        wide, narrow = row.get("wide"), row.get("narrow")
        prob = float(row.get("word_probability") or cue.score or 0.0)
        phrase_len = max(1, len(normalize_for_lyric_match(blocks[idx].sync_text)))
        if (
            wide and narrow
            and abs(wide[0] - narrow[0]) <= 0.45
            and abs(wide[1] - narrow[1]) <= 0.85
            and 0.20 <= dur <= max(8.0, phrase_len * 0.65)
            and prob >= 0.015
            and _vocal_fraction(vocal_regions, cue.start, cue.end) >= 0.48
        ):
            accepted[idx] = (replace(cue, score=max(cue.score, prob), timing_source="draft-region"), row, False)
    return accepted, checked, reports


def _draft_from_anchors(blocks, anchors, duration, compare, *, vocal_regions=()):
    results = dict(anchors)
    for _pass in range(3):
        added_in_pass = 0
        numbers = [-1, *sorted(results), len(blocks)]
        for previous, upcoming in zip(numbers, numbers[1:]):
            pending = upcoming - previous - 1
            if not 1 <= pending <= 18:
                continue
            lo = results[previous].end if previous >= 0 else 0.0
            hi = results[upcoming].start if upcoming < len(blocks) else duration
            if hi - lo <= 0.18 * pending:
                continue
            trimmed_lo, trimmed_hi, _ = _trim_vocal_gap_bounds(vocal_regions, lo, hi, pending)
            if not 0.20 * pending <= trimmed_hi - trimmed_lo <= min(95, 10.5 * pending + 36):
                continue
            include_left = pending < 3 and previous >= 0 and (trimmed_lo - lo) < 2.2
            include_right = pending < 3 and upcoming < len(blocks) and (hi - trimmed_hi) < 2.2
            left = previous if include_left else previous + 1
            right = (upcoming + 1) if include_right else upcoming
            start = results[left].start if include_left else trimmed_lo
            end = results[right - 1].end if include_right else trimmed_hi
            windows = ((max(0.0, start - 1.5), min(duration, end + 1.25)),
                       (max(0.0, start - 0.3), min(duration, end + 0.35)))
            if windows[0] == windows[1]:
                continue
            trials = []

            def compare_gap(part, ranges):
                cues, checks = compare(part, ranges)
                if vocal_regions:
                    trials.append((trial_start, cues, checks))
                return cues, checks

            try:
                trial_start = left
                found, _, _ = _draft_window_matches(blocks, left, right, windows, compare_gap, vocal_regions)
            except TimeoutError:
                break
            confirmed = {
                i: cue for i, (cue, _, is_strict) in found.items()
                if (is_strict or pending <= 4)
                and (i not in results or abs(cue.start - results[i].start) <= 1.1)
            }
            chain_indices = _context_chain(confirmed)
            # A single 1-line gap bounded tightly by confirmed neighbors on both sides is already contextually anchored.
            if pending == 1 and (previous + 1) in confirmed and previous >= 0 and upcoming < len(blocks):
                only_idx = previous + 1
                only_cue = confirmed[only_idx]
                if lo - 0.35 <= only_cue.start and only_cue.end <= hi + 0.35:
                    chain_indices = set(chain_indices) | {only_idx}
            for i in sorted(chain_indices):
                if previous < i < upcoming and i not in results:
                    cue = confirmed[i]
                    if cue.start >= lo - 0.35 and cue.end <= hi + 0.35:
                        a_t, b_t = max(lo, cue.start), min(hi, cue.end)
                        if b_t - a_t >= 0.20:
                            results[i] = replace(cue, start=a_t, end=b_t)
                            added_in_pass += 1

            unresolved_count = sum(i not in results for i in range(previous + 1, upcoming))
            if unresolved_count > 0 and (include_left or include_right):
                inner_left, inner_right = previous + 1, upcoming
                inner_windows = ((max(0.0, trimmed_lo - 1.5), min(duration, trimmed_hi + 1.25)),
                                 (max(0.0, trimmed_lo - 0.3), min(duration, trimmed_hi + 0.35)))
                if inner_windows[0] != inner_windows[1]:
                    try:
                        trial_start = inner_left
                        inner_found, _, _ = _draft_window_matches(
                            blocks, inner_left, inner_right, inner_windows, compare_gap, vocal_regions,
                        )
                    except TimeoutError:
                        break
                    inner_confirmed = {
                        i: cue for i, (cue, _, _) in inner_found.items()
                        if i not in results or abs(cue.start - results[i].start) <= 1.1
                    }
                    inner_with_neighbors = {
                        **inner_confirmed,
                        **{j: results[j] for j in (previous, upcoming) if j in results},
                    }
                    for i in sorted(_context_chain(inner_with_neighbors)):
                        if i not in inner_confirmed or i in results or not (previous < i < upcoming):
                            continue
                        cue = inner_confirmed[i]
                        lower = max((c.end for j, c in results.items() if j < i), default=lo)
                        upper = min((c.start for j, c in results.items() if j > i), default=hi)
                        a_t, b_t = max(lower, cue.start), min(upper, cue.end)
                        if b_t - a_t >= 0.20:
                            results[i] = replace(cue, start=a_t, end=b_t)
                            added_in_pass += 1
                unresolved_count = sum(i not in results for i in range(previous + 1, upcoming))
            if vocal_regions and (pending >= 3 or (pending >= 2 and trimmed_hi - trimmed_lo > 24)) and unresolved_count > 0:
                sub_left, sub_right = previous + 1, upcoming
                active_spans = [
                    (max(a, trimmed_lo), min(b, trimmed_hi))
                    for a, b in vocal_regions
                    if min(b, trimmed_hi) - max(a, trimmed_lo) >= 0.45
                ]
                if not active_spans:
                    active_spans = [(trimmed_lo, trimmed_hi)]
                weights = [
                    min(2.2, max(0.55, len(normalize_for_lyric_match(b.sync_text)) / 8.0))
                    for b in blocks[sub_left:sub_right]
                ]
                total_w = max(1e-6, sum(weights))
                fractions = np.r_[0.0, np.cumsum(weights)] / total_w
                positions = [active_time_at(active_spans, float(f)) for f in fractions]
                chunk_size = 4 if pending <= 7 else 5
                stride_size = 2 if pending <= 7 else 3
                for head in range(sub_left, sub_right, stride_size):
                    tail = min(sub_right, head + chunk_size)
                    if tail - head < 2 and sub_right - sub_left >= 2:
                        head = max(sub_left, sub_right - 2)
                    a_pos, b_pos = positions[head - sub_left], positions[tail - sub_left]
                    known_before = max((c.end for j, c in results.items() if j < head), default=lo)
                    known_after = min((c.start for j, c in results.items() if j >= tail), default=hi)
                    win_lo = max(known_before, min(a_pos, known_after - 1.0))
                    win_hi = min(known_after, max(b_pos, win_lo + 1.2))
                    sub_windows = (
                        (max(known_before, win_lo - 3.5), min(known_after, win_hi + 3.5)),
                        (max(known_before, win_lo - 1.5), min(known_after, win_hi + 1.5)),
                    )
                    if sub_windows[0] == sub_windows[1] or sub_windows[1][1] - sub_windows[1][0] < 0.8:
                        continue
                    try:
                        trial_start = head
                        sub_found, _, _ = _draft_window_matches(
                            blocks, head, tail, sub_windows, compare_gap, vocal_regions,
                        )
                    except TimeoutError:
                        break
                    subset = {
                        i: cue for i, (cue, _, _) in sub_found.items()
                        if _vocal_fraction(vocal_regions, cue.start, cue.end) >= 0.48
                        and (i not in results or abs(cue.start - results[i].start) <= 0.9)
                    }
                    with_neighbors = {
                        **subset,
                        **{j: results[j] for j in (head - 1, tail) if j in results},
                    }
                    for i in sorted(_context_chain(with_neighbors)):
                        if i not in subset or i in results or not (previous < i < upcoming):
                            continue
                        cue = subset[i]
                        lower = max((c.end for j, c in results.items() if j < i), default=lo)
                        upper = min((c.start for j, c in results.items() if j > i), default=hi)
                        a_t, b_t = max(lower, cue.start), min(upper, cue.end)
                        if b_t - a_t >= 0.30 and abs(a_t - cue.start) <= 0.30 and abs(b_t - cue.end) <= 0.35:
                            results[i] = replace(cue, start=a_t, end=b_t)
                            added_in_pass += 1
                if (
                    previous >= 0
                    and (previous + 1) not in results
                    and trimmed_hi - lo > 16.0
                ):
                    head_win = (
                        (max(0.0, results[previous].start - 0.8), min(hi, results[previous].end + 8.5)),
                        (results[previous].start, min(hi, results[previous].end + 6.5)),
                    )
                    if head_win[0] != head_win[1] and head_win[1][1] - head_win[1][0] >= 1.2:
                        try:
                            trial_start = previous
                            head_found, _, _ = _draft_window_matches(
                                blocks, previous, previous + 2, head_win, compare_gap, vocal_regions,
                            )
                            if (previous + 1) in head_found:
                                cue, row, is_strict = head_found[previous + 1]
                                if (is_strict or float(row.get("word_probability") or 0.0) >= 0.35) and cue.start >= lo - 0.35:
                                    a_t, b_t = max(lo, cue.start), min(hi, cue.end)
                                    if b_t - a_t >= 0.25:
                                        results[previous + 1] = replace(cue, start=a_t, end=b_t)
                                        added_in_pass += 1
                        except TimeoutError:
                            pass
                if (
                    pending <= 2
                    and (previous + 1) not in results
                    and active_spans
                    and active_spans[0][1] - active_spans[0][0] > 12.0
                ):
                    span_lo, span_hi = active_spans[0]
                    tail_win = (
                        (max(lo, span_hi - 9.0), min(hi, span_hi + 1.0)),
                        (max(lo, span_hi - 7.0), min(hi, span_hi + 0.5)),
                    )
                    if tail_win[0] != tail_win[1] and tail_win[1][1] - tail_win[1][0] >= 1.2:
                        try:
                            trial_start = previous + 1
                            tail_found, _, _ = _draft_window_matches(
                                blocks, previous + 1, previous + 2, tail_win, compare_gap, vocal_regions,
                            )
                            if (previous + 1) in tail_found:
                                cue, row, is_strict = tail_found[previous + 1]
                                if is_strict or float(row.get("word_probability") or 0.0) >= 0.30:
                                    a_t, b_t = max(lo, cue.start), min(hi, cue.end)
                                    if b_t - a_t >= 0.25:
                                        results[previous + 1] = replace(cue, start=a_t, end=b_t)
                                        added_in_pass += 1
                        except TimeoutError:
                            pass
                last_idx = upcoming - 1
                if (
                    len(active_spans) >= 2
                    and last_idx not in results
                    and last_idx > previous
                    and active_spans[-1][0] - trimmed_lo >= 6.0
                ):
                    last_span = active_spans[-1]
                    last_lo = max((c.end for j, c in results.items() if j < last_idx), default=lo)
                    last_win = (
                        (max(last_lo, last_span[0] - 2.0), min(hi, last_span[1] + 1.5)),
                        (max(last_lo, last_span[0] - 0.5), min(hi, last_span[1] + 0.5)),
                    )
                    if last_win[0] != last_win[1] and last_win[1][1] - last_win[1][0] >= 0.8:
                        try:
                            trial_start = last_idx
                            last_found, _, _ = _draft_window_matches(
                                blocks, last_idx, last_idx + 1, last_win, compare_gap, vocal_regions,
                            )
                            if last_idx not in last_found and last_span[1] - last_span[0] > 7.5:
                                tight_win = (
                                    (max(last_lo, last_span[1] - 6.5), min(hi, last_span[1] + 1.0)),
                                    (max(last_lo, last_span[1] - 5.0), min(hi, last_span[1] + 0.5)),
                                )
                                if tight_win[0] != tight_win[1] and tight_win[1][1] - tight_win[1][0] >= 0.8:
                                    last_found, _, _ = _draft_window_matches(
                                        blocks, last_idx, last_idx + 1, tight_win, compare_gap, vocal_regions,
                                    )
                            if last_idx in last_found:
                                cue, row, is_strict = last_found[last_idx]
                                if is_strict or float(row.get("word_probability") or 0.0) >= 0.35:
                                    a_t, b_t = max(last_lo, cue.start), min(hi, cue.end)
                                    if b_t - a_t >= 0.25:
                                        results[last_idx] = replace(cue, start=a_t, end=b_t)
                                        added_in_pass += 1
                        except TimeoutError:
                            pass
                supported = _draft_island_agreement(trials, results, vocal_regions)
                for i, cue in sorted(supported.items()):
                    if i in results or not (previous < i < upcoming):
                        continue
                    lower = max((c.end for j, c in results.items() if j < i), default=lo)
                    upper = min((c.start for j, c in results.items() if j > i), default=hi)
                    a_t, b_t = max(lower, cue.start), min(upper, cue.end)
                    if b_t - a_t >= 0.35 and abs(a_t - cue.start) <= 0.28 and abs(b_t - cue.end) <= 0.28:
                        results[i] = replace(cue, start=a_t, end=b_t)
                        added_in_pass += 1
        if not added_in_pass:
            break

    captions = []
    reports = []
    for i, block in enumerate(blocks):
        cue = results.get(i, CaptionLine(0, 0, block.text, 0, block.sync_text))
        if i in results and captions and cue.start < captions[-1].end and cue.end > captions[-1].end + 0.16:
            cue = replace(cue, start=captions[-1].end)
        issues = [] if i in results and cue.end - cue.start >= 0.16 else ["invalid timing", "missing lyric context"]
        captions.append(cue)
        reports.append({"line": i + 1, "start": cue.start, "end": cue.end, "word_probability": cue.score,
                        "method": cue.timing_source, "issues": issues})
    return captions, reports


def _complete_context_hints(blocks, mapped, duration):
    known = {cue.lyric_index: cue for cue in mapped}
    indices = [0, *sorted(known), len(blocks) + 1]
    starts = [0, *(known[i].start for i in indices[1:-1]), duration]
    hints = []
    for index, block in enumerate(blocks, 1):
        if index in known:
            hints.append(known[index])
            continue
        start = float(np.interp(index, indices, starts))
        end = min(duration, start + 5, float(np.interp(index + 1, indices, starts)))
        hints.append(CaptionLine(start, end, block.text, sync_text=block.sync_text, lyric_index=index))
    return hints


def _draft_audio_consensus(
    studio, baseline, checked, reports, ref_axis, first, second, *, vocal_regions=(), require_live_vocals: bool = False,
):
    """Transfer verified studio lyrics only in locally agreeing audio maps."""
    checked, reports = list(checked), list(reports)
    supported = {i: cue for i, (cue, row) in enumerate(zip(checked, reports)) if not row["issues"]}
    studio_by_idx = {source.lyric_index - 1: source for source in studio}
    deferred = []
    for source in studio:
        i = source.lyric_index - 1
        cue = baseline[i]
        has_live_vocals = bool(vocal_regions) and _vocal_fraction(vocal_regions, cue.start, cue.end) >= 0.45
        region_only = source.timing_source == "draft-region"
        if source.timing_source == "draft-transcript":
            min_score = 0.65 if has_live_vocals else 0.73
        elif region_only:
            min_score = 0.015 if has_live_vocals else 0.16
        elif source.timing_source == "draft-context":
            min_score = 0.03 if has_live_vocals else 0.15
        else:
            min_score = 0.15 if has_live_vocals else 0.35
        if i in supported or source.score < min_score:
            continue
        if source.review_reason and not (
            source.review_reason == "첫 발성 확인 필요"
            and source.score >= 0.45
            and has_live_vocals
        ):
            continue
        if source.start < ref_axis[0] or source.end > ref_axis[-1] or source.end - source.start < 0.20:
            continue
        points = np.linspace(source.start, source.end, 7)
        a, b = np.interp(points, ref_axis, first), np.interp(points, ref_axis, second)
        if max(abs(a - b)) > 1.35 or abs(a[0] - b[0]) > 0.95:
            continue
        pace = ((a[-1] - a[0]) / (source.end - source.start), (b[-1] - b[0]) / (source.end - source.start))
        if not all(0.60 <= ratio <= 1.6 for ratio in pace):
            continue
        if (require_live_vocals or region_only) and not has_live_vocals:
            deferred.append((i, source, cue, a, b, pace))
            continue
        left = max((item.start for k, item in supported.items() if k < i), default=-1.0)
        right = min((item.start for k, item in supported.items() if k > i), default=float("inf"))
        if not left + 0.18 <= cue.start <= right - 0.18:
            continue
        checked[i], reports[i] = cue, {"issues": [], "method": "audio-consensus"}
        supported[i] = cue
    if deferred:
        base_supported = dict(supported)
        for i, source, cue, a, b, pace in deferred:
            if max(abs(a - b)) > 0.85 or abs(a[0] - b[0]) > 0.65 or not all(0.70 <= ratio <= 1.45 for ratio in pace):
                continue
            left_idx = max((k for k in base_supported if k < i), default=None)
            right_idx = min((k for k in base_supported if k > i), default=None)
            if left_idx is None or right_idx is None or i - left_idx > 10 or right_idx - i > 10:
                continue
            left_src, right_src = studio_by_idx.get(left_idx), studio_by_idx.get(right_idx)
            if left_src is None or right_src is None:
                continue
            studio_span = right_src.start - left_src.end
            perf_span = base_supported[right_idx].start - base_supported[left_idx].end
            if studio_span < 0 or abs(perf_span - studio_span) > max(2.5, 0.25 * studio_span):
                continue
            left = max((item.start for k, item in supported.items() if k < i), default=-1.0)
            right = min((item.start for k, item in supported.items() if k > i), default=float("inf"))
            if not left + 0.18 <= cue.start <= right - 0.18:
                continue
            checked[i], reports[i] = cue, {"issues": [], "method": "audio-consensus"}
            supported[i] = cue
    return checked, reports


def _audible_timing_choice(source, cue, row, predictions, vocal_regions):
    allowed = {"uncertain opening word", "low word evidence", "low opening word evidence", "stretched onset"}
    phrase = normalize_for_lyric_match(source.sync_text or source.text)
    wide, narrow = row.get("wide"), row.get("narrow")
    if (not vocal_regions or len(phrase) < 4 or len(set(phrase)) < 2 or source.review_reason
            or source.score < 0.12 or not set(row["issues"]) <= allowed or row.get("word_probability", 0) < 0.03
            or not wide or not narrow or not 0.38 <= cue.end - cue.start <= 7.5
            or abs(wide[0] - narrow[0]) > 0.40 or abs(wide[1] - narrow[1]) > 0.65):
        return None
    here, elsewhere = sorted(predictions, key=lambda times: abs(times[0] - cue.start))
    if (abs(here[0] - cue.start) > 1.50 or abs(elsewhere[0] - here[0]) < 2.4
            or _vocal_fraction(vocal_regions, *elsewhere) >= 0.17
            or _vocal_fraction(vocal_regions, cue.start, cue.end) < 0.50):
        return None
    end = max((min(cue.end, b + 0.2) for a, b in vocal_regions if a < cue.end and b >= cue.start + 0.55),
              default=cue.end)
    return replace(cue, end=end)


def _recheck_draft_disagreement(studio, checked, reports, ref_axis, first, second, duration, check, *, vocal_regions=()):
    checked, reports = list(checked), list(reports)
    alternatives = {}
    predictions = {}
    sources = {}
    weak = []
    for cue in studio:
        i = cue.lyric_index - 1
        points = [cue.start, cue.end]
        a, b = np.interp(points, ref_axis, first), np.interp(points, ref_axis, second)
        sources[i] = cue
        predictions[i] = (a, b)
        alternatives[i] = (min(a[0], b[0]), max(a[1], b[1]))
        if i >= 2 and reports[i]["issues"] and max(abs(a - b)) > 1.35:
            weak.append(i)
    count = 0
    for _ in range(4):
        if not weak:
            break
        start = weak.pop(0)
        stop = start + 1
        while weak and weak[0] <= stop + 2 and weak[0] - start <= 4:
            stop = weak.pop(0) + 1
        if stop - start == 1 and len(checked) >= 2:
            if start > 0 and (start - 1) in alternatives:
                start -= 1
            elif stop < len(checked) and stop in alternatives:
                stop += 1
        local = {i: bounds for i, bounds in alternatives.items() if start <= i < stop}
        if len(local) < 2:
            continue
        lo, hi = min(a for a, _ in local.values()), max(b for _, b in local.values())
        if hi - lo > 42:
            continue
        windows = ((max(0, lo - 5), min(duration, hi + 4)),
                   (max(0, lo - 2), min(duration, hi + 1.5)))
        if windows[0] == windows[1]:
            continue
        found, checks = check(start, stop, windows)
        soft_disagreement = {"uncertain opening word", "low word evidence", "low opening word evidence", "stretched onset"}
        candidates = {}
        for i, (cue, row) in enumerate(zip(found, checks), start):
            if cue.end - cue.start <= 0.16:
                continue
            if i in local and not (local[i][0] - 1.6 <= cue.start <= local[i][1] + 0.8):
                continue
            if not row["issues"]:
                candidates[i] = cue
            elif (
                vocal_regions
                and set(row["issues"]) <= soft_disagreement
                and row.get("wide") and row.get("narrow")
                and abs(row["wide"][0] - row["narrow"][0]) <= 0.40
                and abs(row["wide"][1] - row["narrow"][1]) <= 0.65
                and float(row.get("word_probability") or 0.0) >= 0.08
                and _vocal_fraction(vocal_regions, cue.start, cue.end) >= 0.48
            ):
                candidates[i] = cue
        support = _context_chain(candidates)
        audible = {}
        for i, (cue, row) in enumerate(zip(found, checks), start):
            if i in sources and i not in support:
                verified = _audible_timing_choice(sources[i], cue, row, predictions[i], vocal_regions)
                if verified is not None:
                    audible[i] = verified
        for i in sorted(support | audible.keys()):
            if not reports[i]["issues"]:
                continue
            cue = audible[i] if i in audible else candidates[i]
            before = max((c.start for k, c in enumerate(checked[:i]) if not reports[k]["issues"]), default=-1.0)
            after = min((c.start for k, c in enumerate(checked[i + 1:], i + 1) if not reports[k]["issues"]), default=duration)
            if before + 0.18 <= cue.start <= after - 0.18:
                method = "vocal-region" if i in audible else "context"
                checked[i], reports[i] = cue, {**checks[i - start], "issues": [], "method": method}
                count += 1
    return checked, reports, count


def _export_cover_context(baseline, checked, reports, *, vocal_regions=()):
    usable = {i: cue for i, (cue, row) in enumerate(zip(checked, reports))
              if not row["issues"] and cue.end - cue.start >= 0.16}
    weak = {}
    vocal_corroborated = {}
    soft_issues = {"uncertain opening word", "low word evidence", "low opening word evidence", "missing lyric context", "stretched onset"}
    for i, row in enumerate(reports):
        if i in usable or not set(row["issues"]) <= soft_issues:
            continue
        wide, narrow = row.get("wide"), row.get("narrow")
        prob = float(row.get("word_probability") or 0.0)
        if not (wide and narrow):
            continue
        if (
            prob >= 0.16
            and abs(wide[0] - narrow[0]) <= 0.40 and abs(wide[1] - narrow[1]) <= 0.60
            and 0.6 <= narrow[1] - narrow[0] <= 8 and abs(narrow[0] - baseline[i].start) <= 2.4
        ):
            weak[i] = replace(baseline[i], start=narrow[0], end=narrow[1], score=prob)
        elif (
            vocal_regions
            and prob >= 0.025
            and abs(wide[0] - narrow[0]) <= 0.42 and abs(wide[1] - narrow[1]) <= 0.70
            and 0.35 <= narrow[1] - narrow[0] <= 8.5 and abs(narrow[0] - baseline[i].start) <= 2.2
            and _vocal_fraction(vocal_regions, narrow[0], narrow[1]) >= 0.48
        ):
            vocal_corroborated[i] = replace(baseline[i], start=narrow[0], end=narrow[1], score=prob)
    # Low word scores without separated vocal stem confirmation require three nearby lines
    # independently keeping the same order, pace, and timing in the two analysis windows.
    pool = {**usable, **weak, **vocal_corroborated}
    agreed = dict(vocal_corroborated)
    for i, cue in weak.items():
        offset = cue.start - baseline[i].start
        neighbors = {i: cue, **{j: pool[j] for j in range(max(0, i - 2), min(len(baseline), i + 3))
                               if j != i and j in pool and abs(pool[j].start - baseline[j].start - offset) <= 1.15}}
        supported = _context_chain(neighbors)
        if i in supported and len(supported) >= 3 and sum(
            j in usable or neighbors[j].score >= 0.23 for j in supported
        ) >= 2:
            agreed[i] = cue
        elif vocal_regions and _vocal_fraction(vocal_regions, cue.start, cue.end) >= 0.48:
            agreed[i] = cue
    placed = {}
    for i, cue in sorted({**usable, **agreed}.items()):
        row = reports[i]
        if placed and cue.start < next(reversed(placed.values())).start + 0.18:
            continue
        if row.get("method") == "audio-consensus":
            source = "music-consensus"
        elif row.get("method") == "vocal-region" or i in vocal_corroborated:
            source = "vocal-region"
        else:
            source = "context-agreement" if i in agreed else "context-vocal" if row.get("method") else "catalog-vocal"
        placed[i] = replace(baseline[i], start=cue.start, end=cue.end, score=cue.score, review_reason="",
                            timing_source=source)
    ordered = sorted(placed)
    for left, right in zip(ordered, ordered[1:]):
        if right != left + 2:
            continue
        a, missing, b = baseline[left:right + 1]
        start, stop = placed[left].end, placed[right].start
        # A single short gap bounded on both sides by placed lines can be interpolated safely.
        baseline_interpolable = (
            b.lyric_index - a.lyric_index == 2 and a.timing_source and missing.timing_source
            and b.timing_source and not any(c.review_reason for c in (a, missing, b))
            and max(missing.start - a.end, b.start - missing.end) <= 1.20
            and abs((placed[right].start - placed[left].start) - (b.start - a.start)) <= 1.10
            and 0.45 <= stop - start <= min(5.5, missing.end - missing.start + 1.20)
            and (not vocal_regions or _vocal_fraction(vocal_regions, start, stop) >= 0.35)
        )
        vocal_gap_interpolable = (
            bool(vocal_regions)
            and b.lyric_index - a.lyric_index == 2
            and not any(c.review_reason for c in (a, missing, b))
            and 0.45 <= stop - start <= 4.20
            and _vocal_fraction(vocal_regions, start, stop) >= 0.70
        )
        if baseline_interpolable or vocal_gap_interpolable:
            placed[left + 1] = replace(missing, start=start, end=stop, timing_source="interpolated",
                                       review_reason="")
    captions = [placed[i] for i in sorted(placed)]
    joined = 0
    for index, (cue, upcoming) in enumerate(zip(captions, captions[1:])):
        end = min(cue.end, upcoming.start)
        if (
            upcoming.lyric_index == cue.lyric_index + 1
            and 1e-6 < upcoming.start - end <= 0.95
            and upcoming.start - cue.start <= 8.5
        ):
            end = upcoming.start
            joined += 1
        captions[index] = replace(cue, end=end)
    unplaced = [{"lyric_index": cue.lyric_index, "text": cue.text, "start": None, "end": None,
                 "review_reason": "공연에서 앞뒤 가사와 함께 시각을 확인하지 못해 영상에 넣지 않음"}
                for i, cue in enumerate(baseline) if i not in placed]
    validate_caption_sequence(captions, len(captions))
    return captions, unplaced, joined


def align_cover_from_untimed_lyrics(
    blocks: list[LyricBlock], audio: Path, job: Path, duration: float, model_size: str, language: str,
    *, fill_unplaced: bool = False,
) -> tuple[list[CaptionLine], str]:
    captions, diagnostics, device = _estimate_untimed_alignment(blocks, audio, job, duration, model_size, language)
    if any(item["issues"] for item in diagnostics):
        retry_note = ""
        try:
            retry, retry_reports, device = _estimate_untimed_alignment(
                blocks, audio, job, duration, model_size, language, draft=True,
            )
        except (gr.Error, OSError, RuntimeError, ValueError, TimeoutError):
            retry, retry_reports = [], []
            retry_note = " · 추가 보컬 확인 실패"
        usable, unplaced = _merge_direct_cover_trials(blocks, captions, diagnostics, retry, retry_reports)
        if not usable and not fill_unplaced:
            raise gr.Error("공연 보컬에서 가사 시각을 확인하지 못했습니다. 원곡 음원이나 시간 가사(LRC)를 지정하세요.")
        if unplaced and fill_unplaced:
            estimates = _direct_cover_estimates(blocks, captions, diagnostics, retry, retry_reports, duration)
            regions = _cover_estimate_regions(audio, job, duration, estimates, usable)
            filled = _fill_unplaced_cover_captions(estimates, usable, duration, vocal_regions=regions)
            filled, recovered = _recheck_estimated_cover_gaps(filled, audio, job, duration, model_size, language, regions)
            return filled, (f"공연 보컬 확인 {len(usable) + recovered}/{len(blocks)}줄 · 예상 시각 {len(unplaced) - recovered}줄 "
                            f"({model_size}, {device.upper()}){retry_note}")
        if unplaced:
            (job / "unplaced_reference_lyrics.json").write_text(
                json.dumps(unplaced, ensure_ascii=False), encoding="utf-8",
            )
        validate_caption_sequence(usable, len(usable))
        return (
            usable,
            f"공연 보컬 구간 정렬 {len(usable)}/{len(blocks)}줄 · 미배치 {len(unplaced)}줄 "
            f"({model_size}, {device.upper()}){retry_note}",
        )
    captions = [
        replace(caption, end=min(caption.end, captions[index + 1].start))
        if index + 1 < len(captions) else caption
        for index, caption in enumerate(captions)
    ]
    validate_caption_sequence(captions, len(blocks))
    return captions, f"가사 원문 정렬 {len(captions)}/{len(blocks)}줄 · 두 번 검증 ({model_size}, {device.upper()})"


def _direct_cover_estimates(blocks, first, first_reports, retry, retry_reports, duration):
    estimates = []
    for index, block in enumerate(blocks):
        options = [(cues[index], reports[index]) for cues, reports in ((first, first_reports), (retry, retry_reports))
                   if index < len(cues) and index < len(reports)]
        valid = [cue for cue, report in options if 0 <= cue.start < cue.end <= duration
                 and not set(report["issues"]) & {"invalid timing", "text mismatch", "overlong line", "gap inside line"}]
        hint = max(valid, key=lambda cue: cue.score, default=CaptionLine(0, 0, block.text))
        estimates.append(CaptionLine(hint.start, hint.end, block.text, score=hint.score, sync_text=block.sync_text,
                                     lyric_index=index + 1, timing_source="live-estimate" if valid else ""))
    return estimates


def _cover_estimate_regions(audio, job, duration, estimates, anchors):
    regions = _separated_vocal_regions(audio)
    if regions or anchors:
        return regions
    try:
        return detect_vocal_activity(audio, job / "cover_activity", duration)
    except (RuntimeError, OSError, wave.Error):
        return [(cue.start, cue.end) for cue in estimates if cue.timing_source == "live-estimate"]


def _align_cover_without_reference(blocks, audio, job, duration, model_size, language, fill_unplaced):
    try:
        if fill_unplaced:
            return align_cover_from_untimed_lyrics(blocks, audio, job, duration, model_size, language, fill_unplaced=True)
        return align_cover_from_untimed_lyrics(blocks, audio, job, duration, model_size, language)
    except (gr.Error, RuntimeError, OSError, ValueError, TimeoutError) as exc:
        if not fill_unplaced:
            raise
        estimates = _direct_cover_estimates(blocks, [], [], [], [], duration)
        regions = _cover_estimate_regions(audio, job, duration, estimates, [])
        captions = _fill_unplaced_cover_captions(estimates, [], duration, vocal_regions=regions)
        return captions, f"보컬 정렬 실패로 가사 {len(captions)}줄 예상 배치 ({exc})"


def _merge_direct_cover_trials(blocks, first, first_reports, retry, retry_reports):
    keys = [normalize_for_lyric_match(block.sync_text) for block in blocks]
    counts = Counter(keys)
    confirmed = {i: cue for i, (cue, row) in enumerate(zip(retry, retry_reports, strict=True))
                 if not row["issues"] and cue.end - cue.start >= 0.16}
    candidates = {i: cue for i, (cue, row) in enumerate(zip(first, first_reports, strict=True))
                  if not row["issues"] and cue.end - cue.start >= 0.16}
    group = []
    groups = [group]
    for i, cue in candidates.items():
        if group and (i - group[-1] > 3 or cue.start - candidates[group[-1]].end > 9):
            group = []
            groups.append(group)
        group.append(i)

    accepted = dict(confirmed)
    for group in groups:
        # A sequence of the same repeated words can match the wrong chorus.
        if not any(counts[keys[i]] == 1 or (
            i in confirmed and abs(confirmed[i].start - candidates[i].start) <= 0.8
        ) for i in group):
            continue
        for i in group:
            cue = candidates[i]
            before = max((anchor.start for j, anchor in accepted.items() if j < i), default=-1.0)
            after = min((anchor.start for j, anchor in accepted.items() if j > i), default=float("inf"))
            if i not in accepted and before + 0.16 <= cue.start <= after - 0.16:
                accepted[i] = cue

    placed = []
    for i, cue in sorted(accepted.items()):
        if placed and cue.start < placed[-1].start + 0.16:
            continue
        if placed and cue.start < placed[-1].end:
            placed[-1] = replace(placed[-1], end=cue.start)
        placed.append(replace(cue, lyric_index=i + 1, review_reason="",
                              timing_source="context-vocal" if i in confirmed else "vocal"))
    indices = {cue.lyric_index for cue in placed}
    unplaced = [
        {"lyric_index": i, "text": block.text, "start": None, "end": None,
         "review_reason": "공연에서 이 가사의 시각을 확인하지 못함"}
        for i, block in enumerate(blocks, 1) if i not in indices
    ]
    return placed, unplaced


REFERENCE_REVIEW_REASONS = {
    "text mismatch": "가사 일치 근거 부족",
    "invalid timing": "타임스탬프 없음",
    "low word evidence": "원곡 단어 근거 부족",
    "gap inside line": "줄 중간 긴 간격",
    "overlong line": "가사에 비해 표시 시간이 김",
    "uncertain opening word": "첫 발성 확인 필요",
    "overlap": "인접 줄과 시간이 겹침",
    "stretched onset": "길게 잡힌 앞 단어의 시작이 불확실",
    "inconsistent timing": "두 번 정렬한 시간이 다름",
}


def _reference_draft_candidates(
    candidates: list[CaptionLine], diagnostics: list[dict], *, allow_partial: bool = False,
) -> tuple[list[CaptionLine], list[dict]]:
    usable = []
    unplaced = []
    supported = 0
    for index, (caption, diagnostic) in enumerate(zip(candidates, diagnostics, strict=True), 1):
        issues = set(diagnostic["issues"])
        reason = " · ".join(REFERENCE_REVIEW_REASONS[key] for key in REFERENCE_REVIEW_REASONS if key in issues)
        if issues & {"invalid timing", "text mismatch"} or (
            usable and caption.start < usable[-1].start + 0.16
        ):
            unplaced.append({"lyric_index": index, "text": caption.text, "start": None, "end": None,
                             "review_reason": reason or "앞 줄과 시작 시각이 겹쳐 배치하지 않음"})
            continue
        if not issues & {"low word evidence", "gap inside line"}:
            supported += 1
        if usable and caption.start < usable[-1].end:
            prev = usable[-1]
            usable[-1] = replace(prev, end=caption.start - 0.02,
                                  review_reason=prev.review_reason or "다음 줄 시작에 맞춰 종료 시간을 줄임")
        end = min(caption.end, caption.start + 8) if "overlong line" in issues else caption.end
        usable.append(replace(caption, lyric_index=index, end=end, review_reason=reason))

    if not usable or (supported * 2 < len(candidates) and not (allow_partial and supported >= 3)):
        raise gr.Error(
            f"원곡 보컬에서 가사 {supported}/{len(candidates)}줄만 확인했습니다. "
            "이 결과만으로 원곡 버전이 다르다고 판단할 수는 없습니다. "
            "가사 원문과 보컬 언어를 확인하거나 시간 가사(LRC)를 입력하세요."
        )
    validate_caption_sequence(usable, len(usable))
    return usable, unplaced


def _write_reference_draft_lrc(path: Path, captions: list[CaptionLine], artist: str, title: str) -> None:
    def stamp(seconds: float) -> str:
        minute, rest = divmod(round(seconds * 100), 6000)
        second, centisecond = divmod(rest, 100)
        return f"[{minute:02}:{second:02}.{centisecond:02}]"

    rows = [f"[ti:{' '.join(title.splitlines())}]", f"[ar:{' '.join(artist.splitlines())}]"]
    for index, caption in enumerate(captions):
        rows.append(stamp(caption.start) + caption.text)
        if index + 1 == len(captions) or captions[index + 1].start - caption.end >= 0.8:
            rows.append(stamp(caption.end))
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _write_reference_review_csv(path: Path, captions: list[CaptionLine], unplaced: list[dict]) -> None:
    entries = sorted([*(caption.__dict__ for caption in captions), *unplaced], key=lambda row: row["lyric_index"])
    with path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["번호", "공연 시작", "공연 종료", "가사", "검토 사유"])
        for row in entries:
            reason = row.get("review_reason", "")
            if row.get("timing_source") == "context-agreement" and not reason:
                reason = "개별 단어 근거가 낮아 앞뒤 가사의 시각 일치로 배치"
            if row.get("timing_source") == "music-consensus" and not reason:
                reason = "원곡 보컬과 두 오디오 시간축으로 확인 (공연 단어 미확인)"
            if row.get("timing_source") == "vocal-region" and not reason:
                reason = "자막 후보 시각 중 한 곳에서만 공연 발성이 확인됨 (공연 단어는 검토 필요)"
            if row.get("timing_source") == "interpolated" and not reason:
                reason = "인접 공연 보컬 두 줄 사이 시각 추정"
            writer.writerow([
                row["lyric_index"], *(
                    srt_time(row[key]) if row[key] is not None else "" for key in ("start", "end")
                ), row["text"], reason,
            ])


def _reference_demucs_input(reference_audio: Path, reference_file: object, job: Path) -> Path:
    uploaded = resolve_uploaded_path(reference_file)
    if uploaded is not None and uploaded.is_file():
        return uploaded
    yt_dir = job / "youtube_reference"
    if yt_dir.is_dir():
        media = sorted(
            path for path in yt_dir.iterdir()
            if path.is_file()
            and not path.name.endswith(".json")
            and path.suffix.lower() not in {".part", ".ytdl", ".jpg", ".jpeg", ".png", ".webp"}
        )
        if media:
            return media[0]
    return reference_audio


def _fill_unplaced_cover_captions(
    baseline: list[CaptionLine],
    captions: list[CaptionLine],
    duration: float,
    *,
    vocal_regions: tuple[tuple[float, float], ...] | list[tuple[float, float]] = (),
) -> list[CaptionLine]:
    """Ensure every baseline line appears in exported subtitles using reference/neighbor timing."""
    if not baseline or len(captions) >= len(baseline):
        return captions
    idx_by_lyric = {cue.lyric_index: i for i, cue in enumerate(baseline)}
    placed_by_idx = {idx_by_lyric[cue.lyric_index]: cue for cue in captions if cue.lyric_index in idx_by_lyric}
    if not placed_by_idx:
        regions = [(max(0.0, a), min(duration, b)) for a, b in sorted(vocal_regions) if min(duration, b) > max(0.0, a)]
        timed = all(cue.timing_source and cue.timing_source != "live-estimate" and cue.end > cue.start for cue in baseline)
        if not timed:
            regions = regions or [(0.0, duration)]
            count = len(baseline)
            baseline = [replace(cue, start=active_time_at(regions, index / count),
                                end=min(active_time_at(regions, (index + 1) / count),
                                        active_time_at(regions, index / count) + 5.5))
                        for index, cue in enumerate(baseline)]
        estimated = [replace(cue, timing_source="interpolated", review_reason="공연 시각을 확정하지 못해 예상 위치에 배치")
                     for cue in baseline]
        return _bound_cover_estimates(estimated, duration)

    anchors = sorted(placed_by_idx.items())
    for (left, before), (right, after) in zip([(-1, None), *anchors], [*anchors, (len(baseline), None)]):
        cursor = before.end if before else 0.0
        stop = after.start if after else duration
        previous = left
        for i in range(left + 1, right):
            cue = baseline[i]
            if cue.timing_source != "live-estimate" or not cursor + 0.06 * (i - previous - 1) <= cue.start < cue.end <= stop - 0.06 * (right - i - 1):
                continue
            if vocal_regions and not any(a < cue.end and b > cue.start for a, b in vocal_regions):
                continue
            placed_by_idx[i] = replace(cue, timing_source="interpolated", review_reason="보컬 후보 시각을 사용한 예상 배치")
            cursor = cue.end
            previous = i

    def weight(cue: CaptionLine) -> float:
        return float(max(2, len(normalize_for_lyric_match(cue.sync_text or cue.text))))

    n = len(baseline)
    idx = 0
    while idx < n:
        if idx in placed_by_idx:
            idx += 1
            continue
        start_i = idx
        while idx < n and idx not in placed_by_idx:
            idx += 1
        end_i = idx - 1
        count = end_i - start_i + 1
        left_i = start_i - 1 if start_i > 0 and (start_i - 1) in placed_by_idx else None
        right_i = end_i + 1 if end_i + 1 < n and (end_i + 1) in placed_by_idx else None

        if left_i is not None and right_i is not None:
            win_start = placed_by_idx[left_i].end
            win_end = placed_by_idx[right_i].start
            if win_end - win_start < 0.08 * count:
                win_start = max(placed_by_idx[left_i].start + 0.15, win_end - 0.12 * count)
            all_timed = all(baseline[k].timing_source not in ("", "live-estimate") for k in (left_i, *range(start_i, end_i + 1), right_i))
            if all_timed and baseline[right_i].start > baseline[left_i].end + 0.15:
                src_lo = baseline[left_i].end
                src_span = baseline[right_i].start - src_lo
                dst_span = max(0.08 * count, win_end - win_start)
                cursor = win_start
                for k in range(start_i, end_i + 1):
                    remaining = end_i - k
                    s = win_start + (baseline[k].start - src_lo) / src_span * dst_span
                    e = win_start + (baseline[k].end - src_lo) / src_span * dst_span
                    s = max(cursor, min(s, win_end - 0.12 * (remaining + 1)))
                    e = max(s + 0.12, min(e, win_end - 0.12 * remaining))
                    placed_by_idx[k] = replace(baseline[k], start=s, end=e, timing_source="interpolated", review_reason="")
                    cursor = e
            else:
                weights = [weight(baseline[k]) for k in range(start_i, end_i + 1)]
                total_w = sum(weights) or float(count)
                sub_start, sub_end = win_start, win_end
                span = max(0.08 * count, sub_end - sub_start)
                if span > 6.5 * count:
                    interior_islands = [
                        (a, b) for a, b in vocal_regions
                        if a >= win_start + 2.0 and b <= win_end - 2.0 and 0.8 * count <= (b - a) <= 7.5 * count
                    ]
                    active = [
                        (max(a, win_start), min(b, win_end))
                        for a, b in vocal_regions
                        if b > win_start + 0.1 and a < win_end - 0.1
                    ]
                    if interior_islands:
                        sub_start, sub_end = max(interior_islands, key=lambda pair: pair[1] - pair[0])
                    elif active and 0.4 * count <= (active[-1][1] - active[0][0]) <= 6.5 * count:
                        sub_start, sub_end = active[0][0], active[-1][1]
                    else:
                        sub_end = min(win_end, win_start + 5.5 * count)
                    span = max(0.08 * count, sub_end - sub_start)
                cursor = sub_start
                for offset, k in enumerate(range(start_i, end_i + 1)):
                    dur = span * (weights[offset] / total_w)
                    e = sub_end if k == end_i else min(sub_end, cursor + dur)
                    placed_by_idx[k] = replace(baseline[k], start=cursor, end=max(cursor + 0.08, e),
                                               timing_source="interpolated", review_reason="")
                    cursor = placed_by_idx[k].end
        elif right_i is not None:
            win_end = placed_by_idx[right_i].start
            all_timed = all(baseline[k].timing_source not in ("", "live-estimate") for k in (*range(start_i, end_i + 1), right_i))
            if all_timed:
                shift = win_end - baseline[right_i].start
                cursor = 0.0
                for k in range(start_i, end_i + 1):
                    remaining = end_i - k
                    s = max(cursor, min(baseline[k].start + shift, win_end - 0.15 * (remaining + 1)))
                    e = max(s + 0.15, min(baseline[k].end + shift, win_end - 0.15 * remaining))
                    placed_by_idx[k] = replace(baseline[k], start=s, end=e, timing_source="interpolated", review_reason="")
                    cursor = e
            else:
                est_total = min(win_end, 3.2 * count)
                cursor = max(0.0, win_end - est_total)
                step = (win_end - cursor) / count
                for k in range(start_i, end_i + 1):
                    e = win_end if k == end_i else cursor + step
                    placed_by_idx[k] = replace(baseline[k], start=cursor, end=max(cursor + 0.15, e),
                                               timing_source="interpolated", review_reason="")
                    cursor = placed_by_idx[k].end
        elif left_i is not None:
            win_start = placed_by_idx[left_i].end
            all_timed = all(baseline[k].timing_source not in ("", "live-estimate") for k in (left_i, *range(start_i, end_i + 1)))
            if all_timed and win_start < duration - 0.15 * count:
                shift = win_start - baseline[left_i].end
                cursor = win_start
                for k in range(start_i, end_i + 1):
                    remaining = end_i - k
                    s = max(cursor, min(baseline[k].start + shift, duration - 0.15 * (remaining + 1)))
                    e = max(s + 0.15, min(baseline[k].end + shift, duration - 0.15 * remaining))
                    placed_by_idx[k] = replace(baseline[k], start=s, end=e, timing_source="interpolated", review_reason="")
                    cursor = e
            else:
                tail_start = win_start
                if duration - win_start > 15.0 and vocal_regions:
                    later = [
                        (max(a, win_start), min(b, duration))
                        for a, b in vocal_regions
                        if a > win_start + 5.0 and b - max(a, win_start) >= 2.0 and a < duration - 4.0
                    ]
                    if later:
                        tail_start = later[0][0]
                est_total = min(max(0.15 * count, duration - tail_start), 3.5 * count)
                step = est_total / count
                cursor = tail_start
                for k in range(start_i, end_i + 1):
                    e = min(duration, cursor + step)
                    placed_by_idx[k] = replace(baseline[k], start=cursor, end=max(cursor + 0.12, e),
                                               timing_source="interpolated", review_reason="")
                    cursor = placed_by_idx[k].end

    result = [placed_by_idx[i] for i in sorted(placed_by_idx)]
    for idx in range(len(result) - 1):
        cue, nxt = result[idx], result[idx + 1]
        end = min(cue.end, nxt.start)
        if nxt.lyric_index == cue.lyric_index + 1 and 1e-6 < nxt.start - end <= 0.95 and nxt.start - cue.start <= 8.5:
            end = nxt.start
        result[idx] = replace(cue, end=end)
    return _bound_cover_estimates(result, duration)


def _bound_cover_estimates(cues: list[CaptionLine], duration: float) -> list[CaptionLine]:
    step = min(0.05, duration / (2 * len(cues)))
    starts = []
    for index, cue in enumerate(cues):
        earliest = starts[-1] + step if starts else 0.0
        latest = duration - step * (len(cues) - index)
        starts.append(max(earliest, min(cue.start, latest)))
    stops = [*starts[1:], duration]
    bounded = [replace(cue, start=start, end=min(stop, max(start + step, cue.end)))
               for cue, start, stop in zip(cues, starts, stops, strict=True)]
    validate_caption_sequence(bounded, len(cues))
    return bounded


def _refine_estimated_cover_gaps(cues, duration, vocal_regions, compare):
    """Recheck consecutive guesses against the local performance before extrapolating."""
    refined = list(cues)
    runs = []
    first = None
    for index, cue in enumerate([*cues, None]):
        if cue is not None and cue.timing_source == "interpolated" and not cue.review_reason:
            if first is None:
                first = index
        elif first is not None:
            if index - first >= 3 and (first > 0 or index < len(cues)):
                runs.append((first, index))
            first = None
    recovered = 0
    for first, stop in sorted(runs, key=lambda pair: pair[1] - pair[0], reverse=True)[:3]:
        lo = refined[first - 1].end if first else 0.0
        hi = refined[stop].start if stop < len(refined) else duration
        if hi - lo < max(7.0, 0.75 * (stop - first)):
            continue
        inner_lo, inner_hi, narrowed = _trim_vocal_gap_bounds(vocal_regions, lo, hi, stop - first)
        wide = (lo, hi)
        if not narrowed:
            wide = (max(0.0, lo - 1.5), min(duration, hi + 1.5))
        checked, reports = compare(first, stop, (wide, (inner_lo, inner_hi)))
        accepted = {}
        cursor = lo
        for index, (cue, report) in enumerate(zip(checked, reports), first):
            if report["issues"] or not cursor <= cue.start < cue.end <= hi:
                continue
            accepted[index] = replace(refined[index], start=cue.start, end=cue.end, score=cue.score,
                                      timing_source="context-vocal", review_reason="")
            cursor = cue.end
        if len(accepted) < 2:
            continue
        indices = sorted(accepted)
        pace = float(np.median([(accepted[b].start - accepted[a].start) / (b - a) for a, b in zip(indices, indices[1:])]))
        if not 0.4 <= pace <= 9.0:
            continue
        anchors = [first - 1, *indices, stop]
        for before, after in zip(anchors, anchors[1:]):
            count = after - before - 1
            if not count:
                continue
            left = accepted[before].end if before in accepted else lo
            right = accepted[after].start if after in accepted else hi
            span = min(right - left, pace * count)
            origin = right - span if before < first else left
            for offset, index in enumerate(range(before + 1, after)):
                start = origin + span * offset / count
                end = min(origin + span * (offset + 1) / count, start + max(0.4, pace * 0.85))
                refined[index] = replace(refined[index], start=start, end=end,
                                         review_reason="재확인한 주변 가사의 간격으로 예상 배치")
        for index, cue in accepted.items():
            refined[index] = cue
        recovered += len(accepted)
    return (_bound_cover_estimates(refined, duration) if recovered else refined), recovered


def _recheck_estimated_cover_gaps(captions, audio, job, duration, model_size, language, vocal_regions):
    def compare(first, stop, windows):
        blocks = [LyricBlock(cue.text, cue.sync_text or cue.text) for cue in captions[first:stop]]
        gap_job = job / "cover_gap_recheck" / f"{first + 1}-{stop}"
        gap_job.mkdir(parents=True, exist_ok=True)
        try:
            checked, reports, _ = _estimate_untimed_alignment(blocks, audio, gap_job, duration, model_size, language,
                                                               opening_windows=windows)
            return checked, reports
        except (gr.Error, RuntimeError, OSError, ValueError):
            return [], []

    return _refine_estimated_cover_gaps(captions, duration, vocal_regions, compare)


def make_cover_captions(
    video: Path,
    reference_file: object,
    reference_youtube_url: str,
    artist: str,
    song_title: str,
    lyrics: str,
    lyric_grouping: str,
    sync_source: str,
    use_lrclib: bool,
    model_size: str,
    language: str,
    separate_first: bool,
    duration: float,
    job: Path,
    asr_backend: str = "faster-whisper",
    *,
    fill_unplaced: bool = False,
) -> tuple[list[CaptionLine], str]:
    reference_audio = None
    reference_duration = None
    original_draft = None
    draft_blocks = []
    notes = []
    overrides = _catalog_overrides(lyrics)
    catalog = overrides is not None
    input_artist, input_song_title = artist, song_title
    if reference_file or reference_youtube_url or (artist and song_title):
        try:
            reference_audio, note, artist, song_title = prepare_reference_audio(
                reference_file, reference_youtube_url, artist, song_title, job
            )
        except OfficialReferenceNotFound as exc:
            notes.append(f"{exc} 원곡 없이 정렬합니다.")
    if reference_audio is not None:
        reference_duration = ffprobe_duration(reference_audio)
        notes.append(note)

    baseline = parse_cover_lrc(lyrics, sync_source)
    if baseline:
        blocks = _cover_sync_blocks([LyricBlock(cue.text, cue.sync_text) for cue in baseline], language, sync_source)
        baseline = [replace(cue, sync_text=block.sync_text) for cue, block in zip(baseline, blocks, strict=True)]
    auto_fetched_plain = False
    if catalog:
        if not use_lrclib:
            raise gr.Error("가사 자동 검색이 꺼져 있습니다. 자동 검색을 켜거나 가사를 입력하세요.")
        if reference_audio is None or reference_duration is None:
            if overrides:
                raise gr.Error("가사를 자동으로 가져오려면 LRCLIB를 켜고 앨범 정보가 있는 공식 원곡을 지정하세요.")
            lrc, note = fetch_lrclib_synced_lyrics(artist, song_title, duration)
            if lrc:
                baseline = _catalog_captions(lrc, duration, overrides)
                notes.append(note)
            else:
                fetched = _fetch_auto_plain_lyrics(
                    input_artist, input_song_title, artist, song_title, None,
                )
                if fetched is None:
                    raise gr.Error("일치하는 가사를 찾지 못했습니다. 원곡 아티스트와 제목으로 검색하거나 가사를 입력하세요.")
                lyrics, lyric_source, artist, song_title = fetched
                catalog = False
                auto_fetched_plain = True
                notes.append(f"가사 자동 조회 ({lyric_source})")
                if not reference_file and not reference_youtube_url and (artist, song_title) != (input_artist, input_song_title):
                    try:
                        reference_audio, source_note, artist, song_title = prepare_reference_audio(
                            None, "", artist, song_title, job,
                        )
                        reference_duration = ffprobe_duration(reference_audio)
                        notes.append(source_note)
                    except OfficialReferenceNotFound:
                        notes.append("가사를 찾았으며 공연 보컬로 정렬합니다.")
        else:
            source_artist, source_title = artist, song_title
            try:
                source_artist, source_title, album = _catalog_reference_metadata(job, artist, song_title)
                lrc, note = _catalog_lyrics(source_artist, source_title, album, reference_duration)
                baseline = _catalog_captions(lrc, reference_duration, overrides)
                notes.append(note)
            except gr.Error as catalog_exc:
                if overrides:
                    raise
                lrc, note = fetch_lrclib_synced_lyrics(source_artist, source_title, reference_duration)
                if not lrc and (source_artist != input_artist or source_title != input_song_title):
                    lrc, note = fetch_lrclib_synced_lyrics(input_artist, input_song_title, reference_duration)
                if lrc:
                    baseline = _catalog_captions(lrc, reference_duration, overrides)
                    notes.append(note)
                else:
                    yt_info = next((job / "youtube_reference").glob("reference_download*.info.json"), None)
                    yt_url = reference_youtube_url or (
                        json.loads(yt_info.read_text(encoding="utf-8")).get("webpage_url", "") if yt_info else ""
                    )
                    fetched = _fetch_auto_plain_lyrics(
                        input_artist, input_song_title, source_artist, source_title, reference_duration, yt_url,
                    )
                    if fetched is None:
                        raise gr.Error("레퍼런스에 맞는 가사를 찾지 못했습니다. 곡 제목을 확인하거나 가사를 입력하세요.") from catalog_exc
                    lyrics, lyric_source, artist, song_title = fetched
                    catalog = False
                    auto_fetched_plain = True
                    notes.append(f"가사 자동 조회 ({lyric_source})")
    if not catalog and baseline:
        notes.append("입력 LRC")
    elif not catalog:
        cleaned, removed = remove_duplicate_full_lyrics(lyrics)
        effective_grouping = "Every non-empty line" if auto_fetched_plain else lyric_grouping
        effective_sync_source = "All lines" if auto_fetched_plain else sync_source
        blocks = split_lyric_blocks(cleaned, effective_grouping, effective_sync_source)
        if not blocks:
            raise gr.Error("정렬할 가사 블록이 없습니다.")
        blocks = _cover_sync_blocks(blocks, language, effective_sync_source)
        if removed:
            notes.append("중복 가사 1회 제거")
        lrc = ""
        if use_lrclib:
            lrc, note = fetch_lrclib_synced_lyrics(
                artist, song_title, reference_duration or duration, len(blocks)
            )
            notes.append(note)
        baseline, lrc_score, _ = verified_lrclib_timing(blocks, lrc, reference_duration or 24 * 3600)
        if lrc and not baseline:
            notes.append(f"LRCLIB 가사 불일치로 제외 (일치도 {lrc_score:.2f})")
        if not baseline and reference_audio is not None and reference_duration is not None:
            reference_vocals = reference_audio
            if separate_first:
                try:
                    reference_vocals, device = separate_vocals_with_device(
                        _reference_demucs_input(reference_audio, reference_file, job),
                        job / "original_vocals",
                    )
                    notes.append(f"원곡 보컬 분리 {device}")
                except (RuntimeError, OSError):
                    notes.append("원곡 보컬을 분리하지 못해 원곡 믹스로 분석")
            try:
                candidates, diagnostics, device = _estimate_untimed_alignment(
                    blocks, reference_vocals, job, reference_duration, model_size, language, draft=True,
                )
                original_draft, _ = _reference_draft_candidates(candidates, diagnostics, allow_partial=True)
            except (gr.Error, OSError, RuntimeError, ValueError, TimeoutError) as exc:
                if not fill_unplaced:
                    raise
                vocal_audio = _cover_vocal_audio(video, job, separate_first, notes)
                captions, note = _align_cover_without_reference(blocks, vocal_audio, job, duration, model_size, language, True)
                return captions, " / ".join([note, *notes, f"원곡 초안 정렬 실패: {exc}"])
            draft_blocks = blocks
            baseline = original_draft
            notes.append(f"원곡 LRC 초안 {len(baseline)}/{len(blocks)}줄 ({model_size}, {device.upper()})")
        elif not baseline:
            vocal_audio = _cover_vocal_audio(video, job, separate_first, notes)
            captions, note = _align_cover_without_reference(blocks, vocal_audio, job, duration, model_size, language, fill_unplaced)
            return captions, " / ".join([note, *notes])

    validate_caption_sequence(baseline, len(baseline))
    reference_tolerance = 0.0
    reference_mapping_failed = False
    reference_captions = baseline
    opening_plan = None
    if reference_audio is not None:
        performance_audio = job / "performance_22050.wav"
        extract_alignment_audio(video, performance_audio)
        try:
            baseline, note = warp_captions_with_dtw(
                baseline, reference_audio, performance_audio, job, duration, isolate=True
            )
            _remember_aligned_reference(job, input_artist, input_song_title)
            # Windowed audio activity and recognized word times have limited onset precision.
            reference_tolerance = 0.35
            notes.append(note)
            opening_plan = _plan_cover_opening(reference_captions, baseline, duration)
            if opening_plan is None and original_draft is not None:
                time_map = job / "dtw" / "time_map.npz"
                if time_map.is_file():
                    with np.load(time_map, allow_pickle=False) as mapping:
                        opening_plan = _plan_sparse_cover_opening(
                            reference_captions, baseline, duration, mapping["reference"], mapping["performance"],
                        )
        except gr.Error as exc:
            if (original_draft is not None or catalog) and overrides:
                raise gr.Error(f"원곡 시간은 만들었지만 공연으로 옮기지 못해 내보내지 않았습니다. {exc}") from exc
            if original_draft is not None or catalog:
                vocal_audio = _cover_vocal_audio(video, job, separate_first, notes)
                fallback_blocks = draft_blocks or [LyricBlock(c.text, c.sync_text) for c in baseline]
                captions, note = _align_cover_without_reference(
                    fallback_blocks, vocal_audio, job, duration, model_size, language, fill_unplaced and not overrides,
                )
                return captions, " / ".join([f"원곡 길이 차이로 공연 보컬 직접 정렬 ({exc})", note, *notes])
            reference_mapping_failed = True
            notes.append(f"원곡 오디오 정렬 생략: {exc}")
    if baseline[-1].end > duration:
        scale = duration / baseline[-1].end
        baseline = [replace(caption, start=caption.start * scale, end=caption.end * scale) for caption in baseline]
        notes.append("영상 길이에 맞춰 초기 탐색 범위 조정")

    vocal_audio = _cover_vocal_audio(video, job, separate_first, notes)
    if draft_blocks:
        baseline = _complete_context_hints(draft_blocks, baseline, duration)
    else:
        baseline = [replace(cue, lyric_index=cue.lyric_index or i,
                            timing_source=cue.timing_source or "reference") for i, cue in enumerate(baseline, 1)]
    alignment_blocks = [LyricBlock(caption.text, caption.sync_text) for caption in baseline]
    detected_language = infer_lyric_language(alignment_blocks, language) or "auto"
    if reference_audio is not None and not reference_mapping_failed:
        groups = _catalog_vocal_groups(baseline)
        hints = [(cue.start, cue.end) for cue in baseline]
        if original_draft is not None:
            known_indices = {cue.lyric_index for cue in original_draft}
            known = [cue for cue in baseline if cue.lyric_index in known_indices]
            groups = [(known[left].lyric_index - 1, known[right - 1].lyric_index, start, end)
                      for left, right, start, end in _catalog_vocal_groups(known)]
        checked, report, device = _estimate_untimed_alignment(
            alignment_blocks, vocal_audio, job, duration, model_size, detected_language,
            catalog_groups=groups, search_hints=hints if original_draft is None else None,
        )
        if original_draft is not None:
            near = {i: cue for i, (cue, row) in enumerate(zip(checked, report))
                    if not row["issues"] and abs(cue.start - baseline[i].start) <= 2.5}
            confirmed = _context_chain(near, hints)
            report = [row if row["issues"] or i in confirmed else {**row, "issues": ["missing lyric context"]}
                      for i, row in enumerate(report)]
        if opening_plan and (not report or report[0]["issues"]):
            try:
                limit, windows = opening_plan.count, opening_plan.windows
                if original_draft is not None:
                    limit, windows = _draft_opening_scope(opening_plan, reference_captions, baseline, duration)
                opening, opening_report, _ = _estimate_untimed_alignment(
                    alignment_blocks[:limit], vocal_audio, job, duration, model_size, detected_language,
                    opening_windows=windows,
                )
                checked, report, count = _merge_context_opening(
                    reference_captions, baseline, opening_plan, checked, report, opening, opening_report,
                )
                if count < opening_plan.count < limit:
                    retry_job = job / "short_cover_opening"
                    retry_job.mkdir(exist_ok=True)
                    opening, opening_report, _ = _estimate_untimed_alignment(
                        alignment_blocks[:opening_plan.count], vocal_audio, retry_job, duration, model_size,
                        detected_language, opening_windows=opening_plan.windows,
                    )
                    retry_checked, retry_report, retry_count = _merge_context_opening(
                        reference_captions, baseline, opening_plan, checked, report, opening, opening_report,
                    )
                    if retry_count > count:
                        checked, report, count = retry_checked, retry_report, retry_count
                if count:
                    notes.append(f"초반에 실제로 이어진 가사 {count}줄 재확인")
            except (gr.Error, RuntimeError, OSError, ValueError) as exc:
                notes.append(f"초반 재확인 실패: {exc}")
        vocal_regions = _separated_vocal_regions(vocal_audio)
        local_map = job / "dtw" / "timing_consensus.npz"
        if original_draft is not None:
            if local_map.is_file():
                with np.load(local_map, allow_pickle=False) as mapping:
                    checked, report = _draft_audio_consensus(
                        original_draft, baseline, checked, report,
                        mapping["reference"], mapping["first"], mapping["second"], vocal_regions=vocal_regions,
                    )
                    def confirm_disagreement(left, right, windows):
                        try:
                            segment_job = job / "cover_disagreement" / f"{left + 1}-{right}"
                            segment_job.mkdir(parents=True, exist_ok=True)
                            cues, checks, _ = _estimate_untimed_alignment(
                                alignment_blocks[left:right], vocal_audio, segment_job, duration, model_size, detected_language,
                                opening_windows=windows,
                            )
                            return cues, checks
                        except (gr.Error, RuntimeError, OSError, ValueError) as exc:
                            notes.append(f"오디오 시간축 불일치 구간 재확인 실패: {exc}")
                            return [], []

                    checked, report, recovered_disagreement = _recheck_draft_disagreement(
                        original_draft, checked, report, mapping["reference"], mapping["first"],
                        mapping["second"], duration, confirm_disagreement,
                        vocal_regions=vocal_regions,
                    )
                    if recovered_disagreement:
                        notes.append(f"오디오 시간축 불일치 구간 공연 보컬로 {recovered_disagreement}줄 재확인")
        elif local_map.is_file() and vocal_regions and len(reference_captions) == len(baseline):
            studio_lrc_cues = [
                replace(cue, score=max(0.85, cue.score), timing_source="lrclib", lyric_index=idx)
                for idx, cue in enumerate(reference_captions, 1)
            ]
            with np.load(local_map, allow_pickle=False) as mapping:
                checked, report = _draft_audio_consensus(
                    studio_lrc_cues, baseline, checked, report,
                    mapping["reference"], mapping["first"], mapping["second"],
                    vocal_regions=vocal_regions, require_live_vocals=True,
                )
        captions, unplaced, joined = _export_cover_context(baseline, checked, report, vocal_regions=vocal_regions)
        if not captions and not (fill_unplaced and not overrides):
            raise gr.Error("공연 보컬에서 연속 가사 시각을 확인하지 못해 원곡 시각을 영상에 넣지 않았습니다.")
        if fill_unplaced and unplaced and not overrides:
            captions = _fill_unplaced_cover_captions(baseline, captions, duration, vocal_regions=vocal_regions)
            captions, rechecked = _recheck_estimated_cover_gaps(captions, vocal_audio, job, duration, model_size,
                                                               detected_language, vocal_regions)
            unplaced = []
            notes.append("미배치 가사를 앞뒤 구간에 맞춰 전체 보간")
            if rechecked:
                notes.append(f"예상 구간 보컬 재확인 {rechecked}줄")
        if original_draft is None and (chorus_windows := _chorus_wordless_windows(captions, duration)):
            try:
                spoken = _scan_wordless_performance(vocal_audio, job / "audio.wav", model_size,
                                                     detected_language, chorus_windows)
                counts = Counter(normalize_for_lyric_match(cue.sync_text or cue.text) for cue in baseline)
                repeat_keys = set() if (fill_unplaced and not overrides) else {
                    key for key, count in counts.items() if count >= 2
                }
                guard_options = {"repeat_keys": repeat_keys, "keep_uncertain": fill_unplaced and not overrides}
                checked_captions, omitted, changes = _wordless_caption_guard(
                    captions, spoken["analyses"], **guard_options,
                )
                if changes:
                    try:
                        verification = _scan_wordless_performance(
                            vocal_audio, job / "audio.wav", model_size, detected_language,
                            [change["before"] for change in changes], recheck=True,
                        )
                    except (RuntimeError, OSError, ValueError) as exc:
                        notes.append(f"허밍 구간 가사 재확인 생략: {exc}")
                    else:
                        first_omitted = len(omitted)
                        checked_captions, omitted, changes = _wordless_caption_guard(
                            captions, spoken["analyses"], recheck=verification["analyses"], **guard_options,
                        )
                        if len(omitted) < first_omitted:
                            notes.append(f"공연 가사 재인식으로 {first_omitted - len(omitted)}줄 복구")
                captions = checked_captions
                unplaced.extend(omitted)
                (job / "wordless_chorus.json").write_text(json.dumps(changes, indent=2), encoding="utf-8")
                if changes:
                    notes.append(f"후렴 허밍·추임새 또는 근거 부족으로 자막 {len(changes)}줄 정리")
                validate_caption_sequence(captions, len(captions))
            except (RuntimeError, OSError, ValueError) as exc:
                notes.append(f"허밍 구간 확인 생략: {exc}")
        recovered = sum(cue.timing_source in ("context-vocal", "context-agreement") for cue in captions)
        if original_draft is not None:
            _write_reference_draft_lrc(job / "original-draft.lrc", original_draft, artist, song_title)
            transferred = sum(cue.timing_source == "music-consensus" for cue in captions)
            notes.append(f"원곡 보컬과 두 오디오 시간축 일치 {transferred}줄 (공연 단어 미확인)")
        (job / "unplaced_reference_lyrics.json").write_text(json.dumps(unplaced, ensure_ascii=False), encoding="utf-8")
        notes.append(f"공연 가사 {len(captions)}/{len(baseline)}줄 · 문맥 재탐색 {recovered}줄 · 미배치 {len(unplaced)}줄 ({device.upper()})")
        notes.append(f"짧은 자막 공백 {joined}곳 연결")
        return captions, " / ".join(notes)
    try:
        words, device = transcribe_vocal_words(vocal_audio, model_size, detected_language, asr_backend)
        notes.append(f"보컬 인식 {device}")
    except (RuntimeError, OSError, ValueError) as exc:
        words = []
        notes.append(f"보컬 인식 실패: {exc}")
    activity = []
    if words:
        try:
            activity = detect_vocal_activity(vocal_audio, job / "cover_activity", duration)
        except (RuntimeError, OSError, wave.Error) as exc:
            notes.append(f"발성 구간 검사 생략: {exc}")
    captions = align_cover_vocal_anchors(
        baseline, words, duration, activity, preserve_reference_within=reference_tolerance,
        frozen_prefix=opening_plan.count if opening_plan else 0,
    )
    if not any(cue.timing_source == "vocal" for cue in captions):
        try:
            checked, note = _align_cover_without_reference(
                alignment_blocks, vocal_audio, job, duration, model_size, detected_language, fill_unplaced and not overrides,
            )
        except (gr.Error, RuntimeError, OSError, ValueError) as exc:
            raise gr.Error("공연 보컬의 가사 시각을 확인하지 못했습니다. 영상과 맞는 원곡 버전을 확인하세요.") from exc
        if not checked:
            raise gr.Error("공연 보컬의 가사 시각을 확인하지 못했습니다. 영상과 맞는 원곡 버전을 확인하세요.")
        return checked, " / ".join([note, *notes])
    if opening_plan is not None:
        opening_blocks = alignment_blocks[:opening_plan.count]
        try:
            checked, report, device = _estimate_untimed_alignment(
                opening_blocks, vocal_audio, job, duration, model_size, detected_language,
                opening_windows=opening_plan.windows,
            )
            captions, count = _apply_cover_opening(reference_captions, captions, opening_plan, checked, report)
            if count:
                notes.append(f"초반 보컬 두 구간 확인 {count}/{opening_plan.count}줄 ({device.upper()})")
            else:
                notes.append("초반 보컬 시각이 확인되지 않아 자동 보정을 적용하지 않음")
        except (gr.Error, RuntimeError, OSError, ValueError) as exc:
            captions, _ = _apply_cover_opening(reference_captions, captions, opening_plan, [], [])
            notes.append(f"초반 보컬 재검증 실패: {exc}")
    unverified = [cue for cue in captions if cue.timing_source == "reference"]
    if unverified:
        captions = [cue for cue in captions if cue.timing_source != "reference"]
        if fill_unplaced and not overrides:
            captions = _fill_unplaced_cover_captions(baseline, captions, duration, vocal_regions=_separated_vocal_regions(vocal_audio))
        else:
            review = [
                {"lyric_index": cue.lyric_index, "text": cue.text, "start": None, "end": None,
                 "review_reason": "원곡 시각을 공연에서 확인하지 못함"}
                for cue in unverified
            ]
            (job / "unplaced_reference_lyrics.json").write_text(json.dumps(review, ensure_ascii=False), encoding="utf-8")
    validate_caption_sequence(captions, len(captions))
    direct = sum(caption.timing_source in ("vocal", "opening-vocal") for caption in captions)
    interpolated = sum(caption.timing_source == "interpolated" for caption in captions)
    notes.insert(0, f"보컬 기준점 {direct}/{len(baseline)} · 구간 보간 {interpolated} · 미확인 {len(unverified)}")
    return captions, " / ".join(notes)


def make_job_dir(video_path: str, artist: str, song_title: str) -> Path:
    seed = f"{video_path}|{artist}|{song_title}|{time.time()}".encode("utf-8")
    job = JOBS / hashlib.sha1(seed).hexdigest()[:12]
    job.mkdir(parents=True, exist_ok=True)
    return job


def resolve_uploaded_path(value: object) -> Path | None:
    if value is None:
        return None
    if isinstance(value, str):
        return Path(value)
    if isinstance(value, dict):
        for key in ("path", "name"):
            path_value = value.get(key)
            if path_value:
                return Path(str(path_value))
    return Path(str(value))


def create_subtitles(
    video_file: object,
    reference_file: object,
    reference_youtube_url: str | None,
    artist: str | None,
    song_title: str | None,
    lyrics: str | None,
    lyric_grouping: str,
    sync_source: str,
    alignment_mode: str,
    global_offset: float,
    timing_anchors: str | None,
    use_lrclib: bool,
    auto_fit_vocal_span: bool,
    auto_fit_mode: str,
    font: str | None,
    font_size: int,
    position: str,
    margin_v: int,
    primary_color: str | None,
    outline_color: str | None,
    outline: float,
    shadow: float,
    model_size: str,
    language: str,
    separate_first: bool,
    burn_video: bool,
    asr_backend: str = "faster-whisper",
    position_x: float = 50,
    position_y: float = 90,
    position_anchor: str = "2",
    pre_roll: float = 0.0,
    shadow_blur: float = 0.0,
    fade_ms: int = 0,
    fade_gap: float = 1.0,
    overlay_config: dict | None = None,
    shadow_style: str = "Drop shadow",
    shadow_color: str = "#000000",
    trim_song: bool = False,
    *,
    prompt_reference_choice: bool = False,
) -> tuple[str | None, str | None, str | None, str, str]:
    try:
        return _create_subtitles_impl(
            video_file,
            reference_file,
            (reference_youtube_url or "").strip(),
            (artist or "").strip(),
            (song_title or "").strip(),
            lyrics or "",
            lyric_grouping,
            sync_source,
            alignment_mode,
            global_offset,
            timing_anchors or "",
            use_lrclib,
            auto_fit_vocal_span,
            auto_fit_mode,
            font or "",
            font_size,
            position,
            margin_v,
            primary_color or "#FFFFFF",
            outline_color or "#000000",
            outline,
            shadow,
            model_size,
            language,
            separate_first,
            burn_video,
            asr_backend,
            position_x,
            position_y,
            position_anchor,
            pre_roll,
            shadow_blur,
            fade_ms,
            fade_gap,
            overlay_config,
            shadow_style,
            shadow_color,
            trim_song,
        )
    except ReferenceChoiceRequired as exc:
        if prompt_reference_choice:
            raise
        choices = " / ".join(f"{label}: {url}" for label, url in exc.choices)
        return None, None, None, f"{exc} {choices}", ""
    except gr.Error as exc:
        return None, None, None, f"오류: {exc}", ""
    except Exception as exc:
        return None, None, None, f"오류: {exc}", ""


def _create_subtitles_impl(
    video_file: object,
    reference_file: object,
    reference_youtube_url: str,
    artist: str,
    song_title: str,
    lyrics: str,
    lyric_grouping: str,
    sync_source: str,
    alignment_mode: str,
    global_offset: float,
    timing_anchors: str,
    use_lrclib: bool,
    auto_fit_vocal_span: bool,
    auto_fit_mode: str,
    font: str,
    font_size: int,
    position: str,
    margin_v: int,
    primary_color: str,
    outline_color: str,
    outline: float,
    shadow: float,
    model_size: str,
    language: str,
    separate_first: bool,
    burn_video: bool,
    asr_backend: str = "faster-whisper",
    position_x: float = 50,
    position_y: float = 90,
    position_anchor: str = "2",
    pre_roll: float = 0.0,
    shadow_blur: float = 0.0,
    fade_ms: int = 0,
    fade_gap: float = 1.0,
    overlay_config: dict | None = None,
    shadow_style: str = "Drop shadow",
    shadow_color: str = "#000000",
    trim_song: bool = False,
) -> tuple[str, str | None, str | None, str, str]:
    video = resolve_uploaded_path(video_file)
    if video is None:
        raise gr.Error("영상 파일을 업로드하세요.")
    if not lyrics.strip() and (alignment_mode != COVER_MODE or not use_lrclib):
        raise gr.Error("가사를 붙여넣으세요.")

    duration = ffprobe_duration(video)
    job = make_job_dir(str(video), artist, song_title)
    base = safe_slug(f"{artist}_{song_title}") if artist or song_title else "band_lyrics"

    ass_path = job / f"{base}.ass"
    srt_path = job / f"{base}.srt"
    mp4_path = job / f"{base}_subtitled.mp4"
    meta_path = job / "alignment.json"

    lrc_lines = parse_lrc(lyrics, duration)
    if alignment_mode == COVER_MODE:
        captions, status = make_cover_captions(
            video, reference_file, reference_youtube_url, artist, song_title, lyrics,
            lyric_grouping, sync_source, use_lrclib, model_size, language, separate_first,
            duration, job, asr_backend, fill_unplaced=True,
        )
        captions = apply_global_offset(captions, float(global_offset), duration)
        validate_caption_sequence(captions, len(captions))
    elif lrc_lines is not None:
        captions = lrc_lines
        status = f"LRC 타임스탬프 {len(captions)}줄을 사용했습니다."
    else:
        deduplicated_lyrics, duplicate_removed = remove_duplicate_full_lyrics(lyrics)
        lyric_blocks = split_lyric_blocks(deduplicated_lyrics, lyric_grouping, sync_source)
        audio = job / "audio.wav"
        extract_audio(video, audio)
        align_audio = audio
        if separate_first and alignment_mode not in ("Reference audio DTW", "LRCLIB synced lyrics", "Manual anchors", "Even spacing"):
            align_audio = separate_vocals(audio, job)
        segments: list[WhisperSegment] = []
        lrc_status = ""
        if alignment_mode == "Reference audio DTW":
            (
                reference_audio,
                reference_note,
                reference_artist,
                reference_title,
            ) = prepare_reference_audio(
                reference_file,
                reference_youtube_url,
                artist,
                song_title,
                job,
            )
            reference_duration = ffprobe_duration(reference_audio)
            lrc_text, lrc_status = fetch_lrclib_synced_lyrics(
                reference_artist,
                reference_title,
                reference_duration,
                len(lyric_blocks),
            )
            if not lrc_text and (
                _metadata_similarity(artist, reference_artist) < 0.98
                or _metadata_similarity(song_title, reference_title) < 0.98
            ):
                lrc_text, lrc_status = fetch_lrclib_synced_lyrics(
                    artist,
                    song_title,
                    reference_duration,
                    len(lyric_blocks),
                )
            elif lrc_text and (
                _metadata_similarity(artist, reference_artist) < 0.98
                or _metadata_similarity(song_title, reference_title) < 0.98
            ):
                lrc_status = (
                    f'YouTube metadata "{reference_artist} - {reference_title}" / '
                    f"{lrc_status}"
                )
            reference_captions, avg_score, lrc_count = verified_lrclib_timing(
                lyric_blocks, lrc_text, reference_duration,
            )
            if lrc_text and not reference_captions:
                lrc_status += f" / LRCLIB 가사 불일치로 제외 (일치도 {avg_score:.2f})"
            if not reference_captions:
                (
                    reference_captions,
                    segments,
                    avg_score,
                    reference_alignment_status,
                ) = align_blocks_to_reference_without_lrc(
                    lyric_blocks,
                    reference_audio,
                    job,
                    reference_duration,
                    model_size,
                    language,
                    separate_first,
                )
                lrc_count = 0
                lrc_status = (
                    f"{lrc_status} / LRCLIB 미검색으로 공식 음원 자동 강제정렬: "
                    f"{reference_alignment_status}"
                )
            performance_alignment_audio = job / "performance_22050.wav"
            extract_alignment_audio(video, performance_alignment_audio)
            captions, dtw_status = warp_captions_with_dtw(
                reference_captions,
                reference_audio,
                performance_alignment_audio,
                job,
                duration,
            )
            vocal_refinement_status = ""
            if separate_first:
                performance_vocals = separate_vocals(
                    audio,
                    job / "performance_vocal_refinement",
                )
                captions, vocal_refinement_status = refine_captions_with_performance_vocals(
                    captions,
                    lyric_blocks,
                    performance_vocals,
                    job / "vocal_refinement",
                    duration,
                    language,
                )
            mode_note = "Reference audio DTW"
            lrc_status = f"{lrc_status} / {reference_note} / {dtw_status}"
            if vocal_refinement_status:
                lrc_status = f"{lrc_status} / {vocal_refinement_status}"
        elif alignment_mode == "LRCLIB synced lyrics" or use_lrclib:
            lrc_text, lrc_status = fetch_lrclib_synced_lyrics(artist, song_title, duration, len(lyric_blocks))
            if lrc_text:
                captions, avg_score, lrc_count = align_blocks_to_lrc(lyric_blocks, lrc_text, duration)
                mode_note = "LRCLIB synced lyrics"
                if auto_fit_vocal_span:
                    fit_audio = align_audio
                    if separate_first:
                        fit_audio = separate_vocals(audio, job)
                    captions, fit_status = auto_fit_captions_to_vocal_span(captions, fit_audio, job, duration, auto_fit_mode)
                    lrc_status = f"{lrc_status} / {fit_status}"
            elif alignment_mode == "LRCLIB synced lyrics":
                if separate_first:
                    align_audio = separate_vocals(audio, job)
                captions = align_blocks_by_activity(lyric_blocks, align_audio, job, duration)
                mode_note = "Vocal activity sequential fallback"
                avg_score = sum(c.score for c in captions) / max(1, len(captions))
                lrc_count = 0
                lrc_status = f"{lrc_status} / LRCLIB 실패로 보컬 activity 기반 자동 싱크로 대체했습니다."
            else:
                captions = []
                avg_score = 0.0
                lrc_count = 0
        if (alignment_mode == "Whisper fuzzy match") and not (use_lrclib and lrc_status.startswith("LRCLIB synced lyrics found")):
            segments = transcribe(align_audio, model_size, language)
            captions = align_blocks_to_segments(lyric_blocks, segments, duration)
            mode_note = "Whisper fuzzy match"
            lrc_count = 0
        elif alignment_mode == "Even spacing":
            captions = distribute_blocks(lyric_blocks, duration)
            mode_note = "Even spacing"
            avg_score = sum(c.score for c in captions) / max(1, len(captions))
            lrc_count = 0
        elif alignment_mode == "Manual anchors":
            captions = align_blocks_by_anchors(lyric_blocks, timing_anchors, duration)
            mode_note = "Manual anchors"
            avg_score = sum(c.score for c in captions) / max(1, len(captions))
            lrc_count = 0
        elif alignment_mode == "Vocal activity sequential" and not (use_lrclib and lrc_status.startswith("LRCLIB synced lyrics found")):
            if separate_first:
                align_audio = separate_vocals(audio, job)
            captions = align_blocks_by_activity(lyric_blocks, align_audio, job, duration)
            mode_note = "Vocal activity sequential"
            avg_score = sum(c.score for c in captions) / max(1, len(captions))
            lrc_count = 0
        captions = apply_global_offset(captions, float(global_offset), duration)
        if alignment_mode == "Reference audio DTW":
            validate_caption_sequence(captions, len(lyric_blocks))
        warning = ""
        if alignment_mode == "Whisper fuzzy match" and (len(segments) < 3 or avg_score < 0.12):
            warning = " / 경고: Whisper 매칭 품질이 낮습니다. 일본어 곡이면 Language=ja, Sync text line=Line 1을 쓰거나 Vocal activity sequential을 권장합니다."
        duplicate_note = " / 전체 가사 중복 붙여넣기 1회 자동 제거" if duplicate_removed else ""
        status = f"{mode_note}: 입력 {len(lyric_blocks)}블록을 자막 {len(captions)}개로 모두 보존했습니다. LRC {lrc_count}줄, 평균 매칭 점수 {avg_score:.2f}. {lrc_status}{warning}{duplicate_note}"
        meta_path.write_text(
            json.dumps(
                {
                    "artist": artist,
                    "song_title": song_title,
                    "duration": duration,
                    "alignment_mode": alignment_mode,
                    "language": language,
                    "sync_source": sync_source,
                    "global_offset": global_offset,
                    "duplicate_full_lyrics_removed": duplicate_removed,
                    "input_block_count": len(lyric_blocks),
                    "caption_count": len(captions),
                    "lrc_status": lrc_status,
                    "segments": [seg.__dict__ for seg in segments],
                    "captions": [caption.__dict__ for caption in captions],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    review_captions = alignment_mode == COVER_MODE or lrc_lines is not None
    captions = apply_subtitle_preroll(captions, float(pre_roll))

    render_video = video
    trim_note = ""
    trim_info = None
    song_start = 0.0
    if trim_song or overlay_config is not None:
        try:
            song_start = _performance_song_start(video, job, duration)
        except (OSError, RuntimeError, ValueError):
            pass
    if trim_song:
        trim_note = "곡 앞뒤 자르기 생략"
        trimmed_video = job / f"{base}_trimmed.mp4"
        try:
            first_caption = min((caption.start for caption in captions), default=duration)
            start = min(max(0.0, song_start - SONG_TRIM_BEFORE), first_caption)
            needs_trim = start >= 0.04 and duration - start >= 1.0
            if needs_trim:
                _trim_video(video, trimmed_video, start, duration)
        except (OSError, RuntimeError, ValueError):
            trim_note += " (자르기 오류로 원본 길이 사용)"
        else:
            if needs_trim:
                render_video = trimmed_video
                trim_info = {
                    "start": start, "end": duration, "source_duration": duration,
                    "filename": render_video.name,
                }
                trim_note = f"곡 앞 {start:.1f}초 제거"
                duration -= start
                song_start -= start
                captions = [
                    replace(caption, start=caption.start - start, end=caption.end - start)
                    for caption in captions
                ]

    if review_captions:
        unplaced_review_file = job / "unplaced_reference_lyrics.json"
        unplaced_review = json.loads(unplaced_review_file.read_text(encoding="utf-8")) if unplaced_review_file.is_file() else []
        placed_indices = {caption.lyric_index for caption in captions}
        unplaced_review = [row for row in unplaced_review if row.get("lyric_index") not in placed_indices]
        if unplaced_review_file.is_file() or (job / "original-draft.lrc").is_file():
            _write_reference_review_csv(job / "timing-review.csv", captions, unplaced_review)
        meta_path.write_text(
            json.dumps(
                {
                    "artist": artist,
                    "song_title": song_title,
                    "duration": duration,
                    "alignment_mode": alignment_mode,
                    "language": language,
                    "lrc_status": status,
                    "captions": [caption.__dict__ for caption in captions],
                    "unplaced_review": unplaced_review,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    title_start = max(0.0, song_start - TITLE_LEAD_IN)
    ass_style = dict(
        title=f"{artist} - {song_title}".strip(" -"),
        font=(font or "").strip() or "Malgun Gothic",
        font_size=int(font_size),
        position=position,
        primary_color=primary_color,
        outline_color=outline_color,
        outline=float(outline),
        shadow=float(shadow),
        margin_v=int(margin_v),
        x_percent=position_x,
        y_percent=position_y,
        anchor=position_anchor,
        frame_aspect=subtitle_frame_aspect(video),
        shadow_blur=float(shadow_blur),
        fade_ms=int(fade_ms),
        fade_gap=float(fade_gap),
        overlay_config=_resolve_overlay_config(overlay_config, artist=artist, song_title=song_title),
        video_duration=duration,
        shadow_style=shadow_style,
        shadow_color=shadow_color,
        overlay_start=title_start,
        language=language,
    )
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    metadata.update(title_start=title_start, song_start=song_start, ass_style=ass_style, duration=duration,
                    captions=[caption.__dict__ for caption in captions])
    if trim_song:
        metadata.update(song_trim=trim_info, song_trim_note=trim_note)
        status += f" / {trim_note}"
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    write_ass(captions, ass_path, **ass_style)
    write_srt(captions, srt_path)

    video_output = str(render_video) if trim_info is not None else None
    if burn_video:
        encoder_note = burn_subtitles(render_video, ass_path, mp4_path)
        status += f" / video encoder: {encoder_note}"
        video_output = str(mp4_path)

    preview = "\n".join(
        f"{srt_time(c.start)} --> {srt_time(c.end)}  {c.text}"
        for c in captions[:12]
    )
    if len(captions) > 12:
        preview += f"\n... {len(captions) - 12} more lines"

    return str(ass_path), str(srt_path), video_output, status, preview


STUDIO_CSS = """
.gradio-container {
  --studio-blush: #f9ebe6; --studio-paper: #fff8f4; --studio-ink: #171921;
  --studio-line: #e9dad4; --studio-brand: #aa3a32; --studio-video: #22252e;
  max-width: min(1480px, 95vw) !important; width: min(1480px, 95vw) !important;
  margin: 0 auto !important; padding: 12px 20px 16px !important;
}
.gradio-container .contain, .studio-mode-tabs { width: 100% !important; max-width: 100% !important; }
.dark .gradio-container, .gradio-container.dark {
  --studio-blush: #2b2325; --studio-paper: #231e21; --studio-ink: #af392e;
  --studio-line: #3c3438; --studio-brand: #ff9f93; --studio-video: #14171f;
}
.studio-header {
  display: flex; align-items: center; justify-content: space-between; gap: 16px;
  padding: 6px 0 10px; border-bottom: 1px solid var(--studio-line); margin-bottom: 8px;
}
.studio-header-left { display: flex; align-items: center; gap: 12px; }
.studio-brand-mark {
  display: grid; place-items: center; flex: 0 0 36px; height: 36px;
  border-radius: 8px; background: #171921; color: #fff; border: 1px solid var(--studio-line);
  font: 700 18px/1 var(--font);
}
.studio-header h1 { margin: 1px 0 0; font-size: 21px; line-height: 1.2; letter-spacing: 0; }
.studio-header .studio-brand { color: var(--studio-brand); margin: 0; font-size: 11px; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase; }
.studio-header-note { font-size: 13px; color: var(--body-text-color-subdued); margin: 0; }
.studio-mode-tabs > .tab-nav {
  display: inline-flex !important; gap: 6px !important; padding: 4px !important;
  border: 1px solid var(--studio-line) !important; border-radius: 10px !important;
  background: var(--studio-paper) !important; margin-bottom: 8px !important;
}
.studio-mode-tabs > .tab-nav button {
  min-height: 32px !important; padding: 5px 16px !important; border: 0 !important;
  border-radius: 7px !important; font-size: 13px !important; font-weight: 650 !important;
}
.studio-mode-tabs > .tab-nav button.selected,
.studio-mode-tabs > .tab-nav button[aria-selected="true"] { background: var(--studio-ink) !important; color: #fff !important; }
.studio-mode-tabs > .tabitem { padding: 8px 0 0 !important; border: 0 !important; width: 100% !important; }
.studio-layout {
  display: grid !important; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) !important;
  gap: 20px !important; align-items: stretch !important; width: 100% !important; margin: 0 !important;
}
.studio-layout > .studio-settings, .studio-layout > .studio-result { gap: 10px; min-width: 0 !important; }
.studio-settings, .studio-result {
  background: transparent !important; border: 1px solid var(--studio-line) !important;
  border-radius: 12px !important; padding: 14px 16px !important;
}
.studio-heading h2 { font-size: 15.5px; margin: 0 0 2px; letter-spacing: 0; }

#studio-input-video {
  background: var(--studio-paper); border: 1px dashed var(--studio-line);
  border-radius: 8px; overflow: visible !important;
}
.studio-song-fields { align-items: flex-end !important; }
.studio-song-fields > :not(#studio-song-search) { min-width: 0 !important; }
#studio-song-search {
  flex: 0 0 auto !important;
  min-width: 64px !important;
  min-height: 38px;
  white-space: nowrap !important;
  word-break: keep-all !important;
}
.studio-tabs { border: 0 !important; }
.studio-tabs > .tab-nav {
  display: grid !important; grid-template-columns: repeat(4, minmax(0, 1fr)) !important; gap: 4px !important;
  padding: 4px !important; border: 1px solid var(--studio-line) !important; border-radius: 8px !important;
  background: var(--studio-blush) !important;
}
.studio-tabs > .tab-nav button {
  justify-content: center; min-width: 0; min-height: 32px !important; padding: 5px 6px !important;
  border: 0 !important; border-radius: 6px !important; color: var(--body-text-color);
  font-size: 13px !important; font-weight: 650; white-space: nowrap;
}
.studio-tabs > .tab-nav button.selected,
.studio-tabs > .tab-nav button[aria-selected="true"] { background: var(--studio-ink) !important; color: #fff !important; }
.studio-tabs > .tabitem { padding: 10px 0 0 !important; border: 0 !important; }

.studio-actions { display: flex !important; align-items: center !important; gap: 10px !important; flex-wrap: nowrap !important; }
.studio-actions > * { min-width: 0 !important; }
.studio-actions label, .studio-actions span { white-space: nowrap !important; }
.studio-downloads > * { min-width: 0 !important; }
#studio-generate { flex: 1 1 auto !important; min-height: 40px; white-space: nowrap !important; }
#studio-stop { flex: 0 0 auto !important; min-width: 84px !important; min-height: 40px; white-space: nowrap !important; }
#studio-preview { aspect-ratio: 16 / 9; max-height: 290px; min-height: 0; background: var(--studio-video); border-radius: 8px; overflow: hidden; }
#studio-preview video { aspect-ratio: 16 / 9; max-height: 290px; object-fit: contain; }
#studio-preview svg { color: #acb0bc; }
#studio-status textarea { font-size: 13px; line-height: 1.4; }
.studio-downloads {
  display: flex !important; flex-wrap: wrap !important; gap: 8px !important;
}
.studio-downloads > * { flex: 1 1 0 !important; min-width: 84px !important; }
.studio-review-head {
  display: flex !important; flex-direction: row !important; justify-content: space-between !important;
  align-items: center !important; padding-top: 8px; border-top: 1px solid var(--studio-line); gap: 12px;
}
.studio-review-head .studio-heading { flex: 1 1 auto; }
.studio-review-head fieldset { flex: 0 0 auto; }
#studio-timeline table { table-layout: fixed; font-size: 13px; }
#studio-timeline td { white-space: pre-wrap; overflow-wrap: anywhere; padding: 5px 8px !important; }
#studio-style-preview {
  border-radius: 8px; overflow: hidden; background: var(--studio-video);
}
@media (max-width: 900px) {
  .gradio-container { padding: 10px 12px 16px !important; }
  .studio-layout { grid-template-columns: minmax(0, 1fr) !important; gap: 14px !important; }
  .studio-layout > div { flex-basis: auto !important; width: 100%; }
}
"""


def studio_launch_options() -> dict:
    coral = gr.themes.Color(
        "#fff8f4", "#ffebe5", "#ffd5cb", "#ffb5a7", "#f98273",
        "#ef6351", "#d44c3e", "#af392e", "#913127", "#752920", "#431713",
        name="andante",
    )
    theme = gr.themes.Base(primary_hue=coral, neutral_hue="gray", radius_size="sm").set(
        body_background_fill="#f6f4f3",
        background_fill_primary="#ffffff",
        background_fill_secondary="#fff8f4",
        block_background_fill="#ffffff",
        border_color_primary="#e9dad4",
        body_text_color="#171921",
        body_text_color_subdued="#525661",
        button_primary_background_fill="#af392e",
        button_primary_background_fill_hover="#913127",
        button_primary_text_color="#ffffff",
        button_primary_background_fill_dark="#d44c3e",
        button_primary_background_fill_hover_dark="#af392e",
        button_primary_text_color_dark="#ffffff",
    )
    revision = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    css = f"{STUDIO_CSS}\n/* band-lyric-sync-revision:{revision} */"
    return {"css": css, "theme": theme}


def reapply_subtitle_style(
    last_job: dict | None,
    captions_data: list[dict] | None,
    font: str | None,
    font_size: float,
    position: str,
    margin_v: float,
    primary_color: str | None,
    outline_color: str | None,
    outline: float,
    shadow: float,
    position_x: float,
    position_y: float,
    position_anchor: str,
    shadow_blur: float,
    fade_ms: float,
    fade_gap: float,
    shadow_style: str,
    shadow_color: str | None,
    burn_mp4: bool,
    *overlay_args,
):
    if not last_job or not last_job.get("ass_path") or not last_job.get("video_path"):
        return (
            gr.skip(), gr.skip(), gr.skip(), gr.skip(),
            gr.update(value="먼저 '단일 영상' 탭에서 자막을 생성하세요.", visible=True),
        )
    placed = [row for row in (captions_data or []) if row.get("start") is not None and row.get("end") is not None]
    if not placed:
        return (
            gr.skip(), gr.skip(), gr.skip(), gr.skip(),
            gr.update(value="재적용할 자막 데이터가 없습니다.", visible=True),
        )
    placed.sort(key=lambda row: float(row["start"]))
    cues = [
        CaptionLine(
            start=float(row["start"]),
            end=float(row["end"]),
            text=str(row.get("text") or ""),
            score=float(row.get("score") or 0.0),
            sync_text=str(row.get("sync_text") or ""),
            timing_source=str(row.get("timing_source") or ""),
            review_reason=str(row.get("review_reason") or ""),
            lyric_index=int(row.get("lyric_index") or idx),
        )
        for idx, row in enumerate(placed, 1)
    ]
    ass_path = Path(last_job["ass_path"])
    mp4_path = Path(last_job["mp4_path"])
    video_path = Path(last_job["video_path"])
    artist = str(last_job.get("artist") or "")
    song_title = str(last_job.get("song_title") or "")
    duration = float(last_job.get("duration") or 0.0)
    frame_aspect = float(last_job.get("frame_aspect") or DEFAULT_FRAME_ASPECT)
    overlay_cfg = _build_overlay_config(*overlay_args) if len(overlay_args) in (20, 22) else None
    ass_style = dict(
        title=f"{artist} - {song_title}".strip(" -"),
        font=(font or "").strip() or "Malgun Gothic",
        font_size=int(font_size),
        position=position,
        primary_color=primary_color or "#FFFFFF",
        outline_color=outline_color or "#000000",
        outline=float(outline),
        shadow=float(shadow),
        margin_v=int(margin_v),
        x_percent=float(position_x),
        y_percent=float(position_y),
        anchor=str(position_anchor),
        frame_aspect=frame_aspect,
        shadow_blur=float(shadow_blur),
        fade_ms=int(fade_ms),
        fade_gap=float(fade_gap),
        overlay_config=_resolve_overlay_config(overlay_cfg, artist=artist, song_title=song_title),
        video_duration=duration,
        shadow_style=shadow_style,
        shadow_color=shadow_color or "#000000",
        overlay_start=float(last_job.get("title_start") or 0.0),
        language=last_job.get("language") or "auto",
    )
    write_ass(cues, ass_path, **ass_style)
    metadata_path = ass_path.with_name("alignment.json")
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["ass_style"] = ass_style
        _atomic_json(metadata_path, metadata)
    if burn_mp4 and video_path.is_file():
        encoder_note = burn_subtitles(video_path, ass_path, mp4_path)
        if metadata_path.is_file():
            metadata["mp4_timing_current"] = True
            _atomic_json(metadata_path, metadata)
        msg = f"스타일 재적용 완료 ({encoder_note}) · MP4/ASS 업데이트됨"
        return (
            gr.update(value=str(ass_path), interactive=True),
            gr.update(value=str(mp4_path), interactive=True),
            str(mp4_path),
            msg,
            gr.update(value=msg, visible=True),
        )
    msg = "스타일 재적용 완료 · ASS 파일 업데이트됨"
    return (
        gr.update(value=str(ass_path), interactive=True),
        gr.skip(),
        gr.skip(),
        msg,
        gr.update(value=msg, visible=True),
    )


def subtitle_style_preview(
    video_file: object,
    lyrics: str,
    lyric_grouping: str,
    sync_source: str,
    font: str,
    size: int,
    position: str,
    margin: int,
    primary: str,
    border: str,
    outline: float,
    shadow: float,
    x_percent: float,
    y_percent: float,
    anchor: str,
    shadow_blur: float,
    shadow_style: str,
    shadow_color: str,
    artist: str,
    song_title: str,
    language: str,
    *overlay_args,
):
    from PIL import Image

    lyrics = lyrics or ""
    timed = parse_cover_lrc(lyrics, sync_source)
    blocks = timed or split_lyric_blocks(lyrics, lyric_grouping, sync_source)
    sample = blocks[0].text if blocks else "공연 가사 자막"
    preview_language = "ja" if _SUBTITLE_KANA.search(lyrics) else language
    overlay = _resolve_overlay_config(
        _build_overlay_config(*overlay_args) if overlay_args else None,
        artist=artist or "", song_title=song_title or "",
    )
    if overlay:
        # The sample shows the text fully visible, even when the export fades it in.
        overlay = {**overlay, "duration_sec": 0, "fade_ms": 0}
    video = resolve_uploaded_path(video_file)
    try:
        with tempfile.TemporaryDirectory(prefix="band-style-preview-") as directory:
            stage = Path(directory)
            background = stage / "background.png"
            if video is None:
                aspect = DEFAULT_FRAME_ASPECT
                Image.new("RGB", (1920, 1080), "#20292b").save(background)
            else:
                pixels, aspect = _style_preview_frame(video, video.stat().st_mtime_ns)
                background.write_bytes(pixels)
            ass_path = stage / "preview.ass"
            write_ass(
                [CaptionLine(0, 1, sample)], ass_path,
                title="스타일 미리보기", font=font, font_size=int(size),
                position=position, primary_color=primary or "#FFFFFF", outline_color=border or "#000000",
                outline=float(outline), shadow=float(shadow), margin_v=int(margin),
                x_percent=x_percent, y_percent=y_percent, anchor=anchor, frame_aspect=aspect,
                shadow_blur=float(shadow_blur), overlay_config=overlay, video_duration=1,
                shadow_style=shadow_style, shadow_color=shadow_color or "#000000", language=preview_language,
            )
            output = stage / "preview.png"
            run([
                "ffmpeg", "-nostdin", "-y", "-i", str(background), "-vf", _subtitle_filter(ass_path),
                "-frames:v", "1", str(output),
            ])
            with Image.open(output) as frame:
                return frame.copy()
    except (OSError, RuntimeError, ValueError) as exc:
        raise gr.Error("스타일 미리보기 프레임을 만들지 못했습니다.") from exc


def timeline_rows(captions: list[dict], filter_mode: str) -> list[list[str]]:
    labels = {
        "vocal": "보컬 기준점",
        "opening-vocal": "초반 보컬 교차 확인",
        "catalog-vocal": "공연 보컬 교차 확인",
        "context-vocal": "앞뒤 가사 확인 · 재탐색",
        "context-agreement": "검토 · 주변 가사와 교차 확인",
        "music-consensus": "검토 · 원곡 보컬 및 오디오 시간축",
        "vocal-region": "검토 · 공연 발성이 있는 시각으로 선택",
        "forced": "가사 원문 정렬",
        "interpolated": "검토 · 보간",
        "reference": "검토 · 참조",
        "original-draft": "원곡 초안 변환",
        "manual": "직접 수정",
        "": "기존 모드",
    }
    return [
        [str(caption.get("lyric_index") or index),
         *(srt_time(caption[key]) if caption[key] is not None else "" for key in ("start", "end")),
         caption["text"],
         f"검토 · {caption['review_reason']}" if caption.get("review_reason")
         else "검토 · 미배치" if caption.get("start") is None
         else "검토 · 낮은 일치도" if caption.get("score", 1.0) < 0.45 and caption.get("timing_source") != "manual"
         else labels.get(caption.get("timing_source", ""), "기존 모드")]
        for index, caption in enumerate(captions, 1)
        if filter_mode != "검토 필요" or caption.get("review_reason") or caption.get("start") is None
        or (caption.get("score", 1.0) < 0.45 and caption.get("timing_source") != "manual")
        or caption.get("timing_source") in ("reference", "interpolated", "context-agreement", "music-consensus", "vocal-region")
    ]


_active_subtitle_jobs: dict[str, Event] = {}
_subtitle_jobs_lock = Lock()


def _needs_vocal_timing_worker() -> bool:
    mode = sys.argv[1:2]
    return (
        os.name == "nt" and mode != ["--vocal-timing-worker"]
        and (mode == ["--subtitle-worker"] or Path(sys.executable).with_name("python311._pth").is_file())
    )


def _run_vocal_timing_worker(operation: str, arguments: dict) -> dict:
    # Initialize CTranslate2 before Gradio and PyTorch load their native libraries.
    with tempfile.TemporaryDirectory(prefix="band-vocal-timing-") as directory:
        request = Path(directory) / "request.json"
        result = Path(directory) / "result.json"
        request.write_text(json.dumps({"op": operation, "arguments": arguments}), encoding="utf-8")
        python = Path(sys.executable).with_name("python.exe")
        run([str(python), str(Path(__file__).resolve()), "--vocal-timing-worker", str(request), str(result)])
        payload = json.loads(result.read_text(encoding="utf-8"))
        if "error" in payload:
            if operation == "estimate":
                raise gr.Error(payload["error"])
            raise RuntimeError(payload["error"])
        return payload


def _run_vocal_timing_operation(request: dict) -> dict:
    if _vocal_worker_startup_error is not None:
        return {"error": _vocal_worker_startup_error}
    args = request["arguments"]
    try:
        args["audio"] = Path(args["audio"])
        if request["op"] == "estimate":
            args["job"] = Path(args["job"])
            args["blocks"] = [LyricBlock(**row) for row in args["blocks"]]
            captions, diagnostics, device = _estimate_untimed_alignment(**args)
            return {"captions": [row.__dict__ for row in captions], "diagnostics": diagnostics, "device": device}
        if request["op"] == "recognize":
            words, device = transcribe_vocal_words(**args)
            return {"words": [row.__dict__ for row in words], "device": device}
        if request["op"] == "wordless":
            args["mix"] = Path(args["mix"])
            return _scan_wordless_performance(**args)
        raise ValueError("Unsupported vocal timing operation.")
    except (gr.Error, RuntimeError, OSError, ValueError) as exc:
        return {"error": getattr(exc, "message", None) or str(exc)}


def _terminate_subtitle_worker(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    try:
        if os.name == "nt":
            taskkill = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "taskkill.exe"
            subprocess.run(
                [str(taskkill), "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW, timeout=10,
            )
        else:
            os.killpg(process.pid, signal.SIGKILL)
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()


def _run_subtitle_worker(args: tuple, stopped: Event) -> list | dict | None:
    # A process boundary lets cancellation interrupt native GPU/CPU inference and FFmpeg.
    with tempfile.TemporaryDirectory(prefix="band-lyric-sync-") as directory:
        request_path = Path(directory) / "request.json"
        result_path = Path(directory) / "result.json"
        request_path.write_text(json.dumps(args), encoding="utf-8")
        if stopped.is_set():
            return None
        process_options = (
            {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt"
            else {"start_new_session": True}
        )
        python = Path(sys.executable)
        if python.name.lower() == "pythonw.exe":
            python = python.with_name("python.exe")
        with (Path(directory) / "worker.log").open("wb") as log:
            process = subprocess.Popen(
                [str(python), str(Path(__file__).resolve()), "--subtitle-worker",
                 str(request_path), str(result_path)],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                **process_options,
            )
            try:
                while process.poll() is None:
                    if stopped.wait(0.2):
                        return None
                if stopped.is_set():
                    return None
                if process.returncode != 0 or not result_path.is_file():
                    worker_log = Path(directory) / "worker.log"
                    tail = ""
                    if worker_log.is_file():
                        tail = worker_log.read_text(encoding="utf-8", errors="replace")[-4000:].strip()
                    detail = f"\n\n{tail}" if tail else ""
                    raise RuntimeError(f"자막 작업이 비정상 종료되었습니다 (코드 {process.returncode}).{detail}")
                return json.loads(result_path.read_text(encoding="utf-8"))
            finally:
                _terminate_subtitle_worker(process)


def stop_subtitle_job(request: gr.Request) -> None:
    with _subtitle_jobs_lock:
        stopped = _active_subtitle_jobs.get(request.session_hash)
        if stopped is not None:
            stopped.set()
    if stopped is None:
        gr.Info("중단할 작업이 없습니다.")
    else:
        gr.Info("작업을 중단하는 중입니다.")


def _studio_status_only(status: str, reference_choices=None) -> tuple:
    skip = gr.skip()
    choices = (
        gr.update(choices=reference_choices, value=None, visible=True)
        if reference_choices else skip
    )
    return (skip, skip, skip, skip, status, skip, skip, skip, skip, skip, skip, choices)


def _studio_result(ass, srt, mp4, status, source_video, exports=None, review_only=False):
    captions = []
    draft_files = [None, None]
    job_state = None
    display = mp4
    if ass:
        job = Path(ass).parent
        metadata = json.loads((job / "alignment.json").read_text(encoding="utf-8"))
        captions = _saved_captions(metadata)
        draft_files = [str(path) if path.is_file() else None for path in (
            job / "original-draft.lrc", job / "timing-review.csv",
        )]
        video_path = resolve_uploaded_path(source_video)
        trim_info = metadata.get("song_trim")
        render_video = job / trim_info["filename"] if trim_info else video_path
        if (review_only or not mp4) and render_video is not None and render_video.is_file():
            display = str(render_video)
        job_state = {
            "job_dir": str(job), "video_path": str(render_video) if render_video is not None else "",
            "ass_path": str(ass), "srt_path": str(srt) if srt else "",
            "mp4_path": str(job / f"{Path(ass).stem}_subtitled.mp4"), "exports": exports or {},
            "artist": metadata.get("artist", ""), "song_title": metadata.get("song_title", ""),
            "language": metadata.get("language", "auto"), "duration": float(metadata.get("duration") or 0.0),
            "title_start": max(0.0, float(metadata.get("song_start") or 0.0) - TITLE_LEAD_IN),
            "frame_aspect": (metadata.get("ass_style") or {}).get("frame_aspect", DEFAULT_FRAME_ASPECT),
        }
    filter_mode = "검토 필요" if review_only else "전체"
    downloads = [gr.update(value=path, interactive=bool(path)) for path in (ass, srt, mp4)]
    extras = [gr.update(value=path, interactive=bool(path), visible=bool(path)) for path in draft_files]
    return (*downloads, display, status, captions, filter_mode, timeline_rows(captions, filter_mode), *extras,
            job_state, gr.update(choices=[], value=None, visible=False))


def _saved_captions(metadata: dict) -> list[dict]:
    placed = [{**row, "lyric_index": row.get("lyric_index") or index}
              for index, row in enumerate(metadata["captions"], 1)]
    return sorted([*placed, *metadata.get("unplaced_review", [])], key=lambda row: row["lyric_index"])


def subtitle_worker_result(args: list) -> tuple | dict:
    try:
        return create_subtitles(*args, prompt_reference_choice=True)
    except ReferenceChoiceRequired as exc:
        return {"status": str(exc), "reference_choices": exc.choices}


def create_subtitles_for_studio(request: gr.Request, *args):
    with _subtitle_jobs_lock:
        if request.session_hash in _active_subtitle_jobs:
            return _studio_status_only("이미 자막 작업이 진행 중입니다.")
        stopped = _active_subtitle_jobs[request.session_hash] = Event()
    try:
        result = _run_subtitle_worker(args, stopped)
    except (OSError, RuntimeError, ValueError) as exc:
        return _studio_status_only(f"오류: {exc}")
    finally:
        with _subtitle_jobs_lock:
            del _active_subtitle_jobs[request.session_hash]
    if result is None or stopped.is_set():
        return _studio_status_only("자막 작업을 중단했습니다.")
    if isinstance(result, dict):
        return _studio_status_only(result["status"], [tuple(choice) for choice in result["reference_choices"]])
    ass, srt, mp4, status, _preview = result
    return _studio_result(ass, srt, mp4, status, args[0])


def create_subtitles_for_studio_with_overlay(request: gr.Request, *args):
    if not (args[5] or "").strip():
        return _studio_status_only("가사 탭에서 가사를 검색해 선택하거나 가사를 붙여넣은 뒤 자막을 생성하세요.")
    overlay_config = _build_overlay_config(*args[-22:])
    base = (*args[:34], overlay_config, *args[34:-22])
    return create_subtitles_for_studio(request, *base)


def _batch_rows(rows: list[list[str]] | object) -> list[list[str]]:
    values = rows.values.tolist() if hasattr(rows, "values") else list(rows or [])
    return [row for row in values if row and row[0]]


_batch_workspace_lock = Lock()


def _read_batch_workspace() -> dict:
    try:
        return json.loads((DATA_ROOT / "batch-workspace.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _write_batch_workspace(**changes) -> None:
    with _batch_workspace_lock:
        workspace = {**_read_batch_workspace(), **changes}
        _atomic_json(DATA_ROOT / "batch-workspace.json", workspace)


def _atomic_json(path: Path, data: dict) -> None:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        temporary_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _save_batch_workspace(rows, overrides, results) -> None:
    _write_batch_workspace(rows=[row[:4] for row in _batch_rows(rows)], overrides=overrides or {}, results=results or {})


def _save_batch_settings(*settings) -> None:
    _write_batch_workspace(settings=settings)


def _remember_workspace_tab(tab: str) -> None:
    _write_batch_workspace(tab=tab)


def _restore_batch_workspace(*defaults):
    workspace = _read_batch_workspace()
    rows = _batch_rows(workspace.get("rows", []))
    overrides = workspace.get("overrides", {})
    results = workspace.get("results", {})
    with _batch_jobs_lock:
        active = bool(_active_batch_jobs)
    for result in results.values():
        if not active and result.get("status") == "진행 중":
            result.update(status="중단", log=f"{result['log']} · 탭을 다시 열기 전에 중단됨")
    videos = [row[0] for row in rows if Path(row[0]).is_file()]
    settings = workspace.get("settings", [])
    restored_settings = [settings[index] if index < len(settings) else gr.skip() for index in range(len(defaults))]
    return (videos or None, _batch_review_table(rows, overrides, results), overrides, results,
            *_batch_result_display(rows, results), *restored_settings)


def _load_studio_workspace(*defaults):
    restored = _restore_batch_workspace(*defaults)
    tab = _read_batch_workspace().get("tab", "batch" if restored[1] else "single")
    return (*restored, gr.Tabs(selected=tab))


def _batch_metadata(artist, title, language) -> tuple[str, str, str]:
    language = (language or "").strip().lower()
    language = {"자동": "auto", "한국어": "ko", "영어": "en", "일본어": "ja"}.get(language, language)
    return (artist or "").strip(), (title or "").strip(), language if language in {"ko", "en", "ja"} else "auto"


def _batch_song_sources(source: dict, identity: tuple[str, str]) -> dict:
    query = source.get("source_query")
    if query is None or tuple(query) == identity:
        return source
    retained = {key: value for key, value in source.items()
                if key not in {"source_query", "source_status", "lyric_candidates", "reference_candidates"}}
    if any(candidate["text"] == source.get("lyrics") for candidate in source.get("lyric_candidates", [])):
        retained.pop("lyrics", None)
    if any(url == source.get("reference_url") for _, url in source.get("reference_candidates", [])):
        retained.pop("reference_url", None)
    return retained


def _batch_source_editor(override: dict) -> tuple:
    candidates = override.get("lyric_candidates", [])
    references = override.get("reference_candidates", [])
    lyrics = override.get("lyrics", "")
    reference_url = override.get("reference_url", "")
    choice = next((str(i) for i, candidate in enumerate(candidates) if candidate["text"] == lyrics), None)
    return (
        lyrics, reference_url,
        gr.update(choices=[(candidate["label"], str(i)) for i, candidate in enumerate(candidates)], value=choice),
        gr.update(choices=references, value=reference_url if any(url == reference_url for _, url in references) else None),
        override.get("source_status", "검색하거나 가사와 원곡 URL을 직접 입력하세요."),
    )


def _batch_review_table(rows, overrides: dict | None, results: dict | None) -> list[list[str]]:
    table = []
    for row in _batch_rows(rows):
        path = row[0]
        source = _batch_song_sources((overrides or {}).get(path, {}), tuple(row[1:3]))
        lyrics, url = source.get("lyrics"), source.get("reference_url")
        lyric_label = next((item["label"] for item in source.get("lyric_candidates", []) if item["text"] == lyrics), "직접 입력")
        reference_label = next((label for label, value in source.get("reference_candidates", []) if value == url), url)
        empty_label = "후보 미적용 · 자동 시도" if "source_status" in source else "미검색 · 자동 시도"
        table.append([*row[:4], lyric_label if lyrics else empty_label, reference_label if url else empty_label,
                      (results or {}).get(path, {}).get("status", "대기")])
    return table


def _batch_edit_table(rows, overrides, results, selected, *, persist=False):
    table = [[row[0], *_batch_metadata(*row[1:4])] for row in _batch_rows(rows)]
    overrides = overrides or {}
    if persist:
        _save_batch_workspace(table, overrides, results)
    review = _batch_review_table(table, overrides, results)
    if review == rows:
        return (gr.skip(),) * 6
    editor = (gr.skip(),) * 5
    if 0 <= selected < len(table):
        path, artist, title, _ = table[selected]
        previous = overrides.get(path, {})
        current = _batch_song_sources(previous, (artist, title))
        if current is not previous:
            editor = _batch_source_editor(current)
    return (review, *editor)


def _batch_review_sources(rows, overrides, results, selected, progress=gr.Progress(), *, selected_only=False, persist=False):
    table = _batch_rows(rows)
    if selected_only:
        table = table[selected:selected + 1] if 0 <= selected < len(table) else []
    if not table:
        return gr.skip(), gr.skip()
    updated = dict(overrides or {})
    searched = {}
    with ThreadPoolExecutor(max_workers=2) as workers:
        for index, (path, artist, title, *_) in enumerate(table, 1):
            progress((index - 1, len(table)), desc=f"가사·원곡 검색 [{index}/{len(table)}] {title}")
            identity = (artist, title)
            source = _batch_song_sources(updated.get(path, {}), identity)
            if not artist or not title:
                updated[path] = {**source, "source_query": identity, "source_status": "아티스트와 곡 제목을 입력한 후 검색하세요."}
                continue
            key = (artist.casefold(), title.casefold())
            if key not in searched:
                lyrics_future = workers.submit(search_studio_lyrics, artist, title)
                reference_future = workers.submit(search_studio_references, artist, title)
                try:
                    lyrics_state, _, _, _, lyric_status = lyrics_future.result()
                except Exception as exc:
                    lyrics_state, lyric_status = None, f"가사 검색 오류: {exc}"
                try:
                    reference_state, ref_choice, _, _, ref_status = reference_future.result()
                except Exception as exc:
                    reference_state, ref_choice, ref_status = None, {}, f"원곡 검색 오류: {exc}"
                candidates = (lyrics_state or {}).get("candidates", [])
                restrictions = (reference_state or {}).get("restrictions", {})
                references = [(label, url) for label, url in ref_choice.get("choices", []) if url in restrictions and not restrictions[url]]
                searched[key] = candidates, references, f"{lyric_status}\n{ref_status}"
            candidates, references, status = searched[key]
            updated[path] = {
                **source, "source_query": identity, "lyric_candidates": candidates,
                "reference_candidates": references, "source_status": status,
                "lyrics": source.get("lyrics") or (candidates[0]["text"] if candidates else ""),
                "reference_url": source.get("reference_url") or (references[0][1] if references else ""),
            }
    if persist:
        _save_batch_workspace(rows, updated, results)
    return _batch_review_table(rows, updated, results), updated


def _batch_choose_source(selected, rows, overrides, choice, *, reference=False):
    table = _batch_rows(rows)
    if not 0 <= selected < len(table):
        return gr.skip()
    path, artist, title, *_ = table[selected]
    source = _batch_song_sources((overrides or {}).get(path, {}), (artist, title))
    if reference:
        return choice if any(url == choice for _, url in source.get("reference_candidates", [])) else gr.skip()
    candidate = _studio_lyric_choice({"candidates": source.get("lyric_candidates", [])}, choice)
    return candidate["text"] if candidate else gr.skip()


def _batch_refresh_source_editor(selected, rows, overrides):
    table = _batch_rows(rows)
    if not 0 <= selected < len(table):
        return (gr.skip(),) * 5
    path, artist, title, *_ = table[selected]
    return _batch_source_editor(_batch_song_sources((overrides or {}).get(path, {}), (artist, title)))


def _batch_select_video(
    evt: gr.SelectData,
    rows: list[list[str]] | object,
    overrides: dict | None,
    ov_enabled: bool,
    ov_text1: str,
    ov_font1: str,
    ov_size1: float,
    ov_text2: str,
    ov_font2: str,
    ov_size2: float,
    ov_text3: str,
    ov_font3: str,
    ov_size3: float,
):
    table = _batch_rows(rows)
    idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
    if not isinstance(idx, int) or idx < 0 or idx >= len(table):
        return (gr.skip(),) * 23
    row = table[idx]
    vpath = str(row[0] if len(row) > 0 else "").strip()
    metadata = _batch_metadata(*row[1:4])
    ov = _batch_song_sources((overrides or {}).get(vpath, {}), metadata[:2])
    custom = bool(ov.get("ov_custom", False))
    info = f"**선택된 영상 [{idx + 1}]:** `{Path(vpath).name or vpath}`"
    return (
        idx,
        info,
        *_batch_source_editor(ov),
        ov.get("lyric_grouping", "Every non-empty line"),
        ov.get("sync_source", "All lines"),
        gr.update(visible=True),
        custom,
        gr.update(visible=custom),
        bool(ov.get("ov_enabled", ov_enabled)),
        str(ov.get("ov_text1", ov_text1)),
        ov.get("ov_font1") or ov_font1,
        float(ov.get("ov_size1", ov_size1)),
        str(ov.get("ov_text2", ov_text2)),
        ov.get("ov_font2") or ov_font2,
        float(ov.get("ov_size2", ov_size2)),
        str(ov.get("ov_text3", ov_text3)),
        ov.get("ov_font3") or ov_font3,
        float(ov.get("ov_size3", ov_size3)),
        "",
    )


def _batch_save_override(
    sel_idx: int,
    rows: list[list[str]] | object,
    overrides: dict | None,
    lyrics_val: str,
    ov_custom: bool,
    ov_enabled: bool,
    ov_text1: str,
    ov_font1: str,
    ov_size1: float,
    ov_text2: str,
    ov_font2: str,
    ov_size2: float,
    ov_text3: str,
    ov_font3: str,
    ov_size3: float,
    reference_url: str = "",
    results: dict | None = None,
    lyric_grouping: str = "Every non-empty line",
    sync_source: str = "All lines",
    *,
    persist=False,
):
    table = [list(r) for r in _batch_rows(rows)]
    if not isinstance(sel_idx, int) or sel_idx < 0 or sel_idx >= len(table):
        return (gr.skip(),) * 9
    row = table[sel_idx]
    vpath = str(row[0] if len(row) > 0 else "").strip()
    metadata = _batch_metadata(*row[1:4])
    identity = metadata[:2]
    previous = (overrides or {}).get(vpath, {})
    reference_url = (reference_url or "").strip()
    previous = _batch_song_sources({**previous, "lyrics": (lyrics_val or "").strip(), "reference_url": reference_url}, identity)
    row[1:4] = metadata
    new_overrides = dict(overrides or {})
    new_overrides[vpath] = {
        **previous,
        "lyric_grouping": lyric_grouping, "sync_source": sync_source,
        "ov_custom": bool(ov_custom),
        "ov_enabled": bool(ov_enabled),
        "ov_text1": ov_text1 or "",
        "ov_font1": ov_font1 or "",
        "ov_size1": int(ov_size1),
        "ov_text2": ov_text2 or "",
        "ov_font2": ov_font2 or "",
        "ov_size2": int(ov_size2),
        "ov_text3": ov_text3 or "",
        "ov_font3": ov_font3 or "",
        "ov_size3": int(ov_size3),
    }
    if persist:
        _save_batch_workspace(table, new_overrides, results)
    return (_batch_review_table(table, new_overrides, results), new_overrides, gr.update(visible=bool(ov_custom)),
            *_batch_source_editor(new_overrides[vpath]), "이 영상의 변경 사항을 저장했습니다.")


def select_timing_cue(captions: list[dict], filter_mode: str, job: dict | None, event: gr.SelectData):
    rows = timeline_rows(captions, filter_mode)
    index = event.index[0] if isinstance(event.index, (list, tuple)) else event.index
    if not job or not isinstance(index, int) or not 0 <= index < len(rows):
        return (gr.skip(),) * 5
    visible_number = int(rows[index][0])
    for number, caption in enumerate(captions, 1):
        if (caption.get("lyric_index") or number) == visible_number:
            start, end = caption.get("start"), caption.get("end")
            label = f"{visible_number}번 · {caption['text']}"
            if start is None:
                before = next((row for row in reversed(captions[:number - 1]) if row.get("end") is not None), None)
                after = next((row for row in captions[number:] if row.get("start") is not None), None)
                left = before["end"] if before else 0.0
                right = after["start"] if after else job["duration"]
                low = before["lyric_index"] if before else 0
                high = after["lyric_index"] if after else len(captions) + 1
                estimate = left + max(0.0, right - left) * (visible_number - low) / max(1, high - low)
                return (visible_number, None, None, f"{label}\n미배치 · 예상 위치 {estimate:.2f}초", max(0, estimate - 1.0))
            return visible_number, round(start, 3), round(end, 3), label, max(0, start - 1.0)
    return (gr.skip(),) * 5


def _retime_captions(rows: list[dict], duration: float, selected: int, start, end, offset=None):
    placed = [dict(row) for row in rows if row.get("start") is not None]
    unplaced = [row for row in rows if row.get("start") is None]
    if offset is not None:
        if not placed or not math.isfinite(offset) or not offset:
            raise gr.Error("전체 자막을 이동할 초를 입력하세요.")
        first, last = placed[0], placed[-1]
        first_minimum = min(0.05, first["end"] - first["start"])
        last_minimum = min(0.05, last["end"] - last["start"])
        lower = min(0.0, first_minimum - first["end"])
        upper = max(0.0, duration - last["start"] - last_minimum)
        delta = max(lower, min(offset, upper))
        if abs(delta) < 0.001:
            raise gr.Error("영상 시작 또는 끝에 자막이 붙어 있어 그 방향으로 이동할 수 없습니다.")
        clipped = any(row["start"] + delta < 0 or row["end"] + delta > duration for row in (first, last))
        for row in placed:
            row.update(start=max(0.0, row["start"] + delta), end=min(duration, row["end"] + delta))
        message = f"전체 자막 {delta:+.3f}초 이동" + (" · 영상 범위에서 끝 시각 조정" if clipped else "")
    else:
        cue = next((row for row in rows if row["lyric_index"] == selected), None)
        if cue is None:
            raise gr.Error("타임라인에서 수정할 가사 줄을 선택하세요.")
        if start is None or end is None or not all(math.isfinite(value) for value in (start, end)) or not 0 <= start < end <= duration:
            raise gr.Error("영상 범위 안에서 시작과 종료 시간을 초 단위로 입력하세요.")
        placed = [row for row in placed if row["lyric_index"] != selected]
        previous = next((row for row in reversed(placed) if row["lyric_index"] < selected), None)
        following = next((row for row in placed if row["lyric_index"] > selected), None)
        if previous is not None and previous["end"] > start:
            if start < previous["start"] + 0.05:
                raise gr.Error("시작 시간이 앞 가사와 너무 많이 겹칩니다. 앞 가사의 시간을 먼저 조정하세요.")
            previous["end"] = start
        if following is not None and following["start"] < end:
            if end > following["end"] - 0.05:
                raise gr.Error("종료 시간이 뒤 가사와 너무 많이 겹칩니다. 뒤 가사의 시간을 먼저 조정하세요.")
            following["start"] = end
        placed.append({**cue, "start": start, "end": end, "timing_source": "manual", "review_reason": ""})
        unplaced = [row for row in unplaced if row["lyric_index"] != selected]
        message = f"{selected}번 가사 시간 수정"
    caption_fields = CaptionLine.__dataclass_fields__
    cues = [CaptionLine(**{key: value for key, value in row.items() if key in caption_fields})
            for row in sorted(placed, key=lambda row: row["lyric_index"])]
    validate_caption_sequence(cues, len(placed))
    return cues, unplaced, message


_timing_edit_lock = Lock()


def _publish_timing_files(files) -> None:
    with ExitStack() as cleanup:
        staged = []
        directories = {}
        for source, target in files:
            if target.parent not in directories:
                directories[target.parent] = Path(cleanup.enter_context(tempfile.TemporaryDirectory(dir=target.parent)))
            temporary = directories[target.parent]
            ready = temporary / target.name
            backup = temporary / f"{target.name}.previous"
            shutil.copy2(source, ready)
            staged.append((ready, target, backup))
        replaced = []
        try:
            for ready, target, backup in staged:
                if target.exists():
                    target.replace(backup)
                replaced.append((target, backup))
                ready.replace(target)
        except OSError:
            for target, backup in reversed(replaced):
                if backup.exists():
                    backup.replace(target)
                else:
                    target.unlink(missing_ok=True)
            raise


def save_timing_review(job, selected, start, end, offset, burn_mp4, filter_mode, batch_rows, batch_results, *, whole_song=False):
    if not job or not job.get("srt_path"):
        raise gr.Error("먼저 자막을 생성하거나 일괄 처리 결과를 검토용으로 여세요.")
    with _timing_edit_lock:
        directory = Path(job["job_dir"])
        metadata_path = directory / "alignment.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        ass_style = metadata.get("ass_style")
        if not ass_style:
            raise gr.Error("이 작업의 자막 스타일 정보가 없습니다. 자막을 다시 생성한 뒤 수정하세요.")
        if whole_song and offset is None:
            raise gr.Error("이동할 초를 입력하세요.")
        cues, unplaced, message = _retime_captions(_saved_captions(metadata), job["duration"], selected,
                                                    start, end, offset if whole_song else None)
        metadata.update(captions=[cue.__dict__ for cue in cues], unplaced_review=unplaced,
                        caption_count=len(cues), mp4_timing_current=bool(burn_mp4))
        outputs = {"srt": Path(job["srt_path"]), "ass": Path(job["ass_path"]), "review": directory / "timing-review.csv"}
        with tempfile.TemporaryDirectory(dir=directory) as temporary:
            stage = Path(temporary)
            write_srt(cues, stage / outputs["srt"].name)
            write_ass(cues, stage / outputs["ass"].name, **ass_style)
            _write_reference_review_csv(stage / outputs["review"].name, cues, unplaced)
            if burn_mp4:
                outputs["mp4"] = Path(job["mp4_path"])
                burn_subtitles(Path(job["video_path"]), stage / outputs["ass"].name, stage / outputs["mp4"].name)
            _atomic_json(stage / metadata_path.name, metadata)
            publish = []
            for format_name, target in outputs.items():
                publish.append((stage / target.name, target))
                exported = job.get("exports", {}).get(format_name)
                if exported and Path(exported) != target:
                    publish.append((stage / target.name, Path(exported)))
            publish.append((stage / metadata_path.name, metadata_path))
            _publish_timing_files(publish)
    rows = _saved_captions(metadata)
    mp4 = str(outputs["mp4"]) if burn_mp4 else None
    detail = "SRT·ASS·MP4 갱신" if burn_mp4 else "SRT·ASS 갱신 · MP4는 필요할 때 다시 구우세요"
    corrected = next((row for row in rows if row["lyric_index"] == selected), {})
    updated_batch = (gr.skip(), gr.skip())
    batch_video = job.get("batch_video")
    if batch_video in (batch_results or {}):
        result = batch_results[batch_video]
        files = [*map(str, outputs.values())]
        trimmed_video = result.get("mp4")
        if trimmed_video and trimmed_video == job["video_path"]:
            files.append(trimmed_video)
        batch_results = {**batch_results, batch_video: {**result, "files": files, "mp4": mp4 or trimmed_video}}
        _write_batch_workspace(results=batch_results)
        updated_batch = (batch_results, _batch_result_display(batch_rows, batch_results)[1])
    return (rows, timeline_rows(rows, filter_mode), corrected.get("start"), corrected.get("end"),
            gr.update(value=str(outputs["ass"]), interactive=True), gr.update(value=str(outputs["srt"]), interactive=True),
            gr.update(value=str(outputs["review"]), interactive=True, visible=True),
            gr.update(value=mp4, interactive=bool(mp4)), mp4 or job["video_path"],
            f"{message} · {detail}", *updated_batch)


def _windows_folder_dialog(initial: Path) -> str:
    """Open Explorer's common item dialog in folder-picker mode on an STA thread."""
    import ctypes as c
    from ctypes import wintypes as w

    ole32 = c.OleDLL("ole32")
    ole32_void = c.WinDLL("ole32")
    ole32_void.CoUninitialize.restype = None
    ole32_void.CoTaskMemFree.argtypes = [c.c_void_p]
    ole32_void.CoTaskMemFree.restype = None
    shell32 = c.OleDLL("shell32")
    user32 = c.WinDLL("user32", use_last_error=True)
    pointer = c.c_void_p
    user32.CreateWindowExW.argtypes = [w.DWORD, w.LPCWSTR, w.LPCWSTR, w.DWORD, c.c_int, c.c_int, c.c_int, c.c_int,
                                       w.HWND, w.HMENU, w.HINSTANCE, pointer]
    user32.CreateWindowExW.restype = w.HWND
    user32.DestroyWindow.argtypes = [w.HWND]
    guid_type = c.c_ubyte * 16
    dialog_class = guid_type.from_buffer_copy(uuid.UUID("dc1c5a9c-e88a-4dde-a5a1-60f82a20aef7").bytes_le)
    dialog_iid = guid_type.from_buffer_copy(uuid.UUID("d57c7288-d4ad-4768-be02-9d969532d960").bytes_le)
    item_iid = guid_type.from_buffer_copy(uuid.UUID("43826d1e-e718-42ee-bc55-a1e261c37bfe").bytes_le)
    out_pointer = c.POINTER(pointer)
    hresult = c.c_long

    def method(interface, slot, result, *argtypes):
        address = c.cast(interface, c.POINTER(c.POINTER(pointer))).contents[slot]
        return c.WINFUNCTYPE(result, pointer, *argtypes)(address)

    def call(interface, slot, argtypes, *args):
        status = method(interface, slot, hresult, *argtypes)(interface, *args)
        if status < 0:
            raise OSError(f"Windows folder dialog HRESULT 0x{status & 0xffffffff:08x}")

    def release(interface):
        method(interface, 2, w.ULONG)(interface)  # IUnknown::Release

    with ExitStack() as cleanup:
        ole32.CoInitializeEx(None, 2)  # COINIT_APARTMENTTHREADED
        cleanup.callback(ole32_void.CoUninitialize)
        dialog = pointer()
        ole32.CoCreateInstance(c.byref(dialog_class), None, 1, c.byref(dialog_iid), c.byref(dialog))
        cleanup.callback(release, dialog)
        # IFileDialog::SetOptions, SetTitle, SetOkButtonLabel, SetFolder.
        call(dialog, 9, (w.DWORD,), 0x20 | 0x40 | 0x8 | 0x800)  # PICKFOLDERS, FORCEFILESYSTEM, NOCHANGEDIR, PATHMUSTEXIST
        call(dialog, 17, (w.LPCWSTR,), "결과 저장 폴더 선택")
        call(dialog, 18, (w.LPCWSTR,), "폴더 선택")
        folder = pointer()
        shell32.SHCreateItemFromParsingName(w.LPCWSTR(str(initial)), None, c.byref(item_iid), c.byref(folder))
        cleanup.callback(release, folder)
        call(dialog, 12, (pointer,), folder)
        # A visible topmost owner in our process keeps the Explorer window above the browser.
        center_x, center_y = user32.GetSystemMetrics(0) // 2, user32.GetSystemMetrics(1) // 2
        owner = user32.CreateWindowExW(0x88, "STATIC", "", 0x90000000, center_x, center_y, 1, 1, None, None, None, None)
        if not owner:
            raise c.WinError(c.get_last_error())
        cleanup.callback(user32.DestroyWindow, owner)
        try:
            call(dialog, 3, (w.HWND,), owner)  # IModalWindow::Show
        except OSError as exc:
            if str(exc).endswith("0x800704c7"):  # ERROR_CANCELLED
                return ""
            raise
        selection = pointer()
        call(dialog, 20, (out_pointer,), c.byref(selection))  # IFileDialog::GetResult
        cleanup.callback(release, selection)
        selected_path = pointer()
        call(selection, 5, (w.DWORD, out_pointer), 0x80058000, c.byref(selected_path))  # SIGDN_FILESYSPATH
        cleanup.callback(ole32_void.CoTaskMemFree, selected_path)
        return c.wstring_at(selected_path)


def _browse_output_folder(current_dir: str = "") -> object:
    initial = Path((current_dir or "").strip() or DATA_ROOT).expanduser()
    if not initial.is_dir():
        initial = initial.parent if initial.parent.is_dir() else DATA_ROOT
    if os.name != "nt":
        raise gr.Error("저장 폴더 경로를 직접 입력하세요.")
    try:
        with ThreadPoolExecutor(max_workers=1) as dialog_thread:
            chosen = dialog_thread.submit(_windows_folder_dialog, initial.resolve()).result()
    except (OSError, ValueError) as exc:
        raise gr.Error("Windows 탐색기의 폴더 선택 창을 열지 못했습니다.") from exc
    return chosen or gr.skip()


def _populate_batch_rows(files: list | None) -> list[list[str]]:
    rows: list[list[str]] = []
    for item in files or []:
        path = resolve_uploaded_path(item)
        if path is None:
            continue
        stem = path.stem.strip()
        if " - " in stem:
            artist_guess, title_guess = (part.strip() for part in stem.split(" - ", 1))
        else:
            artist_guess, title_guess = "", stem
        rows.append([str(path), artist_guess, title_guess, "auto"])
    return rows


def _batch_result_display(rows, results: dict) -> tuple[str, list[str]]:
    entries = [results[row[0]] for row in _batch_rows(rows) if row[0] in results]
    return "\n".join(entry["log"] for entry in entries), [path for entry in entries for path in entry.get("files", [])
                                                        if Path(path).is_file()]


def _refresh_batch_files(files, rows, overrides, results, *, persist=False):
    previous = {row[0]: row[:4] for row in _batch_rows(rows)}
    current = [previous.get(row[0], row) for row in _populate_batch_rows(files)]
    paths = {row[0] for row in current}
    overrides = {path: value for path, value in (overrides or {}).items() if path in paths}
    results = {path: value for path, value in (results or {}).items() if path in paths}
    if persist:
        _save_batch_workspace(current, overrides, results)
    return (_batch_review_table(current, overrides, results), overrides, results, -1,
            gr.update(visible=False), *_batch_result_display(current, results))


_active_batch_jobs: dict[str, Event] = {}
_batch_jobs_lock = Lock()
_batch_export_lock = Lock()


def stop_batch_job(request: gr.Request) -> None:
    with _batch_jobs_lock:
        stopped = _active_batch_jobs.get(request.session_hash)
        if stopped is not None:
            stopped.set()
    if stopped is None:
        gr.Info("중단할 일괄 작업이 없습니다.")
    else:
        gr.Info("일괄 작업을 중단하는 중입니다.")


def _export_batch_files(dest_dir: Path, base: str, outputs) -> tuple[str, list[str]]:
    with tempfile.TemporaryDirectory(dir=dest_dir) as staging:
        staged = []
        for src, suffix in outputs:
            if src and Path(src).is_file():
                temporary_file = Path(staging) / f"result{suffix}"
                shutil.copy2(src, temporary_file)
                staged.append((temporary_file, suffix, str(src)))
        with _batch_export_lock:
            slug = base
            version = 2
            while any((dest_dir / f"{slug}{suffix}").exists() for _, suffix in outputs):
                slug = f"{base}_{version}"
                version += 1
            committed = []
            try:
                for temporary_file, suffix, _ in staged:
                    committed.append(temporary_file.rename(dest_dir / f"{slug}{suffix}"))
            except OSError:
                for path in committed:
                    path.unlink(missing_ok=True)
                raise
    # Gradio serves the original job files when the export directory is outside DATA_ROOT.
    return slug, [src for _, _, src in staged]


def _run_batch_subtitles(
    request: gr.Request,
    rows: list[list[str]] | object,
    alignment_mode: str,
    separate_first: bool,
    model_size: str,
    asr_backend: str,
    burn_video: bool,
    pre_roll: float,
    output_dir: str,
    font: str,
    font_size: int,
    position: str,
    margin_v: int,
    primary_color: str,
    outline_color: str,
    outline: float,
    shadow: float,
    position_x: float,
    position_y: float,
    position_anchor: str,
    shadow_blur: float = 0.0,
    fade_ms: int = 0,
    fade_gap: float = 1.0,
    shadow_style: str = "Drop shadow",
    shadow_color: str = "#000000",
    batch_overrides: dict | None = None,
    *overlay_args,
    trim_song: bool = False,
    previous_results: dict | None = None,
    retry_index: int | None = None,
    resume: bool = False,
    persist: bool = False,
):
    table = _batch_rows(rows)
    results = dict(previous_results or {})

    def update(message: str = ""):
        if persist:
            _save_batch_workspace(table, batch_overrides, results)
        logs, exported = _batch_result_display(table, results)
        return ("\n".join(filter(None, (logs, message))), exported, dict(results),
                _batch_review_table(table, batch_overrides, results))

    if not table:
        yield update("처리할 영상이 없습니다.")
        return
    jobs = list(enumerate(table, 1))
    if retry_index is not None:
        if not 0 <= retry_index < len(table) or results.get(table[retry_index][0], {}).get("status") not in {"실패", "중단"}:
            yield update("목록에서 실패하거나 중단된 영상을 선택하세요.")
            return
        jobs = [jobs[retry_index]]
    elif resume:
        jobs = [(index, row) for index, row in jobs if results.get(row[0], {}).get("status") not in {"완료", "실패"}]
        if not jobs:
            yield update("이어 처리할 대기 영상이 없습니다. 실패한 영상은 목록에서 선택해 재실행하세요.")
            return
    with _batch_jobs_lock:
        active = bool(_active_batch_jobs) if persist else request.session_hash in _active_batch_jobs
        if not active:
            stopped = _active_batch_jobs[request.session_hash] = Event()
    if active:
        yield "이미 일괄 작업이 진행 중입니다.", gr.skip(), gr.skip(), gr.skip()
        return

    total = len(table)
    try:
        dest_dir = Path((output_dir or "").strip() or (DATA_ROOT / "batch_outputs"))
        try:
            dest_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            yield update(f"저장 폴더를 사용할 수 없습니다. {exc}")
            return
        if retry_index is None and not resume:
            results.clear()
        common_overlay = _build_overlay_config(*overlay_args) if len(overlay_args) in (20, 22) else None
        for idx, row in jobs:
            if stopped.is_set():
                yield update("사용자에 의해 일괄 작업이 중단되었습니다.")
                break
            video_path = str(row[0] if len(row) > 0 else "").strip()
            artist_val = str(row[1] if len(row) > 1 else "").strip()
            title_val = str(row[2] if len(row) > 2 else "").strip()
            lang_val = str(row[3] if len(row) > 3 else "auto").strip() or "auto"
            song = f"{artist_val} - {title_val}" if artist_val and title_val else Path(video_path).name

            def set_result(state: str, detail: str = "", files: list[str] | None = None, **job) -> None:
                results[video_path] = {"status": state, "log": f"[{idx}/{total}] {state}: {song}{detail}",
                                       "files": files or [], **job}

            if not video_path or not Path(video_path).is_file():
                set_result("실패", " (파일을 찾을 수 없음)")
                yield update()
                continue
            if not artist_val or not title_val:
                set_result("실패", " (아티스트·곡 제목 필요)")
                yield update()
                continue
            override = _batch_song_sources((batch_overrides or {}).get(video_path, {}), (artist_val, title_val))
            row_lyrics = str(override.get("lyrics") or "")
            row_overlay = common_overlay
            if override.get("ov_custom") and common_overlay is not None:
                row_overlay = {
                    **common_overlay,
                    "enabled": bool(override.get("ov_enabled", True)),
                    "lines": [
                        {"text": override.get(f"ov_text{line}", ""), "font": override.get(f"ov_font{line}", ""),
                         "size": int(override.get(f"ov_size{line}", size))}
                        for line, size in enumerate(DEFAULT_TITLE_SIZES, 1)
                    ],
                }
            set_result("진행 중", f" ({Path(video_path).name})")
            yield update()
            args = (
                video_path, None, override.get("reference_url", ""), artist_val, title_val, row_lyrics,
                override.get("lyric_grouping", "Every non-empty line"), override.get("sync_source", "All lines"),
                alignment_mode, 0.0, "",
                True, True, "Piecewise anchors", font, int(font_size), position, int(margin_v),
                primary_color, outline_color, float(outline), float(shadow), model_size, lang_val,
                bool(separate_first), burn_video, asr_backend,
                float(position_x), float(position_y), str(position_anchor), float(pre_roll),
                float(shadow_blur), int(fade_ms), float(fade_gap), row_overlay, shadow_style, shadow_color, trim_song,
            )
            try:
                result = _run_subtitle_worker(args, stopped)
                if not stopped.is_set() and not args[2] and isinstance(result, dict) and result.get("reference_choices"):
                    ref_url = result["reference_choices"][0][1]
                    args = (*args[:2], ref_url, *args[3:])
                    result = _run_subtitle_worker(args, stopped)
                if stopped.is_set() or result is None:
                    set_result("중단")
                    yield update()
                    break
                if isinstance(result, dict):
                    set_result("실패", f" ({result.get('status', '원곡 선택 필요')})")
                    yield update()
                    continue
                ass_p, srt_p, mp4_p, preview_or_err, _ = result
                if not srt_p:
                    set_result("실패", f" ({preview_or_err})")
                    yield update()
                    continue
                review = Path(srt_p).with_name("timing-review.csv")
                mp4_suffix = "_trimmed.mp4" if trim_song and not burn_video else "_subtitled.mp4"
                outputs = ((srt_p, ".srt"), (ass_p, ".ass"), (mp4_p, mp4_suffix), (review, "_timing-review.csv"))
                trim_note = ""
                if trim_song:
                    metadata = json.loads(review.with_name("alignment.json").read_text(encoding="utf-8"))
                    trim_note = f" · {metadata['song_trim_note']}"
                slug, files = _export_batch_files(dest_dir, safe_slug(Path(video_path).stem), outputs)
                exports = {"srt": str(dest_dir / f"{slug}.srt"), "ass": str(dest_dir / f"{slug}.ass"),
                           "review": str(dest_dir / f"{slug}_timing-review.csv"),
                           "mp4": str(dest_dir / f"{slug}_subtitled.mp4")}
                set_result("완료", f" → {slug}{trim_note}", files, ass=ass_p, srt=srt_p, mp4=mp4_p, exports=exports)
            except Exception as exc:
                set_result("실패", f" ({exc})")
            yield update()
    finally:
        with _batch_jobs_lock:
            _active_batch_jobs.pop(request.session_hash, None)


def run_studio_batch(request: gr.Request, rows, results, selected, *args, retry_selected=False, resume=False):
    *batch_args, trim_song = args
    yield from _run_batch_subtitles(request, rows, *batch_args, trim_song=trim_song,
                                   previous_results=results, retry_index=selected if retry_selected else None,
                                   resume=resume, persist=True)


def retry_studio_batch(request: gr.Request, rows, results, selected, *args):
    yield from run_studio_batch(request, rows, results, selected, *args, retry_selected=True)


def resume_studio_batch(request: gr.Request, rows, results, selected, *args):
    latest = _read_batch_workspace().get("results", {})
    yield from run_studio_batch(request, rows, {**(results or {}), **latest}, selected, *args, resume=True)


def open_batch_timing_review(selected, rows, results):
    table = _batch_rows(rows)
    if not 0 <= selected < len(table):
        raise gr.Error("일괄 처리 표에서 완료된 영상을 선택하세요.")
    video = table[selected][0]
    result = (results or {}).get(video, {})
    ass, srt = result.get("ass"), result.get("srt")
    if not ass or not srt or not Path(ass).with_name("alignment.json").is_file():
        raise gr.Error("선택한 영상에 검토할 자막 결과가 없습니다.")
    metadata = json.loads(Path(ass).with_name("alignment.json").read_text(encoding="utf-8"))
    mp4 = result.get("mp4") if metadata.get("mp4_timing_current", True) else None
    display = _studio_result(ass, srt, mp4, f"일괄 자막 검토 · {Path(video).name}", video,
                             exports=result.get("exports"), review_only=True)
    display[-2]["batch_video"] = video
    return (*display, gr.Tabs(selected="single"))


def build_app() -> gr.Blocks:
    font_choices = installed_subtitle_fonts()
    default_font = next(
        (preferred for preferred in ("Malgun Gothic", "맑은 고딕", "Segoe UI", "Arial") if preferred in font_choices),
        font_choices[0],
    )
    with gr.Blocks(title="Band Lyric Sync Tool") as demo:
        gr.HTML(
            '<header class="studio-header">'
            '<div class="studio-header-left">'
            '<span class="studio-brand-mark" aria-hidden="true">A</span>'
            '<div><p class="studio-brand">Andante Bandroom</p><h1>Band Lyric Sync</h1></div>'
            '</div>'
            '<p class="studio-header-note">영상과 곡·아티스트만 넣으면 가사 조회부터 자막 생성까지 한 번에 처리됩니다</p>'
            '</header>'
        )
        with gr.Tabs(elem_classes="studio-mode-tabs") as workspace_tabs:
            with gr.Tab("단일 영상", id="single") as single_tab:
                with gr.Row(elem_classes="studio-layout"):
                    with gr.Column(scale=1, min_width=360, elem_classes="studio-settings"):
                        gr.Markdown("## 자막 작업", elem_classes="studio-heading")
                        video = gr.File(label="공연 영상", file_types=["video"], type="filepath",
                                        height=132, elem_id="studio-input-video")
                        with gr.Row(elem_classes="studio-song-fields"):
                            artist = gr.Textbox(label="아티스트", placeholder="아티스트 이름", min_width=120)
                            song_title = gr.Textbox(label="곡 제목", placeholder="곡 제목", min_width=120)
                            song_search = gr.Button("검색", variant="primary", size="sm", scale=0,
                                                    min_width=64, elem_id="studio-song-search")
                        song_search_status = gr.Markdown()
                        with gr.Tabs(elem_classes="studio-tabs"):
                            with gr.Tab("가사"):
                                lyrics = gr.Textbox(
                                    label="가사 또는 LRC", lines=6, max_lines=8, elem_id="studio-lyrics",
                                    placeholder="가사를 붙여넣거나 아래에서 가사를 검색하세요.",
                                )
                                lyrics_search_state = gr.State(None)
                                with gr.Row():
                                    lyrics_search = gr.Button("가사 검색", size="sm")
                                    lyrics_apply = gr.Button("선택한 가사 적용", size="sm", interactive=False)
                                lyrics_search_status = gr.Textbox(label="가사 검색 결과", interactive=False, max_lines=2)
                                lyrics_choice = gr.Dropdown(label="가사 후보", choices=[], visible=False, interactive=True)
                                lyrics_preview = gr.Textbox(label="후보 가사 미리보기", lines=4, max_lines=8, interactive=False)
                                with gr.Row():
                                    lyric_grouping = gr.Dropdown(
                                        label="가사 단위", min_width=135,
                                        choices=[("빈 줄로 구분", "Blank-line blocks"), ("한 줄씩", "Every non-empty line")],
                                        value="Blank-line blocks",
                                    )
                                    sync_source = gr.Dropdown(
                                        label="블록의 원문 가사 줄", min_width=135,
                                        choices=[("첫 번째 줄", "Line 1"), ("두 번째 줄", "Line 2"),
                                                 ("세 번째 줄", "Line 3"), ("마지막 줄", "Last line"), ("전체", "All lines")],
                                        value="Line 1",
                                    )
                            with gr.Tab("레퍼런스"):
                                reference_file = gr.File(
                                    label="원곡 파일", file_types=["audio", "video"], type="filepath", elem_id="studio-reference"
                                )
                                reference_youtube_url = gr.Textbox(
                                    label="원곡 YouTube URL", placeholder="직접 입력하거나 아래에서 원곡을 검색하세요",
                                )
                                youtube_search_state = gr.State(None)
                                with gr.Row():
                                    youtube_search = gr.Button("YouTube 원곡 검색", size="sm")
                                    youtube_apply = gr.Button("선택한 원곡 적용", size="sm", interactive=False)
                                youtube_choices = gr.Dropdown(label="YouTube 원곡 후보", choices=[], visible=False, interactive=True)
                                youtube_preview = gr.Markdown()
                                youtube_status = gr.Textbox(label="원곡 검색 결과", interactive=False, max_lines=2)
                                lrclib_lookup = gr.Button("LRCLIB 곡 정보 찾기", size="sm")
                                use_lrclib = gr.Checkbox(label="자막 생성 중 LRCLIB 시간 정보 검색", value=True)
                                lookup_status = gr.Textbox(label="곡 정보 검색 결과", interactive=False)
                        trim_song = gr.Checkbox(label=SONG_TRIM_LABEL, value=False)
                        with gr.Row(elem_classes="studio-actions"):
                            burn_video = gr.Checkbox(label="MP4 굽기", value=True, min_width=115, container=False)
                            create = gr.Button("자막 생성", variant="primary", elem_id="studio-generate")
                            stop = gr.Button("중단", elem_id="studio-stop")

                    with gr.Column(scale=1, min_width=360, elem_classes="studio-result"):
                        gr.Markdown("## 결과 미리보기", elem_classes="studio-heading")
                        preview = gr.Video(label="결과 영상", interactive=False, buttons=[], elem_id="studio-preview")
                        with gr.Row(elem_classes="studio-downloads"):
                            mp4_file = gr.DownloadButton("MP4", interactive=False, min_width=70)
                            srt_file = gr.DownloadButton("SRT", interactive=False, min_width=70)
                            ass_file = gr.DownloadButton("ASS", interactive=False, min_width=70)
                            original_lrc_file = gr.DownloadButton("원곡 LRC", interactive=False, visible=False, min_width=80)
                            review_csv_file = gr.DownloadButton("검토표 CSV", interactive=False, visible=False, min_width=80)
                        status = gr.Textbox(label="작업 상태", lines=1, max_lines=2, interactive=False, elem_id="studio-status")
                        reference_choice = gr.Dropdown(label="공식 원곡 버전", choices=[], visible=False, interactive=True)
                        with gr.Row(elem_classes="studio-review-head"):
                            gr.Markdown("## 자막 타임라인", elem_classes="studio-heading")
                            filter_mode = gr.Radio(["전체", "검토 필요"], label="자막 타임라인 필터", show_label=False,
                                                   container=False, value="전체", min_width=150)
                        timeline = gr.Dataframe(
                            headers=["번호", "시작", "종료", "가사", "근거"], datatype="str", value=[],
                            interactive=False, max_height=210, column_widths=[50, 96, 96, 250, 96], elem_id="studio-timeline",
                        )
                        captions = gr.State([])
                        last_job_state = gr.State(None)
                        seek = gr.Number(visible=False)
                        timing_selected = gr.State(0)
                        with gr.Accordion("싱크 검토·수정", open=True):
                            timing_cue = gr.Textbox(label="선택한 가사", interactive=False, lines=2)
                            with gr.Row():
                                timing_start = gr.Number(label="시작 (초)", precision=3)
                                timing_end = gr.Number(label="종료 (초)", precision=3)
                                timing_save = gr.Button("선택한 줄 시간 저장", size="sm")
                            with gr.Row():
                                timing_take_start = gr.Button("재생 위치를 시작으로", size="sm")
                                timing_take_end = gr.Button("재생 위치를 종료로", size="sm")
                            with gr.Row():
                                timing_offset = gr.Number(label="전체 이동 (초)", value=0, precision=3)
                                timing_shift = gr.Button("전체 자막 이동", size="sm")
                            timing_burn = gr.Checkbox(label="수정한 자막으로 MP4도 다시 굽기", value=False)

            with gr.Tab("일괄 처리", id="batch") as batch_tab:
                with gr.Group(elem_classes="studio-settings"):
                    gr.Markdown("## 여러 영상 순차 자동 자막 생성", elem_classes="studio-heading")
                    batch_videos = gr.File(
                        label="공연 영상 여러 개 선택",
                        file_count="multiple",
                        file_types=["video"],
                        type="filepath",
                        height=132,
                    )
                    batch_search_all = gr.Button("모든 영상 가사·원곡 검색", size="sm")
                    batch_table = gr.Dataframe(
                        label="아티스트·곡 제목·언어는 셀을 더블 클릭해 편집 · 행을 클릭해 가사·원곡 확인",
                        headers=["파일 경로", "아티스트", "곡 제목", "언어", "가사", "원곡", "상태"],
                        datatype="str", type="array",
                        interactive=True,
                        static_columns=[0, 4, 5, 6],
                        max_height=210,
                        column_widths=[170, 115, 125, 65, 240, 240, 75],
                        max_chars=85,
                        value=[],
                    )
                with gr.Row(elem_classes="studio-layout"):
                    with gr.Column(scale=1, min_width=360, elem_classes="studio-settings"):
                        batch_sel_idx = gr.State(-1)
                        batch_overrides = gr.State({})
                        batch_results = gr.State({})
                        with gr.Group(visible=False) as bv_editor:
                            batch_selected_info = gr.Markdown()
                            bv_ov_custom = gr.Checkbox(label="이 영상만 고정 글자 개별 설정", value=False)
                            bv_search = gr.Button("이 영상 가사·원곡 검색", size="sm")
                            bv_source_status = gr.Textbox(label="검색 결과", lines=2, max_lines=4, interactive=False)
                            with gr.Row():
                                bv_lyrics_choice = gr.Dropdown(label="가사 후보", choices=[], interactive=True)
                                bv_reference_choice = gr.Dropdown(label="원곡 후보", choices=[], interactive=True)
                            bv_lyrics_preview = gr.Textbox(label="가사 미리보기", lines=3, max_lines=6, interactive=False)
                            with gr.Accordion("가사 편집 / LRC 붙여넣기", open=False):
                                bv_lyrics = gr.Textbox(label="적용할 가사 / LRC", lines=5, max_lines=14,
                                                       placeholder="비워두면 자막 생성 시 자동 검색합니다.")
                            with gr.Row():
                                bv_grouping = gr.Dropdown(label="가사 단위", value="Every non-empty line", choices=[
                                    ("한 줄씩", "Every non-empty line"), ("빈 줄로 구분", "Blank-line blocks"),
                                ])
                                bv_sync_source = gr.Dropdown(label="블록의 원문 가사 줄", value="All lines", choices=[
                                    ("첫 번째 줄", "Line 1"), ("두 번째 줄", "Line 2"), ("세 번째 줄", "Line 3"),
                                    ("마지막 줄", "Last line"), ("전체", "All lines"),
                                ])
                            bv_reference_url = gr.Textbox(label="적용할 원곡 YouTube URL",
                                                         placeholder="선택한 후보가 표시됩니다. URL을 직접 입력할 수도 있습니다.")
                            with gr.Column(visible=False) as bv_ov_box:
                                bv_ov_enabled = gr.Checkbox(label="이 영상 고정 글자 표시", value=True)
                                bv_ov_text1 = gr.Textbox(label="1줄 내용 (공연명/부제)")
                                with gr.Row():
                                    bv_ov_font1 = gr.Dropdown(label="1줄 글꼴", value=default_font, allow_custom_value=True, choices=list(font_choices))
                                    bv_ov_size1 = gr.Slider(label="1줄 크기", minimum=18, maximum=140, value=DEFAULT_TITLE_SIZES[0], step=1)
                                bv_ov_text2 = gr.Textbox(label="2줄 내용 (곡 제목 등)", value="{song_title}")
                                with gr.Row():
                                    bv_ov_font2 = gr.Dropdown(label="2줄 글꼴", value=default_font, allow_custom_value=True, choices=list(font_choices))
                                    bv_ov_size2 = gr.Slider(label="2줄 크기", minimum=18, maximum=140, value=DEFAULT_TITLE_SIZES[1], step=1)
                                bv_ov_text3 = gr.Textbox(label="3줄 내용 (아티스트 등)", value="{artist}")
                                with gr.Row():
                                    bv_ov_font3 = gr.Dropdown(label="3줄 글꼴", value=default_font, allow_custom_value=True, choices=list(font_choices))
                                    bv_ov_size3 = gr.Slider(label="3줄 크기", minimum=18, maximum=140, value=DEFAULT_TITLE_SIZES[2], step=1)
                            with gr.Row():
                                bv_save = gr.Button("이 영상 변경 저장", size="sm", variant="primary")
                                batch_retry = gr.Button("선택한 실패 영상만 재실행", size="sm")
                                batch_timing_review = gr.Button("선택한 완료 영상 싱크 검토", size="sm")
                            bv_save_status = gr.Markdown()
                        batch_trim_song = gr.Checkbox(label=SONG_TRIM_LABEL, value=False)
                        with gr.Row(elem_classes="studio-actions"):
                            batch_burn = gr.Checkbox(label="MP4 굽기", value=True, min_width=115, container=False)
                            batch_start = gr.Button("일괄 시작", variant="primary", elem_id="studio-generate")
                            batch_resume = gr.Button("남은 영상 이어서 처리")
                            batch_stop = gr.Button("중단", elem_id="studio-stop")
                    with gr.Column(scale=1, min_width=360, elem_classes="studio-result"):
                        gr.Markdown("## 일괄 처리 현황", elem_classes="studio-heading")
                        batch_status = gr.Textbox(label="진행 로그", lines=10, max_lines=14, interactive=False)
                        batch_outputs = gr.File(label="생성된 파일", file_count="multiple", interactive=False, height=230)

            with gr.Tab("자막 스타일", id="style") as style_tab:
                with gr.Row(elem_classes="studio-layout"):
                    with gr.Column(scale=1, min_width=360, elem_classes="studio-settings"):
                        gr.Markdown("## 공통 자막 스타일 (단일·일괄 공통)", elem_classes="studio-heading")
                        with gr.Tabs(elem_classes="studio-tabs"):
                            with gr.Tab("가사 자막"):
                                font = gr.Dropdown(
                                    label="설치된 글꼴", value=default_font, allow_custom_value=True,
                                    choices=list(font_choices), elem_id="studio-font",
                                )
                                with gr.Row():
                                    font_size = gr.Slider(label="글자 크기", minimum=24, maximum=96, value=48, step=1)
                                    margin_v = gr.Slider(label="세로 여백", minimum=0, maximum=270, value=70, step=1)
                                position = gr.Dropdown(
                                    label="자막 위치",
                                    choices=[("하단 중앙", "Bottom center"), ("화면 중앙", "Middle center"),
                                             ("상단 중앙", "Top center"), ("직접 배치", "Custom")],
                                    value="Bottom center", elem_id="studio-position",
                                )
                                with gr.Column(visible=False) as custom_position:
                                    with gr.Row():
                                        position_x = gr.Slider(label="가로 위치 (%)", minimum=0, maximum=100,
                                                               value=50, step=0.1, min_width=125, elem_id="studio-position-x")
                                        position_y = gr.Slider(label="세로 위치 (%)", minimum=0, maximum=100,
                                                               value=90, step=0.1, min_width=125, elem_id="studio-position-y")
                                    position_anchor = gr.Dropdown(
                                        label="자막 기준점",
                                        choices=[("좌상단", "7"), ("상단 중앙", "8"), ("우상단", "9"),
                                                 ("좌측 중앙", "4"), ("정중앙", "5"), ("우측 중앙", "6"),
                                                 ("좌하단", "1"), ("하단 중앙", "2"), ("우하단", "3")],
                                        value="2", elem_id="studio-position-anchor",
                                    )
                                with gr.Row():
                                    primary_color = gr.ColorPicker(label="글자 색상", value="#FFFFFF", min_width=120)
                                    outline_color = gr.ColorPicker(label="테두리 색상", value="#000000", min_width=120)
                                with gr.Row():
                                    shadow_style = gr.Dropdown(
                                        label="그림자 스타일",
                                        choices=SHADOW_STYLE_CHOICES,
                                        value="Drop shadow",
                                    )
                                    shadow_color = gr.ColorPicker(label="그림자 색상", value="#000000", min_width=120)
                                with gr.Row():
                                    outline = gr.Slider(label="테두리 두께", minimum=0, maximum=8, value=2.5, step=0.5, min_width=140)
                                    shadow = gr.Slider(label="그림자 크기", minimum=0, maximum=16, value=2, step=0.5, min_width=140)
                                with gr.Row():
                                    shadow_blur = gr.Slider(label="그림자 번짐", minimum=0, maximum=15, value=4.0, step=0.5, min_width=140)
                                    fade_ms = gr.Slider(label="페이드 시간 (ms)", minimum=0, maximum=1000, value=350, step=50, min_width=140)
                                fade_gap = gr.Slider(label="페이드 적용 간격 (초)", minimum=0.5, maximum=3.0, value=1.0, step=0.1)
                            with gr.Tab("고정 글자 (타이틀)"):
                                ov_enabled = gr.Checkbox(label="고정 글자(타이틀) 오버레이 사용 ({artist}, {song_title} 자동 치환)", value=False)
                                ov_text1 = gr.Textbox(label="1줄 내용", placeholder="비워두면 1줄 생략")
                                with gr.Row():
                                    ov_font1 = gr.Dropdown(label="1줄 글꼴", value=default_font, allow_custom_value=True, choices=list(font_choices))
                                    ov_size1 = gr.Slider(label="1줄 크기", minimum=18, maximum=140, value=DEFAULT_TITLE_SIZES[0], step=1)
                                ov_text2 = gr.Textbox(label="2줄 내용", value="{song_title}", placeholder="{song_title} 또는 직접 입력")
                                with gr.Row():
                                    ov_font2 = gr.Dropdown(label="2줄 글꼴", value=default_font, allow_custom_value=True, choices=list(font_choices))
                                    ov_size2 = gr.Slider(label="2줄 크기", minimum=18, maximum=140, value=DEFAULT_TITLE_SIZES[1], step=1)
                                ov_text3 = gr.Textbox(label="3줄 내용", value="{artist}", placeholder="{artist} 또는 직접 입력")
                                with gr.Row():
                                    ov_font3 = gr.Dropdown(label="3줄 글꼴", value=default_font, allow_custom_value=True, choices=list(font_choices))
                                    ov_size3 = gr.Slider(label="3줄 크기", minimum=18, maximum=140, value=DEFAULT_TITLE_SIZES[2], step=1)
                                with gr.Row():
                                    ov_x = gr.Slider(label="가로 위치 (%)", minimum=0, maximum=100, value=50, step=0.5)
                                    ov_y = gr.Slider(label="세로 위치 (%)", minimum=0, maximum=100, value=14, step=0.5)
                                with gr.Row():
                                    ov_primary = gr.ColorPicker(label="글자 색상", value="#FFFFFF", min_width=120)
                                    ov_border = gr.ColorPicker(label="테두리 색상", value="#000000", min_width=120)
                                with gr.Row():
                                    ov_shadow_style = gr.Dropdown(
                                        label="그림자 스타일",
                                        choices=SHADOW_STYLE_CHOICES,
                                        value="Soft halo",
                                    )
                                    ov_shadow_color = gr.ColorPicker(label="그림자 색상", value="#000000", min_width=120)
                                with gr.Row():
                                    ov_outline = gr.Slider(label="테두리 두께", minimum=0, maximum=8, value=0.5, step=0.5)
                                    ov_shadow = gr.Slider(label="그림자 크기", minimum=0, maximum=16, value=0.5, step=0.5)
                                with gr.Row():
                                    ov_blur = gr.Slider(label="그림자 번짐", minimum=0, maximum=15, value=0.5, step=0.5)
                                    ov_gap = gr.Slider(label="줄 간격", minimum=0, maximum=40, value=10, step=1)
                                with gr.Row():
                                    ov_duration = gr.Slider(label="표시 시간 (초, 0=영상 전체)", minimum=0, maximum=60, value=0, step=1)
                                    ov_fade_ms = gr.Slider(label="페이드 시간 (ms)", minimum=0, maximum=1500, value=400, step=50)
                    with gr.Column(scale=1, min_width=360, elem_classes="studio-result"):
                        gr.Markdown("## 스타일 미리보기", elem_classes="studio-heading")
                        style_preview = gr.Image(
                            label="스타일 미리보기", interactive=False, buttons=["fullscreen"],
                            height=360, format="png", show_label=False, elem_id="studio-style-preview",
                        )
                        with gr.Row(elem_classes="studio-actions"):
                            reapply_burn = gr.Checkbox(label="MP4 다시 굽기", value=True, min_width=120, container=False)
                            reapply_style_btn = gr.Button("현재 스타일로 다시 적용", variant="primary", min_width=160)
                        reapply_status = gr.Textbox(label="스타일 적용 상태", lines=1, interactive=False, visible=False)

            with gr.Tab("정렬 · 저장 설정", id="settings") as settings_tab:
                with gr.Row(elem_classes="studio-layout"):
                    with gr.Column(scale=1, min_width=360, elem_classes="studio-settings"):
                        gr.Markdown("## 공통 정렬 설정 (단일·일괄 공통)", elem_classes="studio-heading")
                        alignment_mode = gr.Dropdown(
                            label="정렬 방식",
                            choices=[("공연 보컬 기준점", COVER_MODE), ("기존 레퍼런스 DTW", "Reference audio DTW"),
                                     ("LRCLIB 시간 사용", "LRCLIB synced lyrics"), ("보컬 활동 구간", "Vocal activity sequential"),
                                     ("Whisper 가사 유사도", "Whisper fuzzy match"), ("수동 기준점", "Manual anchors"),
                                     ("균등 배치", "Even spacing")],
                            value=COVER_MODE,
                        )
                        with gr.Row():
                            model_size = gr.Dropdown(
                                label="Whisper 모델", choices=["small", "medium", "large-v3"],
                                value="medium", min_width=125, elem_id="studio-model",
                            )
                            language = gr.Dropdown(
                                label="보컬 언어 (단일 영상)", choices=[("자동", "auto"), ("한국어", "ko"),
                                ("영어", "en"), ("일본어", "ja")], value="auto", min_width=125,
                            )
                        asr_backend = gr.Radio(
                            [("기존 Whisper (CUDA / CPU)", "faster-whisper"),
                             ("Intel Arc GPU (OpenVINO)", "openvino")],
                            value="faster-whisper", label="공연 보컬 인식",
                        )
                        separate_first = gr.Checkbox(label="보컬 분리", value=True)
                    with gr.Column(scale=1, min_width=360, elem_classes="studio-result"):
                        gr.Markdown("## 저장 경로 및 타이밍 세부 설정", elem_classes="studio-heading")
                        with gr.Row():
                            batch_out_dir = gr.Textbox(
                                label="일괄 처리 저장 폴더",
                                value=str(DATA_ROOT / "batch_outputs"),
                                scale=4,
                            )
                            browse_dir_btn = gr.Button("폴더 선택", scale=1)
                        with gr.Row():
                            global_offset = gr.Slider(label="전체 시간 이동 (초)", minimum=-10, maximum=10, value=0, step=0.1)
                            pre_roll = gr.Slider(label="자막 선행 표시 (초)", minimum=0.0, maximum=0.5, value=0.25, step=0.05)
                        timing_anchors = gr.Textbox(label="수동 기준점 (단일 영상)", lines=2, placeholder="1=23.4")
                        with gr.Row():
                            auto_fit_vocal_span = gr.Checkbox(label="기존 LRC 모드에서 보컬 길이 보정", value=True)
                            auto_fit_mode = gr.Dropdown(
                                label="보정 범위",
                                choices=[("시작 시각 유지", "Keep LRC start, fit end"),
                                         ("시작·종료 보정", "Fit start and end")],
                                value="Keep LRC start, fit end",
                            )

            song_search.click(
                search_studio_song, inputs=[artist, song_title],
                outputs=[
                    lyrics_search_state, lyrics_choice, lyrics_preview, lyrics_apply, lyrics_search_status,
                    youtube_search_state, youtube_choices, youtube_preview, youtube_apply, youtube_status,
                    lyrics, lyric_grouping, sync_source, use_lrclib, reference_youtube_url, song_search_status,
                ],
                show_progress="minimal",
            )
            lyrics_search.click(
                search_studio_lyrics,
                inputs=[artist, song_title],
                outputs=[lyrics_search_state, lyrics_choice, lyrics_preview, lyrics_apply, lyrics_search_status],
                show_progress="minimal",
            )
            lyrics_choice.input(
                preview_studio_lyrics, inputs=[lyrics_search_state, lyrics_choice],
                outputs=[lyrics_preview, lyrics_apply], queue=False,
            )
            lyrics_apply.click(
                apply_studio_lyrics, inputs=[lyrics_search_state, lyrics_choice, artist, song_title],
                outputs=[lyrics, lyric_grouping, sync_source, use_lrclib, lyrics_search_status], queue=False,
            )
            youtube_search.click(
                search_studio_references, inputs=[artist, song_title],
                outputs=[youtube_search_state, youtube_choices, youtube_preview, youtube_apply, youtube_status],
                show_progress="minimal",
            )
            youtube_choices.input(
                preview_studio_reference, inputs=[youtube_search_state, youtube_choices],
                outputs=[youtube_preview, youtube_apply], queue=False,
            )
            youtube_apply.click(
                apply_studio_reference, inputs=[youtube_search_state, youtube_choices, artist, song_title],
                outputs=[reference_youtube_url, youtube_status], queue=False,
            )
            lrclib_lookup.click(
                lookup_lrclib_metadata,
                inputs=[artist, song_title, reference_youtube_url],
                outputs=lookup_status,
            )
            overlay_cfg_inputs = [
                ov_enabled, ov_x, ov_y, ov_gap, ov_primary, ov_border, ov_outline, ov_shadow, ov_blur,
                ov_duration, ov_fade_ms, ov_text1, ov_font1, ov_size1, ov_text2, ov_font2, ov_size2,
                ov_text3, ov_font3, ov_size3, ov_shadow_style, ov_shadow_color,
            ]
            studio_result_outputs = [ass_file, srt_file, mp4_file, preview, status, captions, filter_mode, timeline,
                                     original_lrc_file, review_csv_file, last_job_state, reference_choice]
            create.click(
                create_subtitles_for_studio_with_overlay,
                inputs=[
                    video, reference_file, reference_youtube_url, artist, song_title, lyrics, lyric_grouping,
                    sync_source, alignment_mode, global_offset, timing_anchors, use_lrclib, auto_fit_vocal_span,
                    auto_fit_mode, font, font_size, position, margin_v, primary_color, outline_color, outline,
                    shadow, model_size, language, separate_first, burn_video, asr_backend,
                    position_x, position_y, position_anchor, pre_roll, shadow_blur, fade_ms, fade_gap,
                    shadow_style, shadow_color, trim_song, *overlay_cfg_inputs,
                ],
                outputs=studio_result_outputs,
                show_progress="minimal",
            )
            reference_choice.input(
                lambda url: url or gr.skip(), inputs=reference_choice, outputs=reference_youtube_url, queue=False,
            )
            stop.click(stop_subtitle_job, queue=False, show_progress="hidden")
            filter_mode.input(timeline_rows, inputs=[captions, filter_mode], outputs=timeline, queue=False)
            position.change(
                lambda value: (gr.update(visible=value in ("Top center", "Bottom center")), gr.update(visible=value == "Custom")),
                inputs=position, outputs=[margin_v, custom_position], queue=False, show_progress="hidden",
            )
            style_inputs = [
                video, lyrics, lyric_grouping, sync_source, font, font_size, position, margin_v,
                primary_color, outline_color, outline, shadow, position_x, position_y, position_anchor,
                shadow_blur, shadow_style, shadow_color, artist, song_title, language, *overlay_cfg_inputs,
            ]
            layout_inputs = [video, lyrics, artist, song_title]
            demo.load(subtitle_style_preview, inputs=style_inputs, outputs=style_preview,
                      queue=False, show_progress="hidden")
            gr.on(
                triggers=[component.change for component in layout_inputs]
                         + [component.input for component in style_inputs if component not in layout_inputs],
                fn=subtitle_style_preview, inputs=style_inputs, outputs=style_preview,
                queue=False, trigger_mode="always_last", show_progress="hidden",
            )
            reapply_style_btn.click(
                reapply_subtitle_style,
                inputs=[
                    last_job_state, captions, font, font_size, position, margin_v,
                    primary_color, outline_color, outline, shadow,
                    position_x, position_y, position_anchor, shadow_blur,
                    fade_ms, fade_gap, shadow_style, shadow_color, reapply_burn,
                    *overlay_cfg_inputs,
                ],
                outputs=[ass_file, mp4_file, preview, status, reapply_status],
                show_progress="minimal",
            )
            last_job_state.change(lambda _: (0, None, None, ""), inputs=last_job_state,
                                  outputs=[timing_selected, timing_start, timing_end, timing_cue], queue=False)
            timeline.select(
                select_timing_cue, inputs=[captions, filter_mode, last_job_state],
                outputs=[timing_selected, timing_start, timing_end, timing_cue, seek], queue=False,
            ).then(
                fn=None, inputs=seek, outputs=None, queue=False,
                js="""(time) => {
                    const video = document.querySelector('#studio-preview video');
                    if (video && Number.isFinite(time) && time >= 0) video.currentTime = time;
                }""",
            )
            for button, time_field in ((timing_take_start, timing_start), (timing_take_end, timing_end)):
                button.click(fn=None, inputs=time_field, outputs=time_field, queue=False, js="""(current) => {
                    const player = document.querySelector('#studio-preview video');
                    return player && Number.isFinite(player.currentTime) ? Number(player.currentTime.toFixed(3)) : current;
                }""")
            for button, whole_song in ((timing_save, False), (timing_shift, True)):
                button.click(
                    partial(save_timing_review, whole_song=whole_song),
                    inputs=[last_job_state, timing_selected, timing_start, timing_end, timing_offset, timing_burn, filter_mode,
                            batch_table, batch_results],
                    outputs=[captions, timeline, timing_start, timing_end, ass_file, srt_file, review_csv_file,
                             mp4_file, preview, status, batch_results, batch_outputs],
                    show_progress="minimal", concurrency_id="batch-actions",
                    api_name="shift_all_subtitles" if whole_song else "edit_subtitle_timing",
                )
            browse_folder = browse_dir_btn.click(_browse_output_folder, inputs=batch_out_dir, outputs=batch_out_dir,
                                                queue=False, api_name="browse_output_folder")
            gr.on(
                triggers=[batch_videos.upload, batch_videos.delete, batch_videos.clear],
                fn=partial(_refresh_batch_files, persist=True),
                inputs=[batch_videos, batch_table, batch_overrides, batch_results],
                outputs=[batch_table, batch_overrides, batch_results, batch_sel_idx, bv_editor, batch_status, batch_outputs],
                concurrency_id="batch-actions",
            )
            bv_source_outputs = [bv_lyrics, bv_reference_url, bv_lyrics_choice, bv_reference_choice, bv_source_status]
            bv_editor_outputs = [
                batch_sel_idx, batch_selected_info, *bv_source_outputs, bv_grouping, bv_sync_source,
                bv_editor, bv_ov_custom, bv_ov_box, bv_ov_enabled,
                bv_ov_text1, bv_ov_font1, bv_ov_size1,
                bv_ov_text2, bv_ov_font2, bv_ov_size2,
                bv_ov_text3, bv_ov_font3, bv_ov_size3,
                bv_save_status,
            ]
            batch_table.select(
                _batch_select_video,
                inputs=[
                    batch_table, batch_overrides, ov_enabled,
                    ov_text1, ov_font1, ov_size1, ov_text2, ov_font2, ov_size2, ov_text3, ov_font3, ov_size3,
                ],
                outputs=bv_editor_outputs,
                queue=False,
            )
            batch_table.input(
                partial(_batch_edit_table, persist=True), inputs=[batch_table, batch_overrides, batch_results, batch_sel_idx],
                outputs=[batch_table, *bv_source_outputs], concurrency_id="batch-actions", show_progress="hidden",
                api_name="_batch_edit_table",
            )
            bv_lyrics.change(
                lambda text: _studio_lyric_preview({"text": text or "", "timed": True}),
                inputs=bv_lyrics, outputs=bv_lyrics_preview, queue=False, show_progress="hidden",
            )
            bv_ov_custom.input(lambda enabled: gr.update(visible=enabled), inputs=bv_ov_custom, outputs=bv_ov_box, queue=False)
            for dropdown, field, reference in ((bv_lyrics_choice, bv_lyrics, False), (bv_reference_choice, bv_reference_url, True)):
                dropdown.input(
                    partial(_batch_choose_source, reference=reference),
                    inputs=[batch_sel_idx, batch_table, batch_overrides, dropdown], outputs=field, queue=False,
                )
            bv_override_inputs = [
                bv_lyrics, bv_ov_custom, bv_ov_enabled,
                bv_ov_text1, bv_ov_font1, bv_ov_size1,
                bv_ov_text2, bv_ov_font2, bv_ov_size2,
                bv_ov_text3, bv_ov_font3, bv_ov_size3,
            ]
            save_event = dict(
                fn=partial(_batch_save_override, persist=True),
                inputs=[batch_sel_idx, batch_table, batch_overrides, *bv_override_inputs, bv_reference_url,
                        batch_results, bv_grouping, bv_sync_source],
                outputs=[batch_table, batch_overrides, bv_ov_box, *bv_source_outputs, bv_save_status],
                concurrency_id="batch-actions", show_progress="hidden",
            )
            bv_save.click(**save_event, api_name="_batch_save_override")
            for button, selected_only in ((batch_search_all, False), (bv_search, True)):
                search_event = button.click(**save_event).success(
                    partial(_batch_review_sources, selected_only=selected_only, persist=True),
                    inputs=[batch_table, batch_overrides, batch_results, batch_sel_idx],
                    outputs=[batch_table, batch_overrides], concurrency_id="batch-actions",
                )
                search_event.success(
                    _batch_refresh_source_editor, inputs=[batch_sel_idx, batch_table, batch_overrides],
                    outputs=bv_source_outputs, queue=False,
                )
            batch_inputs = [
                batch_table, batch_results, batch_sel_idx, alignment_mode, separate_first, model_size, asr_backend,
                batch_burn, pre_roll, batch_out_dir,
                font, font_size, position, margin_v, primary_color, outline_color, outline, shadow,
                position_x, position_y, position_anchor, shadow_blur, fade_ms, fade_gap,
                shadow_style, shadow_color, batch_overrides, *overlay_cfg_inputs, batch_trim_song,
            ]
            batch_run_outputs = [batch_status, batch_outputs, batch_results, batch_table]
            batch_start.click(**save_event).success(
                run_studio_batch, inputs=batch_inputs, outputs=batch_run_outputs, concurrency_id="batch-actions",
            )
            batch_retry.click(**save_event).success(
                retry_studio_batch, inputs=batch_inputs,
                outputs=batch_run_outputs, concurrency_id="batch-actions",
            )
            batch_resume.click(**save_event).success(
                resume_studio_batch, inputs=batch_inputs, outputs=batch_run_outputs, concurrency_id="batch-actions",
            )
            batch_timing_review.click(
                open_batch_timing_review, inputs=[batch_sel_idx, batch_table, batch_results],
                outputs=[*studio_result_outputs, workspace_tabs], show_progress="minimal",
            )
            batch_stop.click(stop_batch_job, queue=False, show_progress="hidden")
            batch_settings = [component for component in batch_inputs[3:] if component is not batch_overrides]
            browse_folder.success(_save_batch_settings, inputs=batch_settings, outputs=[],
                                  concurrency_id="batch-actions", show_progress="hidden")
            demo.load(
                _load_studio_workspace, inputs=batch_settings,
                outputs=[batch_videos, batch_table, batch_overrides, batch_results, batch_status, batch_outputs,
                         *batch_settings, workspace_tabs],
                show_progress="hidden",
            )
            for tab, tab_id in ((single_tab, "single"), (batch_tab, "batch"), (style_tab, "style"), (settings_tab, "settings")):
                tab.select(partial(_remember_workspace_tab, tab_id), inputs=[], outputs=[], queue=False, show_progress="hidden")
            gr.on(
                triggers=[component.input for component in batch_settings], fn=_save_batch_settings,
                inputs=batch_settings, outputs=[], concurrency_id="batch-actions", show_progress="hidden",
            )
    return demo


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--dtw-worker":
        reference_audio, performance_audio, dtw_dir = map(Path, sys.argv[2:])
        ref_axis, perf_axis, status = build_dtw_time_map(reference_audio, performance_audio, dtw_dir)
        np.savez(dtw_dir / "time_map.npz", reference=ref_axis, performance=perf_axis, status=status)
    elif len(sys.argv) == 4 and sys.argv[1] == "--subtitle-worker":
        request_path, result_path = map(Path, sys.argv[2:])
        args = json.loads(request_path.read_text(encoding="utf-8"))
        result_path.write_text(json.dumps(subtitle_worker_result(args)), encoding="utf-8")
    elif len(sys.argv) == 4 and sys.argv[1] == "--vocal-timing-worker":
        request_path, result_path = map(Path, sys.argv[2:])
        request = json.loads(request_path.read_text(encoding="utf-8"))
        result_path.write_text(json.dumps(_run_vocal_timing_operation(request)), encoding="utf-8")
    else:
        build_app().launch(
            server_name="127.0.0.1",
            server_port=int(os.environ.get("BAND_LYRIC_SYNC_PORT", "7860")),
            inbrowser=os.environ.get("BAND_LYRIC_SYNC_OPEN_BROWSER", "1") != "0",
            show_error=True,
            allowed_paths=[str(DATA_ROOT)],
            **studio_launch_options(),
        )
