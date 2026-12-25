#!/usr/bin/env python3
"""
Rikka AI Radar (凛花每日 AI 开源情报局) V1.0 — Automated Intelligence Fetcher
Zero third-party dependencies (pure Python 3.9+ stdlib).
Runs via GitHub Actions at Beijing Time 08:00 / 16:00 / 00:00 (UTC 00:00 / 08:00 / 16:00).

Optional env vars (in GitHub Actions Secrets):
  GITHUB_TOKEN            - Provided automatically by GitHub Actions (raises API rate limit)
  RIKKA_TRANSLATE_KEY     - Optional OpenAI-compatible API key to auto-translate English blurbs to Chinese
  RIKKA_TRANSLATE_URL     - Optional base URL (default: https://api.deepseek.com/v1/chat/completions)
  RIKKA_TRANSLATE_MODEL   - Optional model name (default: deepseek-chat)
"""

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ARCHIVE_DIR = DATA_DIR / "snapshots"
CST = timezone(timedelta(hours=8))

UA = "Rikka-AI-Radar/1.0 (+https://poppypipopapolylrin-prog.github.io/rikka-ai-radar/)"

CATEGORY_RULES = [
    ("智能体 Agent", ["agent", "mcp", "workflow", "orchestrat", "autonomous", "claw", "tool-use", "multi-agent", "browser-use", "computer-use"]),
    ("大模型 LLM", ["llm", "gpt", "claude", "gemini", "deepseek", "qwen", "llama", "mistral", "reasoning", "moe", "transformer", "finetun", "rlhf"]),
    ("AI 编程", ["code", "coding", "ide", "copilot", "cursor", "dev", "compiler", "debug", "refactor", "swe-bench", "terminal", "cli"]),
    ("画图与视频", ["image", "video", "diffusion", "flux", "comfyui", "3d", "vision", "vlm", "multimodal", "ocr", "render", "sora", "veo", "kling"]),
    ("语音与音频", ["audio", "voice", "tts", "asr", "speech", "whisper", "music", "podcast", "realtime"]),
    ("本地部署与推理", ["ollama", "vllm", "gguf", "llama.cpp", "quantiz", "inference", "mlx", "onnx", "tensorrt", "edge", "local"]),
    ("知识库与 RAG", ["rag", "vector", "embedding", "memory", "knowledge", "search", "retrieval", "pdf", "markdown"]),
]


def http_get(url: str, headers: dict = None, timeout: int = 18) -> str:
    hdrs = {"User-Agent": UA, "Accept": "application/json, application/xml, text/xml, */*"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def clean_text(text: str, max_len: int = 240) -> str:
    s = re.sub(r"<[^>]+>", " ", text or "")
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > max_len:
        s = s[: max_len - 1].rstrip() + "…"
    return s


def classify_tags(text: str, extra_tags=None) -> list:
    low = (text or "").lower()
    if extra_tags:
        low += " " + " ".join(str(x).lower() for x in extra_tags)
    matched = []
    for label, kws in CATEGORY_RULES:
        if any(kw in low for kw in kws):
            matched.append(label)
        if len(matched) >= 2:
            break
    return matched or ["AI 综合"]


def fetch_github_ai() -> list:
    headers = {"Accept": "application/vnd.github+json"}
    gh_token = os.environ.get("GITHUB_TOKEN", "").strip()
    if gh_token:
        headers["Authorization"] = f"Bearer {gh_token}"

    now_utc = datetime.now(timezone.utc)
    since_14d = (now_utc - timedelta(days=14)).strftime("%Y-%m-%d")
    since_7d = (now_utc - timedelta(days=7)).strftime("%Y-%m-%d")

    queries = [
        f"topic:ai created:>{since_14d}",
        f"(llm OR agent OR ai-agent OR mcp) pushed:>{since_7d} stars:>800",
    ]
    seen = {}
    for idx, q in enumerate(queries):
        url = "https://api.github.com/search/repositories?" + urllib.parse.urlencode({
            "q": q,
            "sort": "stars" if idx == 0 else "updated",
            "order": "desc",
            "per_page": 10,
        })
        try:
            data = json.loads(http_get(url, headers=headers))
            for repo in data.get("items", []):
                full_name = repo.get("full_name", "")
                if not full_name or full_name in seen:
                    continue
                desc = clean_text(repo.get("description") or "开源 AI 项目（暂无英文简介）", 220)
                topics = repo.get("topics") or []
                stars = int(repo.get("stargazers_count") or 0)
                is_new = (repo.get("created_at") or "")[:10] >= since_14d
                highlights = []
                if is_new:
                    highlights.append("近期新晋爆款")
                if stars >= 10000:
                    highlights.append("万星热门")
                elif stars >= 1000:
                    highlights.append("千星精选")
                lic = (repo.get("license") or {}).get("spdx_id") or ""
                if lic and lic != "NOASSERTION":
                    highlights.append(lic)
                seen[full_name] = {
                    "id": f"gh:{full_name}",
                    "section": "github",
                    "title": full_name,
                    "url": repo.get("html_url", ""),
                    "summary": desc,
                    "summaryZh": "",
                    "tags": classify_tags(f"{full_name} {desc}", topics),
                    "highlights": highlights[:3],
                    "metric": f"★ {stars:,}",
                    "metricVal": stars,
                    "lang": repo.get("language") or "Multi",
                    "source": "GitHub",
                    "publishedAt": (repo.get("pushed_at") or repo.get("created_at") or "")[:19].replace("T", " "),
                }
        except Exception as e:
            print(f"[warn] GitHub query failed: {e}")

    items = sorted(seen.values(), key=lambda x: x["metricVal"], reverse=True)
    return items[:14]


def fetch_hf_models() -> list:
    out = []
    try:
        url = "https://huggingface.co/api/models?sort=trendingScore&direction=-1&limit=10"
        arr = json.loads(http_get(url))
        for m in arr:
            mid = m.get("id", "")
            if not mid:
                continue
            pipe = m.get("pipeline_tag") or "foundation-model"
            likes = int(m.get("likes") or 0)
            dls = int(m.get("downloads") or 0)
            tags_raw = m.get("tags") or []
            desc = f"Hugging Face 热门趋势模型 · 任务类型：{pipe} · 近期下载 {dls:,} 次"
            out.append({
                "id": f"hf-m:{mid}",
                "section": "models",
                "title": mid,
                "url": f"https://huggingface.co/{mid}",
                "summary": desc,
                "summaryZh": desc,
                "tags": classify_tags(f"{mid} {pipe}", tags_raw[:8]),
                "highlights": ["开源模型", pipe],
                "metric": f"♥ {likes:,}",
                "metricVal": likes,
                "lang": "HF Model",
                "source": "Hugging Face",
                "publishedAt": (m.get("createdAt") or "")[:19].replace("T", " "),
            })
    except Exception as e:
        print(f"[warn] HF models failed: {e}")
    return out


def fetch_hf_papers() -> list:
    out = []
    try:
        url = "https://huggingface.co/api/daily_papers?limit=8"
        arr = json.loads(http_get(url))
        for entry in arr:
            p = entry.get("paper") or {}
            pid = p.get("id", "")
            title = clean_text(entry.get("title") or p.get("title") or "", 160)
            if not pid or not title:
                continue
            summary = clean_text(entry.get("summary") or p.get("summary") or "", 230)
            upvotes = int(p.get("upvotes") or 0)
            out.append({
                "id": f"hf-p:{pid}",
                "section": "models",
                "title": title,
                "url": f"https://huggingface.co/papers/{pid}",
                "summary": summary,
                "summaryZh": "",
                "tags": classify_tags(f"{title} {summary}"),
                "highlights": ["每日论文", f"arXiv:{pid}"],
                "metric": f"▲ {upvotes}",
                "metricVal": upvotes,
                "lang": "Paper",
                "source": "HF Papers",
                "publishedAt": (entry.get("publishedAt") or "")[:19].replace("T", " "),
            })
    except Exception as e:
        print(f"[warn] HF papers failed: {e}")
    return out


def fetch_hn_ai() -> list:
    out = []
    try:
        url = (
            "https://hn.algolia.com/api/v1/search_by_date?"
            + urllib.parse.urlencode({
                "query": "AI OR LLM OR OpenAI OR Claude OR Gemini OR DeepSeek OR Qwen",
                "tags": "story",
                "numericFilters": "points>80",
                "hitsPerPage": 10,
            })
        )
        data = json.loads(http_get(url))
        for hit in data.get("hits", []):
            title = clean_text(hit.get("title") or "", 160)
            if not title:
                continue
            oid = hit.get("objectID", "")
            link = hit.get("url") or f"https://news.ycombinator.com/item?id={oid}"
            pts = int(hit.get("points") or 0)
            cmts = int(hit.get("num_comments") or 0)
            out.append({
                "id": f"hn:{oid}",
                "section": "news",
                "title": title,
                "url": link,
                "summary": f"Hacker News 极客高赞讨论（{pts} 赞 · {cmts} 条热议评论）",
                "summaryZh": "",
                "tags": classify_tags(title),
                "highlights": ["极客热议", f"{cmts} 评论"],
                "metric": f"▲ {pts}",
                "metricVal": pts,
                "lang": "HN",
                "source": "Hacker News",
                "publishedAt": (hit.get("created_at") or "")[:19].replace("T", " "),
            })
    except Exception as e:
        print(f"[warn] HN AI failed: {e}")
    return out


def fetch_rss_feed(feed_url: str, source_name: str, limit: int = 5) -> list:
    out = []
    try:
        xml_txt = http_get(feed_url)
        root = ET.fromstring(xml_txt)
        items = root.findall(".//item")
        for it in items[:limit]:
            title = clean_text(it.findtext("title") or "", 160)
            link = (it.findtext("link") or "").strip()
            desc = clean_text(it.findtext("description") or "", 220)
            pub = (it.findtext("pubDate") or "").strip()
            if not title or not link:
                continue
            out.append({
                "id": f"rss:{source_name}:{hash(link) & 0xFFFFFFFF:x}",
                "section": "news",
                "title": title,
                "url": link,
                "summary": desc or f"{source_name} 官方最新动态发布",
                "summaryZh": "",
                "tags": classify_tags(f"{title} {desc}"),
                "highlights": ["官方博客", source_name],
                "metric": "OFFICIAL",
                "metricVal": 0,
                "lang": "Blog",
                "source": source_name,
                "publishedAt": pub[:25],
            })
    except Exception as e:
        print(f"[warn] RSS {source_name} failed: {e}")
    return out


def maybe_translate_items(items: list):
    """Optional: if user sets RIKKA_TRANSLATE_KEY in GitHub Secrets, translate English summaries to concise Chinese."""
    api_key = os.environ.get("RIKKA_TRANSLATE_KEY", "").strip()
    if not api_key:
        return False
    api_url = os.environ.get("RIKKA_TRANSLATE_URL", "https://api.deepseek.com/v1/chat/completions").strip()
    model = os.environ.get("RIKKA_TRANSLATE_MODEL", "deepseek-chat").strip()
    todo = [it for it in items if not it.get("summaryZh") and it.get("summary")][:20]
    if not todo:
        return False
    prompt_lines = [f"{i}. [{it['title']}] {it['summary']}" for i, it in enumerate(todo)]
    payload = json.dumps({
        "model": model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": "你是技术情报编辑。请把每条英文 AI 项目/新闻简介翻译成一句精炼通俗的中文（每条35字以内），严格返回 JSON 数组，长度与输入一致，不要输出任何额外文字。"},
            {"role": "user", "content": "\n".join(prompt_lines)},
        ],
    }).encode("utf-8")
    try:
        req = urllib.request.Request(
            api_url,
            data=payload,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json", "User-Agent": UA},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        content = res["choices"][0]["message"]["content"].strip()
        m = re.search(r"\[[\s\S]*\]", content)
        if m:
            arr = json.loads(m.group(0))
            for it, zh in zip(todo, arr):
                if isinstance(zh, str) and zh.strip():
                    it["summaryZh"] = zh.strip()
            return True
    except Exception as e:
        print(f"[warn] Optional translation skipped: {e}")
    return False


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)

    now_cst = datetime.now(CST)
    slot_hour = now_cst.hour
    slot_label = "早报 (08:00)" if slot_hour < 12 else ("午后报 (16:00)" if slot_hour < 20 else "零点报 (00:00)")

    gh = fetch_github_ai()
    hf_models = fetch_hf_models()
    hf_papers = fetch_hf_papers()
    hn = fetch_hn_ai()
    blogs = (
        fetch_rss_feed("https://openai.com/news/rss.xml", "OpenAI", 4)
        + fetch_rss_feed("https://deepmind.google/blog/rss.xml", "Google DeepMind", 4)
        + fetch_rss_feed("https://huggingface.co/blog/feed.xml", "Hugging Face Blog", 4)
    )

    all_items = gh + hf_models + hf_papers + blogs + hn
    translated = maybe_translate_items(all_items)

    snap_id = now_cst.strftime("%Y-%m-%d_%H%M")
    payload = {
        "version": "V1.0",
        "snapshotId": snap_id,
        "updatedAtCst": now_cst.strftime("%Y-%m-%d %H:%M:%S CST"),
        "dateCst": now_cst.strftime("%Y-%m-%d"),
        "slotLabel": slot_label,
        "scheduleDesc": "每日 08:00 / 16:00 / 00:00 (北京时间) 自动刷新",
        "autoTranslated": translated,
        "counts": {
            "total": len(all_items),
            "github": len(gh),
            "models": len(hf_models) + len(hf_papers),
            "news": len(blogs) + len(hn),
        },
        "items": all_items,
    }

    (DATA_DIR / "latest.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (ARCHIVE_DIR / f"{snap_id}.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    # Maintain rolling 24-snapshot archive index
    arch_path = DATA_DIR / "archive.json"
    archive = []
    if arch_path.exists():
        try:
            archive = json.loads(arch_path.read_text(encoding="utf-8"))
        except Exception:
            archive = []
    archive = [a for a in archive if a.get("snapshotId") != snap_id]
    archive.insert(0, {
        "snapshotId": snap_id,
        "updatedAtCst": payload["updatedAtCst"],
        "slotLabel": slot_label,
        "total": len(all_items),
        "file": f"data/snapshots/{snap_id}.json",
    })
    archive = archive[:24]
    arch_path.write_text(json.dumps(archive, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Saved {len(all_items)} items -> data/latest.json ({payload['updatedAtCst']})")


if __name__ == "__main__":
    main()
