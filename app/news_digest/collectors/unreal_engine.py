from __future__ import annotations

import re

import httpx

from app.news_digest.collectors.base import DEFAULT_HEADERS, decode_response_text
from app.news_digest.collectors.rss_util import fetch_feed, parse_feed_articles
from app.news_digest.models import Article

_UE_KEYWORDS = (
    "unreal",
    "ue5",
    "ue 5",
    "epic games",
    "epic ",
    "虚幻引擎",
    "虚幻5",
    "metahuman",
    "nanite",
    "lumen",
    "niagara",
    "pcg",
    "3dgs",
    "gaussian splat",
    "ray tracing",
    "rendering",
    "simulation",
    "digital twin",
)

# 过滤非中/英文的小语种社区翻译帖（如西里尔/阿拉伯/土耳其等）
_NON_EN_ZH_RE = re.compile(
    r"[\u0400-\u04FF\u0600-\u06FF\u0100-\u017F\u0180-\u024F\u3040-\u30FF\uAC00-\uD7AF]"
)
_TUTORIAL_ID_RE = re.compile(
    r"dev\.epicgames\.com/community/learning/tutorials/([A-Za-z0-9]+)"
)


_NON_EN_ASCII_MARKERS = (
    " erstellen",
    " und ",
    " vom ",
    " zum ",
    " cz.",
    " agenci",
    " w ue",
    " nella ",
    " dans ",
    " pour ",
    " les ",
    " una ",
    " para ",
    " crear",
    " creare",
    " criando",
    " tworzenie",
    " creación",
    " agenti",
    " agentes",
    " parte ",
    " e agenti",
    " y agentes",
)


def _is_zh_or_en(title: str) -> bool:
    if _NON_EN_ZH_RE.search(title):
        return False
    cjk = sum(1 for ch in title if "\u4e00" <= ch <= "\u9fff")
    if cjk >= 2:
        return True
    # 带重音的拉丁字母视为非英文
    if any(ord(ch) > 127 for ch in title):
        return False
    lower = f" {title.lower()} "
    if any(marker in lower for marker in _NON_EN_ASCII_MARKERS):
        return False
    return True


def _tutorial_key(article: Article) -> str | None:
    title = article.title
    lower = title.lower()
    # 同一社区教程会发多语种帖，教程 ID 各不相同，按主题特征合并
    if "community tutorial" in lower or title.startswith("社区"):
        bits: list[str] = []
        if "c++" in lower:
            bits.append("cpp")
        if any(k in lower or k in title for k in ("plugin", "plug-in", "插件")):
            bits.append("plugin")
        if "canvas" in lower or "画布" in title:
            bits.append("canvas")
        if "5.9" in title:
            bits.append("ue59")
        if bits:
            return "community:" + "+".join(bits)
    blob = f"{article.snippet or ''} {article.url}"
    match = _TUTORIAL_ID_RE.search(blob)
    return match.group(1) if match else None


def _prefer_zh_then_en(article: Article) -> tuple[int, str]:
    cjk = sum(1 for ch in article.title if "\u4e00" <= ch <= "\u9fff")
    return (0 if cjk >= 2 else 1, article.title)


def _matches_ue(title: str) -> bool:
    lower = title.lower()
    return any(k in lower for k in _UE_KEYWORDS)


class Level80UECollector:
    source_id = "ue_80lv"
    source_name = "80 Level·UE/3D"
    FEED = "https://80.lv/feed"
    HOME = "https://80.lv/"

    def fetch(self, *, http: httpx.Client, lookback_hours: int) -> list[Article]:
        del lookback_hours
        items = fetch_feed(
            self.FEED,
            http=http,
            source_id=self.source_id,
            source_name=self.source_name,
            source_home_url=self.HOME,
            limit=30,
        )
        return [a for a in items if _matches_ue(a.title)][:12]


class CGChannelUECollector:
    source_id = "ue_cgchannel"
    source_name = "CG Channel·UE/渲染"
    FEED = "https://www.cgchannel.com/feed/"
    HOME = "https://www.cgchannel.com/"

    def fetch(self, *, http: httpx.Client, lookback_hours: int) -> list[Article]:
        del lookback_hours
        items = fetch_feed(
            self.FEED,
            http=http,
            source_id=self.source_id,
            source_name=self.source_name,
            source_home_url=self.HOME,
            limit=30,
        )
        return [a for a in items if _matches_ue(a.title)][:12]


class UnrealForumsCollector:
    source_id = "ue_forums"
    source_name = "Unreal Engine 官方社区"
    FEEDS = (
        "https://forums.unrealengine.com/c/general/10.rss",
        "https://forums.unrealengine.com/c/development-discussion/11.rss",
    )
    HOME = "https://forums.unrealengine.com/"

    def fetch(self, *, http: httpx.Client, lookback_hours: int) -> list[Article]:
        del lookback_hours
        out: list[Article] = []
        seen: set[str] = set()
        for feed in self.FEEDS:
            try:
                items = fetch_feed(
                    feed,
                    http=http,
                    source_id=self.source_id,
                    source_name=self.source_name,
                    source_home_url=self.HOME,
                    limit=20,
                    snippet_limit=2000,
                )
            except Exception:
                continue
            for a in items:
                if a.url in seen:
                    continue
                if not _is_zh_or_en(a.title):
                    continue
                if not _matches_ue(a.title):
                    continue
                seen.add(a.url)
                out.append(a)
        # 同一官方教程会有多语种转载：优先中文，其次英文，只留一条
        out.sort(key=_prefer_zh_then_en)
        deduped: list[Article] = []
        seen_tutorials: set[str] = set()
        for article in out:
            key = _tutorial_key(article)
            if key:
                if key in seen_tutorials:
                    continue
                seen_tutorials.add(key)
            deduped.append(article)
        return deduped[:12]


class OfficialUECollector:
    source_id = "ue_official"
    source_name = "Unreal Engine 官方"
    FEED = "https://www.unrealengine.com/rss"
    HOME = "https://www.unrealengine.com/"

    def fetch(self, *, http: httpx.Client, lookback_hours: int) -> list[Article]:
        del lookback_hours
        resp = http.get(self.FEED, headers=DEFAULT_HEADERS, follow_redirects=True, timeout=30.0)
        resp.raise_for_status()
        text = decode_response_text(resp)
        # 官方 Atom 偶发在 </feed> 后多出杂质，截到文档结束再解析
        end = text.find("</feed>")
        if end != -1:
            text = text[: end + len("</feed>")]
        items = parse_feed_articles(
            text,
            source_id=self.source_id,
            source_name=self.source_name,
            source_home_url=self.HOME,
            limit=20,
        )
        cleaned: list[Article] = []
        for article in items:
            title = re.sub(r"<[^>]+>", "", article.title)
            title = " ".join(title.split()).strip()
            if title:
                cleaned.append(article.model_copy(update={"title": title}))
        return cleaned
