from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

import httpx

from app.news_digest.models import Article

logger = logging.getLogger(__name__)

_MIN_SUMMARY_CJK = 48
_FALLBACK_MARK = "相关进展，详见原文"


def _flatten_content(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw.strip()
    if isinstance(raw, list):
        parts: list[str] = []
        for item in raw:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
        return "".join(parts).strip()
    if isinstance(raw, dict):
        return str(raw.get("text") or raw.get("content") or "").strip()
    return str(raw).strip()


_THINKING_MARKERS = (
    "here's a thinking process",
    "thinking process",
    "用户希望我",
    "让我仔细",
    "让我再读",
    "让我再次",
    "让我思考",
    "让我统计",
    "首先，我需要",
    "我需要阅读",
    "字数检查",
    "我为您提供以下",
    "用户要求“",
    "不要编造正文",
    "正文被截断",
)


def _looks_like_thinking(text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return False
    lower = s.lower()
    hits = sum(1 for marker in _THINKING_MARKERS if marker in lower or marker in s)
    if hits >= 1 and (
        "让我" in s
        or "用户希望" in s
        or "thinking" in lower
        or "首先，我需要" in s
        or "字数" in s
    ):
        return True
    if hits >= 2:
        return True
    # 正常摘要不会写成超长推理稿
    if len(s) > 700 and _cjk_count(s) > 320:
        return True
    return False


def _strip_model_preamble(text: str) -> str:
    s = (text or "").strip()
    s = re.sub(r"^```(?:\w+)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s).strip()
    s = re.sub(
        r"^(?:作为资讯编辑[，,]?)?(?:我为您提供以下)?(?:智能阅读总结|AI阅读总结)[:：]\s*",
        "",
        s,
    )
    s = re.sub(r"^AI阅读[:：]\s*", "", s)
    return s.strip()


def _message_answer(msg: dict[str, Any]) -> str:
    # 只采用最终 content。reasoning 里是思考过程，不能发到群里。
    text = _strip_model_preamble(_flatten_content(msg.get("content")))
    if text and text.lower() != "none" and not _looks_like_thinking(text):
        return text
    return ""


def _chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    http: httpx.Client,
    temperature: float = 0.3,
    retries: int = 4,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    last_exc: Exception | None = None
    # 始终排除 reasoning，避免把思考过程写进卡片
    payload_variants: list[dict[str, Any]] = [
        {"reasoning": {"exclude": True, "effort": "none"}},
        {"reasoning": {"exclude": True}},
        {"reasoning": {"exclude": True, "effort": "none"}},
        {"reasoning": {"exclude": True}},
    ]
    for attempt in range(1, retries + 1):
        try:
            body: dict[str, Any] = {
                "model": model,
                "messages": [
                    {
                        "role": "system",
                        "content": "直接用中文给出最终答案，不要输出思考过程、步骤说明或英文解释。",
                    },
                    {"role": "user", "content": prompt},
                ],
                "temperature": temperature,
                # 推理模型会先写 thinking；默认上限过小会导致 content 为空
                "max_tokens": 4096,
            }
            body.update(payload_variants[(attempt - 1) % len(payload_variants)])
            resp = http.post(
                url,
                headers={"Authorization": f"Bearer {api_key}"},
                json=body,
            )
            if resp.status_code in {429, 500, 502, 503, 504}:
                raise httpx.HTTPStatusError(
                    f"transient {resp.status_code}",
                    request=resp.request,
                    response=resp,
                )
            resp.raise_for_status()
            data = resp.json()
            if data.get("error"):
                raise RuntimeError(f"llm error: {data['error']}")
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError(f"no choices in response: {str(data)[:200]}")
            msg = choices[0].get("message") or {}
            text = _message_answer(msg)
            if not text or text.lower() == "none":
                raise RuntimeError("empty model content")
            if _looks_like_thinking(text):
                raise RuntimeError("model returned thinking process")
            return text
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            logger.warning("LLM attempt %s/%s failed: %s", attempt, retries, exc)
            if attempt < retries:
                wait = 4.0 * attempt if "429" in str(exc) else 1.5 * attempt
                time.sleep(wait)
    assert last_exc is not None
    raise last_exc


def generate_insight(
    items: list[Article],
    *,
    base_url: str,
    api_key: str,
    model: str,
    http: httpx.Client | None = None,
    timeout: float = 60.0,
    channel: str = "news",
) -> str:
    if not items:
        raise ValueError("no items for insight")
    owns = http is None
    client = http or httpx.Client(timeout=timeout)
    try:
        lines = [
            f"- {a.title}（{a.source_name}"
            + (f"，分{a.importance_score}" if a.importance_score is not None else "")
            + "）"
            for a in items
        ]
        if channel == "tech":
            prompt = (
                "你是 Physical AI 技术情报编辑。根据下列技术/研究资讯，"
                "用中文写一段「今日技术看点」（120～200 字），分别点到物理 AI 与虚幻引擎两栏里的进展，"
                "侧重世界模型、VLA、仿真训练、数字孪生、虚幻引擎（UE5）、开源与论文突破。"
                "不要编造条目中未出现的公司名或数字，不要夹杂英文单词。\n\n"
                + "\n".join(lines)
            )
        else:
            prompt = (
                "你是 Physical AI 行业分析助手。根据下列行业资讯，"
                "用中文写一段「今日资讯看点」（100～180 字），侧重融资、产品、商业化与产业趋势。"
                "不要编造条目中未出现的公司名或数字，不要夹杂英文单词。\n\n"
                + "\n".join(lines)
            )
        return _chat_completion(
            base_url=base_url,
            api_key=api_key,
            model=model,
            prompt=prompt,
            http=client,
            temperature=0.4,
        )
    finally:
        if owns:
            client.close()


def build_insight(
    items: list[Article],
    *,
    base_url: str,
    api_key: str,
    model: str,
    http: httpx.Client | None = None,
    channel: str = "news",
) -> str | None:
    try:
        text = generate_insight(
            items,
            base_url=base_url,
            api_key=api_key,
            model=model,
            http=http,
            channel=channel,
        )
        return _cleanup_insight(text)
    except Exception:
        logger.exception("insight generation failed")
        return None


def _cleanup_insight(text: str) -> str:
    cleaned = (text or "").strip()
    cleaned = re.sub(r"^[【\[]?今日[\u4e00-\u9fff]{0,8}看点[】\]]?[:：]?\s*", "", cleaned)
    if _looks_like_thinking(cleaned):
        raise ValueError("insight looks like thinking process")
    # 去掉模型偶发夹带的英文收尾
    cleaned = re.sub(r"[，,;；]?\s*overall[，,：:].*$", "", cleaned, flags=re.I).strip()
    return cleaned


def _extract_json_array(text: str) -> list[Any]:
    text = text.strip()
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass
    match = re.search(r"\[[\s\S]*\]", text)
    if not match:
        raise ValueError("no JSON array in model response")
    data = json.loads(match.group(0))
    if not isinstance(data, list):
        raise ValueError("parsed JSON is not a list")
    return data


def _looks_truncated(snippet: str) -> bool:
    s = snippet.strip()
    if not s:
        return False
    # 站点列表页常见截断标记
    if re.search(r"(…|\.{2,}|……|。。。)\s*$", s):
        return True
    return False


def _cjk_ratio(text: str) -> float:
    stripped = text.strip()
    if not stripped:
        return 0.0
    cjk = sum(1 for ch in stripped if "\u4e00" <= ch <= "\u9fff")
    return cjk / len(stripped)


def _needs_chinese_snippet(article: Article) -> bool:
    """缺失、截断、过短或主要为英文的摘要都需要 AI 转成中文。"""
    current = (article.snippet or "").strip()
    if not current:
        return True
    if _looks_truncated(current):
        return True
    if _cjk_ratio(current) < 0.12:
        return True
    if _cjk_count(current) < _MIN_SUMMARY_CJK:
        return True
    if _looks_like_thinking(current):
        return True
    if re.search(r"Read full topic|1 post\s*-\s*1 participant|https?://\S+", current, flags=re.I):
        return True
    return False


def generate_snippets(
    items: list[Article],
    *,
    base_url: str,
    api_key: str,
    model: str,
    http: httpx.Client | None = None,
    timeout: float = 60.0,
    mode: str = "write",
) -> list[str]:
    if not items:
        return []
    owns = http is None
    client = http or httpx.Client(timeout=timeout)
    try:
        numbered = "\n".join(
            f"{i + 1}. {a.title}（{a.source_name}）"
            + (f"\n   现有摘要：{a.snippet}" if a.snippet else "")
            for i, a in enumerate(items)
        )
        if mode == "complete":
            prompt = (
                "下列资讯已有摘要，但可能被截断或不完整，或含英文需转中文。"
                "请在保留原意的基础上把每条摘要补充完整，写成通顺的中文（可到 80～150 字），"
                "不要无故缩短，句末不要使用省略号，不要编造未出现的公司名或精确数字。"
                "只返回 JSON 字符串数组，长度与条目数一致，不要其它说明。\n\n"
                + numbered
            )
        else:
            prompt = (
                "为下列每条资讯写一段完整中文摘要（120～220 字，3～4 句），便于在群消息里阅读。"
                "若标题为英文请翻译后概括。只根据标题和已有摘要合理概括，不要编造具体融资额/日期等精确数字，"
                "不要写成一句话，句末不要省略号。只返回 JSON 字符串数组，长度与条目数一致，不要其它说明。\n\n"
                + numbered
            )
        content = _chat_completion(
            base_url=base_url,
            api_key=api_key,
            model=model,
            prompt=prompt,
            http=client,
        )
        arr = _extract_json_array(content)
        if len(arr) != len(items):
            raise ValueError(f"snippet count mismatch: got {len(arr)} want {len(items)}")
        return [str(x).strip() for x in arr]
    finally:
        if owns:
            client.close()


def _cjk_count(text: str) -> int:
    return sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")


def _usable_chinese_summary(text: str) -> bool:
    s = (text or "").strip()
    if not s or _FALLBACK_MARK in s:
        return False
    if _looks_like_thinking(s):
        return False
    if _looks_truncated(s):
        return False
    if _cjk_ratio(s) < 0.25:
        return False
    return _cjk_count(s) >= _MIN_SUMMARY_CJK


def _normalize_ai_read(text: str) -> str:
    text = _strip_model_preamble(text)
    if not text or text.lower() == "none":
        raise ValueError("empty ai read text")
    if _looks_like_thinking(text):
        raise ValueError("ai read looks like thinking process")
    if not text.startswith("AI阅读"):
        text = f"AI阅读：{text}"
    text = re.sub(r"(…|\.{2,}|……)\s*$", "", text).rstrip("，,;；") + "。"
    text = re.sub(r"。{2,}$", "。", text)
    if not _usable_chinese_summary(text):
        raise ValueError(f"ai read too short or not Chinese: {text[:80]}")
    return text


def summarize_article_body(
    *,
    title: str,
    source_name: str,
    body: str,
    base_url: str,
    api_key: str,
    model: str,
    http: httpx.Client | None = None,
    timeout: float = 90.0,
) -> str:
    owns = http is None
    client = http or httpx.Client(timeout=timeout)
    try:
        prompt = (
            "你是资讯编辑。请阅读下列文章正文，用中文写一段「智能阅读总结」（140～240 字，3～5 句）。"
            "若正文为英文或其它语言，请先理解再翻译为中文总结。"
            "按顺序写清：发生了什么、关键细节（公司/产品/数据仅限正文出现的）、对 Physical AI 或产业的意义。"
            "只依据正文，不要编造正文未出现的公司名、数字或结论。"
            "不要写成一句话，总结必须完整收尾，句末不要使用省略号。\n\n"
            f"标题：{title}\n来源：{source_name}\n\n正文：\n{body[:3500]}"
        )
        text = _chat_completion(
            base_url=base_url,
            api_key=api_key,
            model=model,
            prompt=prompt,
            http=client,
        )
        return _normalize_ai_read(text)
    finally:
        if owns:
            client.close()


def translate_snippet_to_chinese(
    article: Article,
    *,
    base_url: str,
    api_key: str,
    model: str,
    http: httpx.Client | None = None,
    timeout: float = 60.0,
) -> str:
    owns = http is None
    client = http or httpx.Client(timeout=timeout)
    try:
        prompt = (
            "你是资讯编辑。下列条目为英文或其它非中文资讯，请根据标题与摘要片段，"
            "写一段中文「AI阅读」总结（140～240 字，3～5 句），准确翻译并概括核心信息。"
            "按顺序写清：发生了什么、关键细节、对 Physical AI 或产业的意义。"
            "不要编造未出现的数字或公司名，不要写成一句话，句末不要使用省略号。\n\n"
            f"标题：{article.title}\n来源：{article.source_name}\n"
            f"摘要片段：{(article.snippet or '').strip() or '（无）'}"
        )
        text = _chat_completion(
            base_url=base_url,
            api_key=api_key,
            model=model,
            prompt=prompt,
            http=client,
        )
        return _normalize_ai_read(text)
    finally:
        if owns:
            client.close()


def _fallback_snippet(article: Article) -> str:
    original = (article.snippet or "").strip()
    if original and _cjk_ratio(original) >= 0.12:
        cleaned = re.sub(r"(…|\.{2,}|……)\s*$", "", original).rstrip("，,;；")
        if cleaned:
            if not cleaned.endswith(("。", "！", "？", ".", "!", "?")):
                cleaned += "。"
            return cleaned
    title = article.title.strip()
    return f"《{title}》已发布相关进展，请打开原文查看完整内容。"


def _ai_read_one(
    article: Article,
    *,
    base_url: str,
    api_key: str,
    model: str,
    http: httpx.Client,
) -> tuple[str | None, str]:
    """返回 (摘要, 来源标记)。失败返回 (None, reason)。"""
    from app.news_digest.article_reader import fetch_article_text

    body = fetch_article_text(article.url, http=http)
    if len(body) < 60:
        return None, f"body_too_short:{len(body)}"
    try:
        text = summarize_article_body(
            title=article.title,
            source_name=article.source_name,
            body=body,
            base_url=base_url,
            api_key=api_key,
            model=model,
            http=http,
        )
        return text, "ai_read"
    except Exception as exc:  # noqa: BLE001
        return None, f"ai_read_fail:{exc}"


def enrich_snippets(
    items: list[Article],
    *,
    base_url: str,
    api_key: str,
    model: str,
    http: httpx.Client | None = None,
) -> list[Article]:
    """英文/缺失/截断摘要一律 AI 阅读或翻译为中文；中文完整摘要保留。"""
    if not items:
        return items

    result = list(items)
    can_llm = bool(base_url and api_key and model)
    owns_http = http is None
    client = http or httpx.Client(timeout=180.0, follow_redirects=True)

    try:
        for i, article in enumerate(result):
            current = (article.snippet or "").strip()
            if current and not _needs_chinese_snippet(article):
                logger.info("snippet[%s] kept existing Chinese summary", i + 1)
                continue

            reason = "english" if current and _cjk_ratio(current) < 0.12 else (
                "missing" if not current else "truncated"
            )
            if not can_llm:
                logger.warning("snippet[%s] skip AI (%s): no LLM credentials", i + 1, reason)
                continue

            # 优先读正文做完整中文总结，避免只翻译 RSS 短摘录导致摘要变短
            text, how = _ai_read_one(
                article,
                base_url=base_url,
                api_key=api_key,
                model=model,
                http=client,
            )
            if text and _usable_chinese_summary(text):
                logger.info("snippet[%s] %s via %s", i + 1, reason, how)
                result[i] = article.model_copy(update={"snippet": text})
                continue

            logger.warning("snippet[%s] AI read failed (%s): %s", i + 1, reason, how)

            if current:
                try:
                    text3 = translate_snippet_to_chinese(
                        article,
                        base_url=base_url,
                        api_key=api_key,
                        model=model,
                        http=client,
                    )
                    if text3 and _usable_chinese_summary(text3):
                        result[i] = article.model_copy(update={"snippet": text3})
                        logger.info("snippet[%s] translated via snippet_llm", i + 1)
                        continue
                except Exception:
                    logger.exception("snippet[%s] snippet translate failed", i + 1)

            try:
                snippets = generate_snippets(
                    [article],
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    http=client,
                    mode="write",
                )
                text2 = (snippets[0] if snippets else "").strip()
                if text2:
                    normalized = _normalize_ai_read(text2)
                    result[i] = article.model_copy(update={"snippet": normalized})
                    logger.info("snippet[%s] filled via title_llm", i + 1)
                    continue
            except Exception:
                logger.exception("snippet[%s] title_llm failed", i + 1)

        originals = {(a.url, a.title): (a.snippet or "").strip() for a in items}
        filled: list[Article] = []
        for idx, article in enumerate(result, start=1):
            text = (article.snippet or "").strip()
            original = originals.get((article.url, article.title), "")
            if _usable_chinese_summary(text):
                filled.append(article.model_copy(update={"snippet": text}))
                continue
            if (
                original
                and _cjk_ratio(original) >= 0.12
                and _cjk_count(original) >= 20
                and not _looks_like_thinking(original)
                and not re.search(r"Read full topic|https?://\S+", original, flags=re.I)
            ):
                text = original
                logger.warning("snippet[%s] kept original Chinese summary after AI miss", idx)
            elif not text:
                text = _fallback_snippet(article)
                logger.warning("snippet[%s] using fallback placeholder", idx)
            elif _cjk_ratio(text) < 0.12:
                # LLM 失败时不要把英文原文推到群里，但保留标题全文，避免只剩一句占位
                text = _fallback_snippet(article)
                logger.warning("snippet[%s] English snippet replaced with Chinese fallback", idx)
            elif _looks_truncated(text):
                text = re.sub(r"(…|\.{2,}|……)\s*$", "", text).rstrip("，,;；")
                if text and not text.endswith(("。", "！", "？", ".", "!", "?")):
                    text += "。"
                logger.warning("snippet[%s] still truncated after AI; cleaned ellipsis", idx)
            filled.append(article.model_copy(update={"snippet": text}))
        return filled
    finally:
        if owns_http:
            client.close()
