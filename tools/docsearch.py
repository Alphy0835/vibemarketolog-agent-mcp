#!/usr/bin/env python3
"""
Shared search core for the split Agent API docs.

One module, three consumers -- tools/build_docs.py (builds the index),
tools/mcp_server.py and the docs-only tools/docs_server.py in the
vibemarketolog-docs repo (query it). Keeping tokenization in one place is
not tidiness for its own sake: an index built with one tokenizer and
queried with a slightly different one silently loses recall, and the loss
is invisible until someone notices a search that should have hit.

Why a stemmer at all. The corpus is Russian; the queries are Russian. Exact
token matching means "баланс" does not find "баланса", "подпись вебхука"
does not find "подписи вебхука", and "озвучка" does not find "озвучки" --
all of which are the *normal* way a person or a model phrases the question.
A full morphological analyser (pymorphy) would be better and would also be
a dependency; this is a deliberately small suffix stripper that covers
regular Russian noun/adjective inflection, which is what documentation
prose is made of. Identifiers (image_input, /balance, 429, minimax-h3) are
never stemmed -- they are matched literally.
"""
import math
import re

# Function words carry no retrieval signal and, left in, dominate the index:
# "на", "для", "как" appear in nearly every section.
STOPWORDS = {
    # ru
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как", "а", "то",
    "все", "она", "так", "его", "но", "да", "ты", "к", "у", "же", "вы", "за",
    "бы", "по", "только", "ее", "мне", "было", "вот", "от", "меня", "еще",
    "нет", "о", "из", "ему", "теперь", "когда", "даже", "ну", "вдруг", "ли",
    "если", "уже", "или", "ни", "быть", "был", "него", "до", "вас", "нибудь",
    "опять", "уж", "вам", "ведь", "там", "потом", "себя", "ничего", "ей",
    "может", "они", "тут", "где", "есть", "надо", "ней", "для", "мы", "тебя",
    "их", "чем", "была", "сам", "чтоб", "без", "будто", "чего", "раз", "тоже",
    "себе", "под", "будет", "ж", "тогда", "кто", "этот", "того", "потому",
    "этого", "какой", "совсем", "ним", "здесь", "этом", "один", "почти",
    "мой", "тем", "чтобы", "нее", "были", "куда", "зачем", "всех", "никогда",
    "можно", "при", "наконец", "два", "об", "другой", "хоть", "после", "над",
    "больше", "тот", "через", "эти", "нас", "про", "всего", "них", "какая",
    "много", "разве", "сказал", "три", "эту", "моя", "впрочем", "хорошо",
    "свою", "этой", "перед", "иногда", "лучше", "чуть", "том", "нельзя",
    "такой", "им", "более", "всегда", "конечно", "всю", "между", "это",
    "также", "нужно", "если", "либо", "него",
    # en
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are",
    "be", "with", "as", "by", "at", "from", "it", "this", "that", "you", "your",
    "we", "our", "can", "will", "not", "no", "if", "then", "than", "so", "but",
    "how", "what", "when", "which", "do", "does",
}

# Longest first -- "ями" must be tried before "ми" and "и", and the verb
# infinitives before the bare "ть". Verb forms matter more than they look:
# a person asks "как загрузить файл" and the section is titled "Загрузка" --
# without stripping "-ить" those two never meet.
_RU_ENDINGS = (
    "иями", "ованию", "ования", "ировать", "ить", "ать", "еть", "ять", "ыть",
    "уть", "ами", "ями", "ыми", "ими", "его", "ого", "ому", "ему", "ей", "ой",
    "ый", "ий", "ая", "яя", "ое", "ее", "ые", "ие", "ов", "ев", "ах", "ях",
    "ам", "ям", "ом", "ем", "ья", "ию", "ии", "ть",
    "у", "ю", "а", "я", "ы", "и", "е", "о", "ь",
)
# Shortest stem the suffix stripper is allowed to leave behind. 3, not 4:
# at 4, four-letter words keep their ending, so "цена" / "цены" / "цену" stay
# three unrelated index terms and "бесплатная проверка цены" finds nothing.
# Below 3 the stems stop being words at all and start colliding.
MIN_STEM = 3

# An identifier is anything with a digit, an underscore, a slash, a dot or a
# dash in it (image_input, /generate, minimax-h3, 429, application/json) plus
# anything not written in Cyrillic. Those are matched as-is.
_IDENTIFIER = re.compile(r"[\d_/.\-]")
_HAS_CYRILLIC = re.compile(r"[а-яё]")

TOKEN_RE = re.compile(r"[\w/.\-]+", re.UNICODE)


def looks_like_identifier(word):
    """True for things the API actually calls by name -- image_input,
    /generate, minimax-h3, 429, veo3_fast -- and for plain Latin words.
    False for ordinary Russian prose.

    Used to gate scoring against code samples. Without the gate, a Russian
    query word can score a full identifier hit off a placeholder inside an
    example (`model:<ключ>` tokenizes to `model` + `ключ`), which is how the
    MCP-setup section used to outrank the authentication section on
    "как получить api ключ".
    """
    w = word.lower()
    return bool(_IDENTIFIER.search(w)) or not _HAS_CYRILLIC.search(w)


def stem(word):
    """Crude but symmetric Russian suffix stripper. Applied identically at
    index time and at query time, so both sides always agree."""
    w = word.lower().replace("ё", "е")
    if looks_like_identifier(w):
        return w
    for ending in _RU_ENDINGS:
        if w.endswith(ending) and len(w) - len(ending) >= MIN_STEM:
            return w[: -len(ending)]
    return w


def tokenize(text, keep_stopwords=False):
    """Raw text -> list of stems, punctuation and function words dropped."""
    out = []
    for raw in TOKEN_RE.findall(text or ""):
        w = raw.lower().replace("ё", "е").strip(".,;:!?()[]{}\"'`")
        if len(w) < 2:
            continue
        if not keep_stopwords and w in STOPWORDS:
            continue
        out.append(stem(w))
    return out


def term_counts(text, top=220):
    """Body text -> {stem: count}, capped so index.json stays small enough to
    load on every server start without thinking about it."""
    counts = {}
    for t in tokenize(text):
        counts[t] = counts.get(t, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:top]
    return dict(ranked)


def _prefix_match(a, b):
    """Inflection the stemmer missed, or a user typing a shorter form:
    'вебхук' vs 'вебхуках', 'генер' vs 'генераци'. Requires >= 4 shared
    leading characters so short words can't match everything."""
    if a == b:
        return True
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    return len(short) >= 4 and long_.startswith(short)


# BM25 knobs. k1 caps how much repeating a term helps; b is how hard to punish
# a long section for merely being long.
BM25_K1 = 1.4
BM25_B = 0.75


def corpus_stats(sections):
    """Document frequency per term + average length, computed once from the
    loaded index.

    Without this, ranking is decided by section size: the video-models section
    is 10k tokens and mentions balance, webhooks, limits and errors in passing,
    so a raw term count puts it near the top of almost every query. Length
    normalization plus IDF is what makes a 600-token section that is *about*
    the question beat a 10k-token section that merely contains the word.
    """
    df, total_len = {}, 0
    for s in sections:
        terms = s.get("terms", {})
        total_len += sum(terms.values()) or 1
        for t in terms:
            df[t] = df.get(t, 0) + 1
    n = max(1, len(sections))
    return {"df": df, "n": n, "avg_len": total_len / n}


def _idf(term, stats):
    # Robertson/Sparck-Jones IDF, floored so a term present everywhere still
    # counts for a little rather than going negative.
    df = 0
    for t, count in stats["df"].items():
        if _prefix_match(term, t):
            df = max(df, count)
    n = stats["n"]
    return max(0.25, math.log(1 + (n - df + 0.5) / (df + 0.5)))


def score_section(section, q_stems, q_raw, stats):
    """How well one indexed section answers this query.

    Signals, strongest first: the title (a section named 'Upload media' is the
    answer to 'upload media'), an exact identifier, a curated keyword, then
    BM25 over the body. Every signal is scaled by the term's IDF, so matching
    on 'генерация' -- a word in all 19 sections -- is worth far less than
    matching on 'webhook_secret'.
    """
    title_stems = set(tokenize(section.get("title", "")))
    keyword_stems = set(tokenize(" ".join(section.get("keywords", []))))
    # Whole words inside each code ref, not raw substrings: a query for "video"
    # must not score a direct identifier hit just because some section mentions
    # `video_duration`. Splitting on non-word characters keeps `POST /generate`
    # findable as "generate" while leaving snake_case identifiers atomic.
    code_words = set()
    for c in section.get("code_refs", []):
        c = c.lower()
        code_words.add(c)
        code_words.update(w for w in re.split(r"[^\w]+", c) if w)
    # Curated synonyms (docs/synonyms.json) -- the one hand-maintained input to
    # the index. Generated keywords come from the platform's own wording, and
    # people do not always use it: the section titled "Аутентификация" never
    # says "как получить ключ", and the dry-run section says "без списания"
    # rather than "бесплатно". A short synonym list is the cheap, auditable fix.
    synonym_stems = set(tokenize(" ".join(section.get("synonyms", []))))
    body = section.get("terms", {})
    length = sum(body.values()) or 1
    norm = BM25_K1 * (1 - BM25_B + BM25_B * length / stats["avg_len"])

    score = 0.0
    matched = []
    for stem_, raw in zip(q_stems, q_raw):
        idf = _idf(stem_, stats)
        hit = False
        if any(_prefix_match(stem_, t) for t in title_stems):
            score += 6 * idf
            hit = True
        if any(_prefix_match(stem_, s) for s in synonym_stems):
            score += 5 * idf
            hit = True
        if looks_like_identifier(raw) and raw in code_words:
            score += 4 * idf
            hit = True
        if any(_prefix_match(stem_, k) for k in keyword_stems):
            score += 2 * idf
            hit = True
        tf = max((n for t, n in body.items() if _prefix_match(stem_, t)), default=0)
        if tf:
            score += idf * (tf * (BM25_K1 + 1)) / (tf + norm)
            hit = True
        if hit:
            matched.append(raw)
    # A section that answers every word of the question beats one that caught
    # a single term, even a rare one.
    if len(q_stems) > 1 and len(matched) > 1:
        score *= 1 + 0.35 * (len(matched) - 1)
    return score, matched


def search_sections(sections, query, limit=5, stats=None):
    """Ranked section hits. Returns [] when nothing matches -- the caller
    decides what hint to show."""
    q_raw = [w.lower() for w in TOKEN_RE.findall(query or "") if len(w) > 1 and w.lower() not in STOPWORDS]
    q_stems = [stem(w) for w in q_raw]
    if not q_stems:
        return []
    stats = stats or corpus_stats(sections)
    results = []
    for s in sections:
        score, matched = score_section(s, q_stems, q_raw, stats)
        if score > 0:
            results.append({
                "id": s["id"],
                "title": s["title"],
                "file": s["file"],
                "snippet": s.get("summary", ""),
                "matched": matched,
                "score": round(score, 2),
            })
    results.sort(key=lambda r: (-r["score"], r["id"]))
    return results[: max(1, int(limit or 5))]


def search_endpoints(endpoints, query, limit=5):
    """Ranked hits over the REST endpoint table."""
    q = (query or "").strip().lower()
    q_raw = [w.lower() for w in TOKEN_RE.findall(query or "") if len(w) > 1]
    q_stems = [stem(w) for w in q_raw]
    scored = []
    for e in endpoints:
        path_l = e.get("path", "").lower()
        desc_stems = set(tokenize(e.get("description", "")))
        score = 0
        if q and q in path_l:
            score += 6
        for raw, st in zip(q_raw, q_stems):
            if raw in path_l:
                score += 3
            if any(_prefix_match(st, d) for d in desc_stems):
                score += 1
            if raw == e.get("method", "").lower():
                score += 2
        if score > 0:
            scored.append((score, e))
    scored.sort(key=lambda x: (-x[0], x[1].get("path", "")))
    return [e for _, e in scored[: max(1, int(limit or 5))]]
