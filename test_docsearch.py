"""
Search quality tests, including a recall regression set.

Search is the whole product here -- if an agent cannot find the right section
in one call, it falls back to reading the full corpus and the token saving
evaporates. So this is tested as a retrieval system, with a fixed set of
queries phrased the way a person actually asks, and a floor on how many of
them must land in the top result and in the top three.

Those numbers are a ratchet, not a target: raise the floor when the ranking
improves, never lower it to make a change pass.
"""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))

import docsearch
import mcp_server as srv

INDEX_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs", "index.json")

# (query, the section id that answers it). Every entry is a question the docs
# genuinely answer; several are here because they used to return nothing at all.
RECALL_SET = [
    ("как загрузить картинку", "upload-media"),
    ("подпись вебхука", "webhook-callback"),
    ("вебхуки не приходят", "webhook-callback"),
    ("проверить вебхук без генерации", "webhook-self-test-post-webhook-test"),
    ("бесплатная проверка цены", "dry-run-post-generateestimate"),
    ("как получить api ключ", "аутентификация"),
    ("ошибка 429", "лимиты-и-скоупы"),
    ("лимиты токена", "лимиты-и-скоупы"),
    ("почему списали деньги", "pre-charge-validation-и-коды-ошибок"),
    ("strict", "strict-mode-защита-от-лишних-списаний"),
    ("image_input video", "видео-модели-параметры-и-примеры"),
    ("оживить фото в видео", "видео-модели-параметры-и-примеры"),
    ("сохранить пиксели оригинала", "pixel-fidelity-при-редактировании-изображений"),
    ("тон бренда", "brand-voice-профиль-бренда-для-генераций"),
    ("сообщения из битрикс", "входящие-сообщения-inbox-bitrix24-и-другие-каналы"),
    ("как подключить mcp к cursor", "mcp-подключение-в-claude-и-chatgpt"),
]

MIN_TOP1 = 14  # of 16
MIN_TOP3 = 16  # of 16


class StemmerTests(unittest.TestCase):
    """The stemmer is applied to the index and to the query, so what matters
    is that inflected forms of one word collapse to one stem."""

    def assertSameStem(self, *words):
        stems = {docsearch.stem(w) for w in words}
        self.assertEqual(len(stems), 1, f"{words} -> {stems}")

    def test_noun_inflection_collapses(self):
        self.assertSameStem("баланс", "баланса", "балансе", "балансу")
        self.assertSameStem("вебхук", "вебхука", "вебхуки", "вебхуков")

    def test_four_letter_words_are_stemmed_too(self):
        """MIN_STEM used to be 4, which left 'цена'/'цены'/'цену' as three
        separate index terms -- 'бесплатная проверка цены' found nothing."""
        self.assertSameStem("цена", "цены", "цену")

    def test_identifiers_are_never_stemmed(self):
        for ident in ["image_input", "/generate", "minimax-h3", "429", "veo3_fast"]:
            self.assertEqual(docsearch.stem(ident), ident.lower())

    def test_russian_prose_is_not_treated_as_an_identifier(self):
        """A Russian word must not score an identifier hit off a placeholder
        inside a code sample -- `model:<ключ>` tokenizes to model + ключ, which
        is how the MCP-setup section used to outrank the auth section on
        'как получить api ключ'."""
        self.assertFalse(docsearch.looks_like_identifier("ключ"))
        self.assertTrue(docsearch.looks_like_identifier("callback_url"))
        self.assertTrue(docsearch.looks_like_identifier("balance"))

    def test_stopwords_are_dropped(self):
        self.assertEqual(docsearch.tokenize("как и для чего это"), [])


class IndexShapeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(INDEX_PATH, encoding="utf-8") as f:
            cls.index = json.load(f)

    def test_every_section_has_body_terms(self):
        """Indexing only the title and first paragraph is what made the index a
        table of contents pretending to be a search index."""
        for s in self.index["sections"]:
            self.assertGreater(len(s.get("terms", {})), 5, s["id"])

    def test_body_words_are_findable(self):
        """'баланс' appears in six section bodies and in no title or summary."""
        hits = [s["id"] for s in self.index["sections"] if any("баланс" in t for t in s.get("terms", {}))]
        self.assertGreaterEqual(len(hits), 4)

    def test_index_carries_a_snapshot_date(self):
        self.assertTrue(self.index.get("snapshot"))

    def test_synonym_keys_all_point_at_real_sections(self):
        path = os.path.join(os.path.dirname(INDEX_PATH), "synonyms.json")
        with open(path, encoding="utf-8") as f:
            synonyms = {k for k in json.load(f) if not k.startswith("_")}
        ids = {s["id"] for s in self.index["sections"]}
        self.assertEqual(synonyms - ids, set())


class RecallTests(unittest.TestCase):
    def _positions(self):
        out = {}
        for query, expected in RECALL_SET:
            ids = [r["id"] for r in srv.search_docs(query, 3)["results"]]
            out[query] = ids.index(expected) + 1 if expected in ids else 0
        return out

    def test_no_query_comes_back_empty(self):
        empty = [q for q, pos in self._positions().items() if pos == 0
                 and not srv.search_docs(q, 3)["results"]]
        self.assertEqual(empty, [], "queries returning nothing at all")

    def test_top1_recall_floor(self):
        positions = self._positions()
        hits = sum(1 for p in positions.values() if p == 1)
        misses = {q: p for q, p in positions.items() if p != 1}
        self.assertGreaterEqual(hits, MIN_TOP1, f"top-1 dropped to {hits}/{len(RECALL_SET)}: {misses}")

    def test_top3_recall_floor(self):
        positions = self._positions()
        hits = sum(1 for p in positions.values() if p > 0)
        misses = {q: p for q, p in positions.items() if p == 0}
        self.assertGreaterEqual(hits, MIN_TOP3, f"top-3 dropped to {hits}/{len(RECALL_SET)}: {misses}")

    def test_long_sections_do_not_win_by_being_long(self):
        """The video-models section is ~10k tokens and mentions balance,
        webhooks and limits in passing. Without length normalization it was the
        top hit for almost everything."""
        for query in ["подпись вебхука", "как получить api ключ", "ошибка 429"]:
            top = srv.search_docs(query, 1)["results"][0]["id"]
            self.assertNotEqual(top, "видео-модели-параметры-и-примеры", query)

    def test_gibberish_returns_a_hint_not_a_wrong_answer(self):
        out = srv.search_docs("йцукенгшщз")
        self.assertEqual(out["results"], [])
        self.assertIn("hint", out)


class EndpointLookupTests(unittest.TestCase):
    def test_finds_endpoints_by_path_fragment(self):
        for query, path in [("balance", "/balance"), ("upload", "/upload-media"),
                            ("статус генерации", "/generation/{id}/status")]:
            paths = [r["path"] for r in srv.find_endpoint(query, 3)["results"]]
            self.assertIn(path, paths, query)

    def test_endpoints_outside_the_reference_table_are_indexed(self):
        """Endpoint extraction used to key off the exact section title
        'Endpoint reference', so the inbox endpoints documented in their own
        section were invisible to find_endpoint."""
        paths = {e["path"] for e in srv.ENDPOINTS}
        self.assertTrue(any(p.startswith("/agent/") or "inbox" in p for p in paths), sorted(paths))

    def test_every_endpoint_has_a_method_and_a_section(self):
        for e in srv.ENDPOINTS:
            self.assertIn(e["method"], {"GET", "POST", "PUT", "PATCH", "DELETE"}, e)
            self.assertTrue(e.get("section"), e)


if __name__ == "__main__":
    unittest.main()
