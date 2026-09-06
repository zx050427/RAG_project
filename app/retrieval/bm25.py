"""BM25 关键词检索。"""

import math
import re
from collections import Counter, defaultdict

_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_WORD_RE = re.compile(r"[a-zA-Z0-9_]+")
_STOPWORDS = frozenset(
    {
        "的", "了", "吗", "呢", "啊", "吧", "呀", "是", "在", "和",
        "与", "或", "我", "你", "他", "她", "它", "们", "这", "那",
        "什么", "怎么", "如何", "怎样", "请", "问", "一个", "这个", "那个",
    }
)


def _tokenize(text: str) -> list[str]:
    """把文本切成词;中文额外生成单字 + 二元组,提升关键词命中率。"""
    text = text.lower()
    tokens = [t for t in _WORD_RE.findall(text) if t not in _STOPWORDS]
    for segment in _CJK_RE.findall(text):
        tokens.append(segment)
        tokens.extend(ch for ch in segment if ch not in _STOPWORDS)
        if len(segment) > 1:
            tokens.extend(
                bigram
                for i in range(len(segment) - 1)
                if (bigram := segment[i : i + 2]) not in _STOPWORDS
            )
    return tokens


class BM25Index:
    """极简 BM25 打分器:无需第三方依赖,便于阅读与测试。"""

    def __init__(
        self,
        documents: list[str],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        tokenized_docs = [_tokenize(doc) for doc in documents]
        self.doc_lengths = [len(tokens) for tokens in tokenized_docs]
        self.avg_doc_length = (
            sum(self.doc_lengths) / len(documents) if documents else 0.0
        )
        self.k1 = k1
        self.b = b

        doc_freq: Counter[str] = Counter()
        for tokens in tokenized_docs:
            doc_freq.update(set(tokens))
        self.doc_freq = doc_freq
        n_docs = max(len(documents), 1)
        self.idf = {
            token: math.log(1 + (n_docs - freq + 0.5) / (freq + 0.5))
            for token, freq in doc_freq.items()
        }
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for idx, tokens in enumerate(tokenized_docs):
            for token, tf in Counter(tokens).items():
                self.postings[token].append((idx, tf))

    def search(self, query: str, k: int = 3) -> list[tuple[int, float]]:
        """返回 [(文档下标, BM25 分数)],按分数从高到低。"""
        query_tokens = _tokenize(query)
        query_freq = Counter(query_tokens)
        doc_scores: dict[int, float] = defaultdict(float)

        for token, qf in query_freq.items():
            if token not in self.postings:
                continue
            idf = self.idf[token]
            for idx, tf in self.postings[token]:
                doc_len = self.doc_lengths[idx]
                if self.avg_doc_length > 0:
                    denominator = tf + self.k1 * (
                        1 - self.b + self.b * doc_len / self.avg_doc_length
                    )
                else:
                    denominator = tf + self.k1
                doc_scores[idx] += idf * qf * tf * (self.k1 + 1) / denominator

        scores = [(idx, score) for idx, score in doc_scores.items() if score > 0]
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores[:k]
