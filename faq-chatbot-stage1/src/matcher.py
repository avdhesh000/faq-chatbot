from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocess import preprocess_text


@dataclass
class MatchResult:
    answer: str
    matched_question: Optional[str]
    intent: Optional[str]
    faq_id: Optional[str]
    score: float
    threshold: float
    is_confident: bool
    suggestions: List[Dict[str, Any]]


class FAQMatcher:
    def __init__(self, threshold: float = 0.22, fallback_message: Optional[str] = None) -> None:
        self.threshold = float(threshold)
        self.fallback_message = fallback_message or (
            "I couldn't find a confident match for that in the current FAQs. "
            "Please try rephrasing your question."
        )
        self.faqs: List[Dict[str, Any]] = []
        self.processed_questions: List[str] = []
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix = None

    def fit(self, faqs: List[Dict[str, Any]], threshold: Optional[float] = None, fallback_message: Optional[str] = None) -> None:
        """Build TF-IDF matrix from FAQ entries using the threshold from the data file."""
        if threshold is not None:
            self.threshold = float(threshold)
        if fallback_message:
            self.fallback_message = str(fallback_message)

        valid_faqs = []
        for idx, item in enumerate(faqs):
            if not isinstance(item, dict):
                continue
            q = str(item.get("question", "")).strip()
            a = str(item.get("answer", "")).strip()
            if q and a:
                valid_faqs.append({
                    "id": str(item.get("id") or f"faq_{idx + 1}"),
                    "intent": str(item.get("intent") or "general"),
                    "question": q,
                    "answer": a,
                })

        if not valid_faqs:
            raise ValueError("At least one valid FAQ item with 'question' and 'answer' is required.")

        self.faqs = valid_faqs
        self.processed_questions = [preprocess_text(item["question"]) for item in self.faqs]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.tfidf_matrix = self.vectorizer.fit_transform(self.processed_questions)

    def match(self, user_query: str, top_k: int = 3) -> MatchResult:
        """Match a user query against indexed FAQs using cosine similarity."""
        if self.vectorizer is None or self.tfidf_matrix is None or not self.faqs:
            raise RuntimeError("FAQMatcher must be fitted with FAQs before matching.")

        cleaned_query = preprocess_text(user_query)
        if not cleaned_query:
            return MatchResult(
                answer=self.fallback_message,
                matched_question=None,
                intent=None,
                faq_id=None,
                score=0.0,
                threshold=self.threshold,
                is_confident=False,
                suggestions=[],
            )

        query_vec = self.vectorizer.transform([cleaned_query])
        scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        ranked_idx = scores.argsort()[::-1][:top_k]

        suggestions: List[Dict[str, Any]] = []
        for idx in ranked_idx:
            i = int(idx)
            item = self.faqs[i]
            suggestions.append({
                "id": item["id"],
                "intent": item["intent"],
                "question": item["question"],
                "answer": item["answer"],
                "score": round(float(scores[i]), 4),
            })

        best_i = int(ranked_idx[0])
        best_score = float(scores[best_i])
        best_item = self.faqs[best_i]
        is_confident = best_score >= self.threshold
        answer = best_item["answer"] if is_confident else self.fallback_message

        return MatchResult(
            answer=answer,
            matched_question=best_item["question"],
            intent=best_item["intent"],
            faq_id=best_item["id"],
            score=round(best_score, 4),
            threshold=self.threshold,
            is_confident=is_confident,
            suggestions=suggestions,
        )
