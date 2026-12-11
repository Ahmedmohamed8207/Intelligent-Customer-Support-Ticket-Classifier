import re
import html
import unicodedata
from pathlib import Path
import joblib
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"


def load_models():
    """Load the saved queue and priority classification pipelines."""
    queue_model = joblib.load(MODELS_DIR / "ticket_queue_model.joblib")
    priority_model = joblib.load(MODELS_DIR / "ticket_priority_model.joblib")
    return queue_model, priority_model


def clean_ticket_text(text: str) -> str:
    """Conservative normalization for English customer-support tickets."""
    if not text:
        return ""
    text = str(text)
    text = unicodedata.normalize("NFKC", text)
    text = html.unescape(text)
    text = re.sub(r"(?i)<br\s*/?>", " ", text)
    text = re.sub(r"\\n|\r\n|\n|\r|\t", " ", text)

    placeholder_map = {
        r"(?i)<tel_num>": " phone_token ",
        r"(?i)<acc_num>": " account_token ",
        r"(?i)<name>": " name_token ",
    }
    for pattern, replacement in placeholder_map.items():
        text = re.sub(pattern, replacement, text)

    text = re.sub(r"(?i)\b(?:https?://|www\.)\S+\b", " url_token ", text)
    text = re.sub(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", " email_token ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\b\d{6,}\b", " number_token ", text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _get_prediction_details(pipeline, cleaned_text: str, top_k: int = 3):
    """Extract predicted label, relative confidence scores, and top trigger words."""
    vec = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]

    X_vec = vec.transform([cleaned_text])
    scores = clf.decision_function(X_vec)[0]

    # Convert decision function margins into relative probabilities via softmax
    exp_scores = np.exp(scores - np.max(scores))
    probs = exp_scores / np.sum(exp_scores)

    classes = clf.classes_
    ranked_indices = np.argsort(probs)[::-1]

    pred_idx = ranked_indices[0]
    pred_label = str(classes[pred_idx])
    confidence = float(probs[pred_idx])

    top_predictions = [
        {"label": str(classes[i]), "confidence": float(probs[i])}
        for i in ranked_indices[:top_k]
    ]

    # Extract top contributing n-grams from the input ticket
    feature_names = np.array(vec.get_feature_names_out())
    coefs = clf.coef_[pred_idx]
    cx = X_vec.tocoo()

    term_scores = []
    for col, val in zip(cx.col, cx.data):
        contribution = float(val * coefs[col])
        if contribution > 0:
            term_scores.append((str(feature_names[col]), round(contribution, 3)))

    term_scores.sort(key=lambda x: x[1], reverse=True)
    top_terms = [term for term, _ in term_scores[:5]]

    return pred_label, confidence, top_predictions, top_terms


def predict_ticket(subject: str, body: str, queue_model, priority_model) -> dict:
    """Clean raw ticket text and return full prediction insights."""
    raw_text = f"{subject} {body}".strip()
    cleaned_text = clean_ticket_text(raw_text)

    queue_label, queue_conf, top_queues, queue_terms = _get_prediction_details(
        queue_model, cleaned_text, top_k=3
    )
    priority_label, priority_conf, top_priorities, priority_terms = _get_prediction_details(
        priority_model, cleaned_text, top_k=3
    )

    return {
        "queue": queue_label,
        "queue_confidence": queue_conf,
        "top_queues": top_queues,
        "queue_terms": queue_terms,
        "priority": priority_label,
        "priority_confidence": priority_conf,
        "top_priorities": top_priorities,
        "priority_terms": priority_terms,
        "cleaned_text": cleaned_text,
    }