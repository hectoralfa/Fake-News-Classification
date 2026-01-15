# librerías
import re
import string
import numpy as np
import textstat
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
    )
from sklearn.model_selection import GridSearchCV


# Regex compiladas 
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
MENTION_PATTERN = re.compile(r"@\w+")
HASHTAG_PATTERN = re.compile(r"#\w+")
EXTRA_SPACES = re.compile(r"\s+")
TOKEN_ALPHA_PATTERN = re.compile(r"\b[a-zA-Z]+\b")


def _to_str(x) -> str:
    if isinstance(x, str):
        return x
    return "" if x is None else str(x)


def _safe_ratio(num, den) -> float:
    return (num / den) if den else 0.0


def extract_style_features(text):
    """
    Features de estilo/estructura superficial sobre TEXTO ORIGINAL.
    """
    text = _to_str(text)

    length_chars = len(text)
    n_lines = text.count("\n") + 1 if length_chars > 0 else 0

    # Caracteres
    n_upper_chars = sum(1 for c in text if c.isupper())
    n_lower_chars = sum(1 for c in text if c.islower())
    n_digits = sum(1 for c in text if c.isdigit())
    n_punct_chars = sum(1 for c in text if c in string.punctuation)

    # Palabras (split simple)
    raw_tokens = text.split()
    n_tokens_raw = len(raw_tokens)
    n_all_caps_words = sum(1 for tok in raw_tokens if tok.isalpha() and tok.isupper())
    n_long_words_raw = sum(1 for tok in raw_tokens if tok.isalpha() and len(tok) >= 7)

    # Puntuación específica
    n_exclamation = text.count("!")
    n_question = text.count("?")
    n_ellipsis = text.count("...")

    # Repetición de signos (!!, ??)
    n_multi_exclamation = len(re.findall(r"!{2,}", text))
    n_multi_question = len(re.findall(r"\?{2,}", text))

    # URLs / menciones / hashtags
    n_urls = len(URL_PATTERN.findall(text))
    n_mentions = len(MENTION_PATTERN.findall(text))
    n_hashtags = len(HASHTAG_PATTERN.findall(text))

    feats = {
        "len_chars": length_chars,
        "n_lines": n_lines,
        "n_tokens_raw": n_tokens_raw,

        "n_upper_chars": n_upper_chars,
        "n_lower_chars": n_lower_chars,
        "n_digits": n_digits,
        "n_punct_chars": n_punct_chars,

        "ratio_upper_chars": _safe_ratio(n_upper_chars, length_chars),
        "ratio_digits_chars": _safe_ratio(n_digits, length_chars),
        "ratio_punct_chars": _safe_ratio(n_punct_chars, length_chars),

        "n_all_caps_words": n_all_caps_words,
        "n_long_words_raw": n_long_words_raw,
        "ratio_all_caps_words": _safe_ratio(n_all_caps_words, n_tokens_raw),
        "ratio_long_words_raw": _safe_ratio(n_long_words_raw, n_tokens_raw),

        "n_exclamation": n_exclamation,
        "n_question": n_question,
        "n_ellipsis": n_ellipsis,
        "n_multi_exclamation": n_multi_exclamation,
        "n_multi_question": n_multi_question,

        "n_urls": n_urls,
        "n_mentions": n_mentions,
        "n_hashtags": n_hashtags,
        }
    return feats


def clean_text_basic(text):
    """
    Limpieza suave: quita URLs/menciones/hashtags, minúsculas y espacios.
    """
    text = _to_str(text)
    text = URL_PATTERN.sub(" ", text)
    text = MENTION_PATTERN.sub(" ", text)
    text = HASHTAG_PATTERN.sub(" ", text)
    text = text.lower()
    text = EXTRA_SPACES.sub(" ", text).strip()
    return text


def extract_clean_lexical_features(clean_text):
    """
    Features léxicas sobre texto limpio.
    """
    clean_text = _to_str(clean_text)
    tokens = TOKEN_ALPHA_PATTERN.findall(clean_text)
    n_tokens = len(tokens)
    vocab = set(tokens)
    n_types = len(vocab)

    long_words = [t for t in tokens if len(t) >= 7]

    feats = {
        "clean_n_tokens": n_tokens,
        "clean_n_types": n_types,
        "clean_type_token_ratio": _safe_ratio(n_types, n_tokens),
        "clean_n_long_words": len(long_words),
        "clean_ratio_long_words": _safe_ratio(len(long_words), n_tokens),
        "clean_avg_token_len": float(np.mean([len(t) for t in tokens])) if n_tokens else 0.0,
        }
    return feats


def extract_spacy_features(doc, include_vector=True, vector_prefix="vec"):
    """
    Features lingüísticas desde spaCy Doc.
    """
    tokens = [tok for tok in doc if not tok.is_space]
    n_tokens = len(tokens)

    pos_tags = ["NOUN", "VERB", "ADJ", "ADV", "PRON", "PROPN"]
    pos_counts = {tag: 0 for tag in pos_tags}

    stopwords = 0
    alpha_tokens = 0
    total_token_len = 0

    past_verbs = 0
    present_verbs = 0
    verb_count = 0

    for tok in tokens:
        total_token_len += len(tok.text)

        if tok.is_alpha:
            alpha_tokens += 1
        if tok.is_stop:
            stopwords += 1

        if tok.pos_ in pos_counts:
            pos_counts[tok.pos_] += 1

        if tok.pos_ == "VERB":
            verb_count += 1
            tenses = tok.morph.get("Tense")
            if "Past" in tenses:
                past_verbs += 1
            if "Pres" in tenses:
                present_verbs += 1

    try:
        n_sents = sum(1 for _ in doc.sents)
    except Exception:
        n_sents = 0

    feats = {
        "spacy_n_tokens": n_tokens,
        "spacy_n_sents": n_sents,
        "spacy_avg_token_len": _safe_ratio(total_token_len, n_tokens),
        "spacy_n_alpha_tokens": alpha_tokens,
        "spacy_ratio_alpha_tokens": _safe_ratio(alpha_tokens, n_tokens),
        "spacy_n_stopwords": stopwords,
        "spacy_ratio_stopwords": _safe_ratio(stopwords, n_tokens),
        }

    for tag, count in pos_counts.items():
        feats[f"pos_{tag}_count"] = count
        feats[f"pos_{tag}_ratio"] = _safe_ratio(count, n_tokens)

    feats["verbs_count"] = verb_count
    feats["verbs_past_count"] = past_verbs
    feats["verbs_present_count"] = present_verbs
    feats["verbs_past_ratio"] = _safe_ratio(past_verbs, verb_count)
    feats["verbs_present_ratio"] = _safe_ratio(present_verbs, verb_count)

    if include_vector and getattr(doc, "has_vector", False):
        vec = doc.vector
        if isinstance(vec, np.ndarray) and vec.ndim == 1 and vec.size > 0:
            feats["spacy_vec_dim"] = int(vec.size)
            for i, v in enumerate(vec):
                feats[f"{vector_prefix}_{i}"] = float(v)
        else:
            feats["spacy_vec_dim"] = 0
    else:
        feats["spacy_vec_dim"] = 0

    return feats


def readability_features(text):
    """
    Métricas de legibilidad.
    """
    text = _to_str(text)
    return {
        "flesch_reading_ease": textstat.flesch_reading_ease(text),
        "flesch_kincaid_grade": textstat.flesch_kincaid_grade(text),
        "gunning_fog": textstat.gunning_fog(text),
        "smog_index": textstat.smog_index(text),
    }



# Evalución de modelos

def eval_model(name, model, X_test, y_test, positive_label=1, show_report=True):
    y_pred = model.predict(X_test)

    # Métricas principales (para binaria) respecto a la clase positiva elegida
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label=positive_label, zero_division=0)
    sens = recall_score(y_test, y_pred, pos_label=positive_label, zero_division=0)  # sensibilidad
    f1   = f1_score(y_test, y_pred, pos_label=positive_label, zero_division=0)

    # Matriz de confusión estándar con orden [0, 1]
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    TN, FP, FN, TP = cm.ravel()

    # - Especificidad = TN/(TN+FP) si la clase positiva es 1
    #   pero si la clase positiva es 0, la "clase negativa" es 1, entonces:
    #   especificidad = TP/(TP+FN) (o sea, recall de la clase 1)
    if positive_label == 1:
        specificity = TN / (TN + FP) if (TN + FP) > 0 else 0.0
        cm_text = "Confusion matrix (labels [0,1]) = [[TN FP],[FN TP]]"
    else:
        # clase negativa es 1 -> "TN_neg" respecto a positiva 0 es TP (de la matriz estándar)
        specificity = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        cm_text = "Confusion matrix (labels [0,1]) = [[TN FP],[FN TP]] (ojo: positiva=0)"

    print("\n" + "="*60)
    print(name)
    print(f"Accuracy     : {acc:.4f}")
    print(f"Precision    : {prec:.4f}  (clase positiva = {positive_label})")
    print(f"Recall/Sens. : {sens:.4f}  (clase positiva = {positive_label})")
    print(f"Specificity  : {specificity:.4f}  (clase negativa = {1-positive_label})")
    print(cm_text)
    print(cm)

    if show_report:
        print("\nClassification report (por clase):")
        print(classification_report(y_test, y_pred, digits=4))

    return {
        "model": name,
        "accuracy": acc,
        "precision": prec,
        "f1": f1,
        "sensitivity": sens, # recall
        "specificity": specificity,
        "TN": int(TN), "FP": int(FP), "FN": int(FN), "TP": int(TP),
        "positive_label": positive_label
    }
