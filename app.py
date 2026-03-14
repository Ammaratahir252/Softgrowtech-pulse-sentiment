from flask import Flask, render_template, request, jsonify
from transformers import pipeline
import pandas as pd
import csv, io, os, threading

app = Flask(__name__)

# ── Model loading (lazy, on first request) ─────────────
sentiment_pipe = None
emotion_pipe   = None
model_lock     = threading.Lock()
models_ready   = False
model_error    = None


def load_models():
    global sentiment_pipe, emotion_pipe, models_ready, model_error
    try:
        print("[INFO] Loading sentiment model...")
        sentiment_pipe = pipeline(
            "sentiment-analysis",
            model="cardiffnlp/twitter-roberta-base-sentiment-latest",
            top_k=None
        )
        print("[INFO] Loading emotion model...")
        emotion_pipe = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=None
        )
        models_ready = True
        print("[INFO] Models loaded OK.")
    except Exception as e:
        model_error = str(e)
        print(f"[ERROR] Model loading failed: {e}")


# Load models in background on startup
threading.Thread(target=load_models, daemon=True).start()


# ── Helpers ────────────────────────────────────────────
LABEL_MAP = {
    "LABEL_0": "Negative",
    "LABEL_1": "Neutral",
    "LABEL_2": "Positive",
    "negative": "Negative",
    "neutral":  "Neutral",
    "positive": "Positive",
}

EMOTION_EMOJI = {
    "joy":      "😊",
    "anger":    "😠",
    "sadness":  "😢",
    "fear":     "😨",
    "disgust":  "🤢",
    "surprise": "😲",
    "neutral":  "😐",
}


def analyse_text(text):
    """Run both models on a single text. Returns dict."""
    text = text.strip()
    if not text:
        return None

    # ── Sentiment ──
    sent_raw = sentiment_pipe(text[:512], truncation=True)[0]
    # sort by score descending
    sent_raw.sort(key=lambda x: x["score"], reverse=True)
    top_sent  = LABEL_MAP.get(sent_raw[0]["label"], sent_raw[0]["label"])
    sentiments = [
        {"label": LABEL_MAP.get(r["label"], r["label"]),
         "score": round(r["score"] * 100, 1)}
        for r in sent_raw
    ]

    # ── Emotions ──
    emo_raw = emotion_pipe(text[:512], truncation=True)[0]
    emo_raw.sort(key=lambda x: x["score"], reverse=True)
    top_emotion = emo_raw[0]["label"]
    emotions = [
        {"label": r["label"],
         "score": round(r["score"] * 100, 1),
         "emoji": EMOTION_EMOJI.get(r["label"], "❓")}
        for r in emo_raw
    ]

    return {
        "text":       text[:200],
        "sentiment":  top_sent,
        "confidence": sentiments[0]["score"],
        "sentiments": sentiments,
        "top_emotion": top_emotion,
        "emotions":   emotions,
    }


# ── Routes ────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/status")
def status():
    return jsonify({
        "ready": models_ready,
        "error": model_error
    })


@app.route("/analyse", methods=["POST"])
def analyse():
    if not models_ready:
        return jsonify({"error": "Models still loading. Please wait..."}), 503

    data = request.json
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "No text provided."}), 400

    try:
        result = analyse_text(text)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/analyse_batch", methods=["POST"])
def analyse_batch():
    """Analyse multiple lines / CSV rows."""
    if not models_ready:
        return jsonify({"error": "Models still loading."}), 503

    data  = request.json
    texts = data.get("texts", [])
    if not texts:
        return jsonify({"error": "No texts provided."}), 400

    results = []
    for t in texts[:50]:   # cap at 50
        r = analyse_text(str(t))
        if r:
            results.append(r)

    if not results:
        return jsonify({"error": "No valid texts."}), 400

    # aggregate stats
    from collections import Counter
    sent_counts = Counter(r["sentiment"] for r in results)
    emo_counts  = Counter(r["top_emotion"] for r in results)
    avg_conf    = round(sum(r["confidence"] for r in results) / len(results), 1)

    return jsonify({
        "results":     results,
        "total":       len(results),
        "avg_confidence": avg_conf,
        "sentiment_counts": dict(sent_counts),
        "emotion_counts":   dict(emo_counts),
    })


if __name__ == "__main__":
    import threading, webbrowser
    threading.Timer(1.5, lambda: webbrowser.open("http://localhost:5001")).start()
    app.run(debug=False, port=5001, threaded=True)
