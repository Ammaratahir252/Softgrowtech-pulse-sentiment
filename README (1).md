# Pulse — Sentiment Analysis Tool

> SoftGrowTech AI Internship — Project 2

A web-based sentiment analysis tool powered by transformer models. Paste any tweet, review, or message and get instant sentiment classification, confidence scores, and a full emotion breakdown.

---

## Features

- **Sentiment Analysis** — Classifies text as Positive, Negative, or Neutral with confidence percentage
- **Emotion Breakdown** — Detects 7 emotions: joy, anger, sadness, fear, disgust, surprise, neutral
- **Single Text Mode** — Analyse any text instantly with visual score bars and emotion tiles
- **Batch Processing** — Paste up to 50 lines or upload a CSV file and analyse all at once
- **Export Results** — Download batch results as a CSV file
- **Dark Professional UI** — Clean dark interface built with pure HTML/CSS/JS

---

## Models Used

| Model | Purpose |
|---|---|
| `cardiffnlp/twitter-roberta-base-sentiment-latest` | Sentiment classification (Positive / Negative / Neutral) |
| `j-hartmann/emotion-english-distilroberta-base` | Emotion detection (7 classes) |

Both models are downloaded automatically from Hugging Face on first run (~500 MB total).

---

## Tech Stack

- **Backend** — Python, Flask
- **NLP** — Hugging Face Transformers, PyTorch
- **Frontend** — HTML, CSS, Vanilla JavaScript
- **Fonts** — Bricolage Grotesque, JetBrains Mono

---

## Project Structure

```
pulse-sentiment/
├── app.py                  # Flask backend, model loading, API routes
├── requirements.txt        # Python dependencies
├── templates/
│   └── index.html          # Full frontend (single file)
└── README.md
```

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/your-username/pulse-sentiment.git
cd pulse-sentiment
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
python app.py
```

The app opens automatically at **http://localhost:5001**

> **Note:** The first run downloads transformer models from Hugging Face (~500 MB). This only happens once. The status dot in the top-right turns solid when models are ready.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves the frontend |
| `GET` | `/status` | Returns model loading status |
| `POST` | `/analyse` | Analyse a single text |
| `POST` | `/analyse_batch` | Analyse multiple texts (max 50) |

### `/analyse` — Request body
```json
{
  "text": "Just got promoted at work — best day ever!"
}
```

### `/analyse` — Response
```json
{
  "text": "Just got promoted at work — best day ever!",
  "sentiment": "Positive",
  "confidence": 97.3,
  "sentiments": [
    { "label": "Positive", "score": 97.3 },
    { "label": "Neutral",  "score": 1.8 },
    { "label": "Negative", "score": 0.9 }
  ],
  "top_emotion": "joy",
  "emotions": [
    { "label": "joy",      "score": 89.2, "emoji": "😊" },
    { "label": "surprise", "score": 5.1,  "emoji": "😲" },
    ...
  ]
}
```

### `/analyse_batch` — Request body
```json
{
  "texts": [
    "Amazing product, highly recommend!",
    "Terrible experience, waste of money.",
    "It was okay, nothing special."
  ]
}
```

---

## CSV Upload Format

For batch CSV upload, your file must have a column named one of:
`text`, `tweet`, `review`, `message`, or `content`

```csv
text
Just got promoted — best day ever!
Worst product I have ever bought.
Package arrived on time, nothing special.
```

---

## Screenshots

> Add screenshots here after deployment.

---

## Requirements

- Python 3.8+
- Internet connection on first run (model download)
- Webcam not required for this project

---

## License

MIT License — free to use, modify, and distribute.

---

## Author

Built as part of the **SoftGrowTech AI Internship Program**  
Project 2 of the internship series.
