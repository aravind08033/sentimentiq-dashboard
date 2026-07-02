# sentimentiq-dashboard

Real-time Twitter sentiment analysis dashboard built with VADER, TextBlob,
scikit-learn, Plotly, word clouds, and Streamlit.

## Quick Start

1. Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the dashboard:

```bash
streamlit run app.py
```

## Features

- Generates a simulated Twitter-style dataset.
- Scores tweets with VADER and TextBlob.
- Provides sentiment distribution, topic, timeline, word cloud, and feed views.
- Includes a live text analyser for ad hoc sentiment checks.

## Requirements

- Python 3.10 or newer
- Dependencies listed in `requirements.txt`
