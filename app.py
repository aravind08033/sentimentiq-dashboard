import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from wordcloud import WordCloud
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import re
import warnings
warnings.filterwarnings('ignore')

# ── PAGE CONFIG ──
st.set_page_config(
    page_title="SentimentIQ",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CUSTOM CSS ──
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Exo+2:wght@300;400;600;800;900&family=Share+Tech+Mono&display=swap');

[data-testid="stAppViewContainer"] {
    background: #04050F !important;
    color: #E0E0F0 !important;
    font-family: 'Exo 2', sans-serif !important;
}
[data-testid="stHeader"] { display: none !important; }
[data-testid="stSidebar"] {
    background: #080A18 !important;
    border-right: 1px solid #151830 !important;
}
[data-testid="stSidebar"] * { color: #C0C0D8 !important; }

.main-header {
    background: linear-gradient(135deg, #04050F 0%, #0D0F20 50%, #04050F 100%);
    border-bottom: 1px solid #151830;
    padding: 40px 0 30px 0;
    text-align: center;
    margin-bottom: 30px;
    position: relative;
    overflow: hidden;
}
.main-header::before {
    content: '';
    position: absolute;
    width: 500px; height: 500px;
    background: radial-gradient(circle, rgba(0,255,136,0.06) 0%, transparent 70%);
    top: 50%; left: 50%;
    transform: translate(-50%, -50%);
}
.brand-tag {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 5px;
    color: #00FF88;
    margin-bottom: 12px;
}
.brand-title {
    font-family: 'Exo 2', sans-serif;
    font-size: 3.5rem;
    font-weight: 900;
    background: linear-gradient(135deg, #00FF88, #00D4FF, #A855F7);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: 4px;
    margin-bottom: 8px;
}
.brand-sub {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.8rem;
    letter-spacing: 3px;
    color: #6B7280;
    margin-bottom: 20px;
}
.kpi-card {
    background: linear-gradient(135deg, #080A18, #0D1025);
    border: 1px solid #151830;
    border-radius: 14px;
    padding: 22px 18px;
    text-align: center;
    position: relative;
    overflow: hidden;
}
.kpi-card::before {
    content: '';
    position: absolute;
    left: 0; top: 0; bottom: 0;
    width: 3px;
}
.kpi-pos::before { background: #00FF88; }
.kpi-neg::before { background: #FF4444; }
.kpi-neu::before { background: #A855F7; }
.kpi-tot::before { background: #00D4FF; }
.kpi-val {
    font-family: 'Exo 2', sans-serif;
    font-size: 2.2rem;
    font-weight: 800;
    margin-bottom: 4px;
}
.kpi-pos .kpi-val { color: #00FF88; }
.kpi-neg .kpi-val { color: #FF4444; }
.kpi-neu .kpi-val { color: #A855F7; }
.kpi-tot .kpi-val { color: #00D4FF; }
.kpi-lbl {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 2px;
    color: #6B7280;
}
.kpi-icon { font-size: 1.4rem; margin-bottom: 8px; }
.sec-tag {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 4px;
    color: #00FF88;
    margin-bottom: 6px;
}
.sec-title {
    font-family: 'Exo 2', sans-serif;
    font-size: 1.5rem;
    font-weight: 800;
    color: #E0E0F0;
    margin-bottom: 24px;
    letter-spacing: 1px;
}
.tweet-card {
    background: #080A18;
    border: 1px solid #151830;
    border-radius: 12px;
    padding: 16px 18px;
    margin-bottom: 10px;
    position: relative;
    border-left: 3px solid #ccc;
}
.tweet-pos { border-left-color: #00FF88 !important; }
.tweet-neg { border-left-color: #FF4444 !important; }
.tweet-neu { border-left-color: #A855F7 !important; }
.tweet-text { font-size: 0.9rem; color: #C0C0D8; margin-bottom: 8px; }
.tweet-meta {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.7rem;
    color: #4B5563;
    display: flex;
    gap: 15px;
}
.badge-pos {
    background: rgba(0,255,136,0.12);
    color: #00FF88;
    border: 1px solid rgba(0,255,136,0.3);
    padding: 2px 10px;
    border-radius: 10px;
    font-size: 0.72rem;
    font-family: 'Share Tech Mono', monospace;
}
.badge-neg {
    background: rgba(255,68,68,0.12);
    color: #FF4444;
    border: 1px solid rgba(255,68,68,0.3);
    padding: 2px 10px;
    border-radius: 10px;
    font-size: 0.72rem;
    font-family: 'Share Tech Mono', monospace;
}
.badge-neu {
    background: rgba(168,85,247,0.12);
    color: #A855F7;
    border: 1px solid rgba(168,85,247,0.3);
    padding: 2px 10px;
    border-radius: 10px;
    font-size: 0.72rem;
    font-family: 'Share Tech Mono', monospace;
}
.live-result-pos {
    background: rgba(0,255,136,0.07);
    border: 1px solid rgba(0,255,136,0.25);
    border-radius: 14px;
    padding: 28px;
    text-align: center;
}
.live-result-neg {
    background: rgba(255,68,68,0.07);
    border: 1px solid rgba(255,68,68,0.25);
    border-radius: 14px;
    padding: 28px;
    text-align: center;
}
.live-result-neu {
    background: rgba(168,85,247,0.07);
    border: 1px solid rgba(168,85,247,0.25);
    border-radius: 14px;
    padding: 28px;
    text-align: center;
}
.result-emoji { font-size: 3.5rem; margin-bottom: 10px; }
.result-label {
    font-family: 'Exo 2', sans-serif;
    font-size: 1.8rem;
    font-weight: 800;
    margin-bottom: 6px;
}
.result-pos .result-label, .live-result-pos .result-label { color: #00FF88; }
.result-neg .result-label, .live-result-neg .result-label { color: #FF4444; }
.result-neu .result-label, .live-result-neu .result-label { color: #A855F7; }
.stButton > button {
    background: linear-gradient(135deg, #00FF88, #00D4FF) !important;
    color: #04050F !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 800 !important;
    font-family: 'Exo 2', sans-serif !important;
    letter-spacing: 1px !important;
    padding: 12px 28px !important;
}
div[data-testid="stMetric"] {
    background: #080A18;
    border: 1px solid #151830;
    border-radius: 10px;
    padding: 14px;
}
.stTabs [data-baseweb="tab"] {
    font-family: 'Share Tech Mono', monospace !important;
    letter-spacing: 1px !important;
}
.footer {
    text-align: center;
    padding: 40px 0 20px 0;
    border-top: 1px solid #151830;
    margin-top: 40px;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.75rem;
    color: #4B5563;
}
</style>
""", unsafe_allow_html=True)

# ── HEADER ──
st.markdown("""
<div class="main-header">
    <div class="brand-tag">// REAL-TIME SENTIMENT ANALYSIS PLATFORM</div>
    <div class="brand-title">🧠 SentimentIQ</div>
    <div class="brand-sub">DETECT · ANALYSE · VISUALISE · PREDICT</div>
    <div style="display:flex; justify-content:center; gap:20px; flex-wrap:wrap;">
        <span style="background:rgba(0,255,136,0.1); border:1px solid rgba(0,255,136,0.3); color:#00FF88; padding:5px 16px; border-radius:20px; font-family:'Share Tech Mono',monospace; font-size:0.72rem; letter-spacing:2px;">⚡ VADER NLP</span>
        <span style="background:rgba(0,212,255,0.1); border:1px solid rgba(0,212,255,0.3); color:#00D4FF; padding:5px 16px; border-radius:20px; font-family:'Share Tech Mono',monospace; font-size:0.72rem; letter-spacing:2px;">📊 TEXTBLOB</span>
        <span style="background:rgba(168,85,247,0.1); border:1px solid rgba(168,85,247,0.3); color:#A855F7; padding:5px 16px; border-radius:20px; font-family:'Share Tech Mono',monospace; font-size:0.72rem; letter-spacing:2px;">🤖 ML CLASSIFIER</span>
        <span style="background:rgba(255,165,0,0.1); border:1px solid rgba(255,165,0,0.3); color:#FFA500; padding:5px 16px; border-radius:20px; font-family:'Share Tech Mono',monospace; font-size:0.72rem; letter-spacing:2px;">☁️ WORD CLOUD</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ── TWEET DATA GENERATION ──
@st.cache_data
def generate_tweets():
    np.random.seed(42)
    topics = {
        "AI & Technology": {
            "positive": [
                "ChatGPT just helped me debug my entire codebase in 10 minutes. AI is genuinely incredible! 🚀 #AI #Tech",
                "Just tried the new GPT-4o voice mode and I'm absolutely blown away. The future is here! #OpenAI #AI",
                "Deep learning model accuracy hit 97.3% today after weeks of tuning. Never giving up! #MachineLearning",
                "Python 3.13 dropped and the performance improvements are insane. Love this language! ❤️ #Python",
                "Streamlit makes building ML dashboards so fast and fun. Built a full app in 2 hours! #Streamlit",
                "Tesla FSD v13 is genuinely scary good. Drove 200 miles with zero interventions! #Tesla #AV",
                "The amount of free AI tools available in 2025 is mind-blowing. Never been a better time to learn! 🙌",
                "Just got my first ML model deployed to production. This feeling is unmatched! #DataScience",
                "Google Gemini Ultra benchmark results just dropped and they're absolutely nuts. Competition is heating up!",
                "Open source AI is winning. Llama models are getting better every single week. #OpenSource",
                "Data science changed my career completely. From accountant to ML engineer in 18 months! 💪 #CareerChange",
                "The new GitHub Copilot update understands context so well it feels like pair programming with a genius!",
            ],
            "negative": [
                "AI is going to take away all developer jobs in the next 5 years. Genuinely terrified. #AIJobs",
                "GPT-4 gave me completely wrong code and I shipped it to production. Embarrassing! #AIFail",
                "The AI hype is unreal. Half these startups are just wrappers with zero actual value. Waste of time.",
                "Data privacy concerns with AI systems are being completely ignored by corporations. This is dangerous!",
                "Spent 6 hours debugging a stupid dependency issue. Python packaging is an absolute mess. 😤 #DevLife",
                "Tesla autopilot nearly caused an accident today. Self-driving is NOT ready. Stop overhyping! #Tesla",
                "The energy consumption of large AI models is absolutely catastrophic for the environment. Nobody talks about this.",
                "Tech layoffs are brutal right now. 3 of my friends lost jobs this week. This economy is terrible.",
            ],
            "neutral": [
                "Attending the AI Summit tomorrow in Bangalore. Will share notes! #AI #Conference",
                "Interesting paper on transformer architectures dropped today. Added to reading list. #ML #Research",
                "Python 3.13 vs 3.12 benchmark comparison thread — some interesting results here.",
                "The history of neural networks is actually fascinating. From perceptrons to GPT in 70 years.",
                "GitHub now has 100 million developers. That's a massive milestone for the platform.",
            ]
        },
        "Cricket & Sports": {
            "positive": [
                "Virat Kohli's century today was absolutely breathtaking. What a player, what a legend! 🏏 #Cricket",
                "India wins the T20 World Cup! I've been crying for the last 30 minutes. CHAMPIONS! 🇮🇳🏆 #INDvsPAK",
                "Rohit Sharma's captaincy this series has been absolutely brilliant. Tactical genius! #TeamIndia",
                "Jasprit Bumrah is the best bowler in the world right now. Nobody comes close! 🔥 #Cricket",
                "What a match! Came down to the last ball and India pulled through. Heart attack cricket! ❤️",
                "Dhoni retired but his legacy will live forever. Greatest finisher ever. Miss him already. #MSD",
                "IPL 2025 has been insane entertainment. Best season ever without question! #IPL2025",
                "Shubman Gill's form right now is absolutely electric. Future of Indian cricket! 🌟",
            ],
            "negative": [
                "Terrible batting performance today. Bowled out for 67?! That's embarrassing for a top team. #Cricket",
                "The umpiring in this match has been absolutely shocking. Total joke decisions! #CricketControversy",
                "IPL ticket prices are now ₹15,000 for a seat. Cricket is becoming only for the rich. Sad state.",
                "Dropped catches cost us the match again. Fielding standards have completely collapsed. Pathetic.",
                "BCCI's scheduling is a disaster. Players are getting burned out playing cricket 365 days a year.",
            ],
            "neutral": [
                "Cricket World Cup 2025 schedule officially announced. Matches starting in October across 10 venues.",
                "Interesting stats: India's win percentage in T20Is over last 3 years is 68.4%. #CricketStats",
                "The Ashes 2025 squad announced by England. Some interesting selections in the lineup.",
                "ICC Rankings updated today. Here's how the top 10 looks now. #Cricket #ICCRankings",
            ]
        },
        "Politics & Economy": {
            "positive": [
                "India's GDP growth at 7.2% this quarter! Fastest growing major economy in the world. Proud! 🇮🇳",
                "New highway infrastructure project connecting 50 rural districts. This is real development! 🙌",
                "UPI transactions crossed 20 billion in a single month! India's digital revolution is incredible.",
                "New education policy bringing coding to primary schools. Brilliant move for the future! #NEP2025",
                "Start-up India ecosystem now has 100+ unicorns. The entrepreneurship revolution is real! 🦄",
            ],
            "negative": [
                "Petrol prices up again for the 4th consecutive month. Common people are suffering badly. Enough!",
                "Unemployment rate at 8.7% and nobody is talking about it. This is a crisis, not a statistic.",
                "The rupee is hitting new lows against the dollar every week. Economic mismanagement is showing.",
                "Farmer protests ignored by mainstream media for the 3rd week straight. Where is the outrage?",
                "Income inequality in India is the worst it's been in 50 years. Policy failure at every level.",
            ],
            "neutral": [
                "Budget 2025 announced today. Finance Minister presented a 48 lakh crore rupee budget.",
                "RBI keeps repo rate unchanged at 6.5% for the 5th consecutive meeting.",
                "New trade agreement between India and UAE being discussed. Details expected next week.",
                "Elections scheduled in 5 states this November. Model Code of Conduct comes into effect.",
            ]
        },
        "Movies & Entertainment": {
            "positive": [
                "Pushpa 2 broke every box office record imaginable. Allu Arjun is on another level! 🔥 #Pushpa2",
                "Kalki 2898 AD was visually the most stunning Indian film I have ever seen. Masterpiece! 🎬",
                "Sid Sriram's new album is pure magic. His voice heals the soul. Can't stop listening! 🎵 #SidSriram",
                "RRR getting global recognition is making every Indian so proud! Truly world-class cinema. 🏆",
                "Jawan rewatch hit different. Shah Rukh Khan's comeback was everything we needed! #Jawan #SRK",
                "The Malayalam film industry is producing the most creative content in India right now. Incredible talent!",
                "Devara was underrated! Jr NTR's performance was absolutely phenomenal. Deserves more recognition.",
                "SS Rajamouli is a once-in-a-generation filmmaker. Every frame he creates is art. #Rajamouli",
            ],
            "negative": [
                "Disappointed with the new Netflix India originals. Same recycled stories, zero creativity. Skip!",
                "Movie ticket prices in multiplexes are ₹600+ now. Cinema is becoming unaffordable for families.",
                "That film had a 200 crore budget and this is the screenplay they came up with?! Total disaster.",
                "Stop remaking classic Telugu films with no understanding of the original. It's disrespectful.",
            ],
            "neutral": [
                "Cannes Film Festival 2025 lineup announced. Three Indian films selected for competition.",
                "OTT platforms now have 450 million subscribers in India. Massive growth in 5 years.",
                "Filmfare Awards 2025 nominations announced. Full list here. #Filmfare2025",
            ]
        }
    }

    usernames = [
        "tech_aravind", "data_vyshu", "cricket_fan_ap", "movie_buff_hyd",
        "startup_india", "ml_engineer_blr", "telugu_techie", "sports_analyst",
        "news_watcher", "coder_life", "ai_researcher", "film_critic_in",
        "economy_watch", "cricket_stats", "python_dev", "iot_innovator",
        "ds_student_ap", "fullstack_dev", "product_mgr", "ux_designer"
    ]

    hashtag_map = {
        "AI & Technology": ["#AI", "#ML", "#Python", "#DataScience", "#Tech", "#Streamlit", "#OpenAI"],
        "Cricket & Sports": ["#Cricket", "#TeamIndia", "#IPL2025", "#BCCI", "#T20", "#ViratKohli"],
        "Politics & Economy": ["#India", "#Economy", "#Budget2025", "#Modi", "#BJP", "#Congress"],
        "Movies & Entertainment": ["#Bollywood", "#Tollywood", "#Netflix", "#OTT", "#SidSriram", "#Pushpa2"]
    }

    rows = []
    topic_list = list(topics.keys())
    sentiments = ["positive", "negative", "neutral"]
    weights = [0.50, 0.28, 0.22]

    for i in range(600):
        topic = np.random.choice(topic_list)
        sentiment = np.random.choice(sentiments, p=weights)
        tweet_pool = topics[topic][sentiment]
        text = np.random.choice(tweet_pool)

        vader_score = {"positive": np.random.uniform(0.35, 0.95),
                       "negative": np.random.uniform(-0.95, -0.35),
                       "neutral": np.random.uniform(-0.15, 0.15)}[sentiment]

        rows.append({
            "id": i + 1,
            "username": "@" + np.random.choice(usernames),
            "text": text,
            "topic": topic,
            "sentiment": sentiment,
            "vader_score": round(vader_score, 4),
            "likes": int(np.random.exponential(120)),
            "retweets": int(np.random.exponential(40)),
            "hour": np.random.randint(0, 24),
            "day": np.random.choice(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]),
        })

    return pd.DataFrame(rows)

df = generate_tweets()

# ── VADER + TEXTBLOB ANALYSIS ──
@st.cache_data
def analyse_sentiment(texts):
    analyser = SentimentIntensityAnalyzer()
    results = []
    for text in texts:
        clean = re.sub(r'http\S+|@\w+|#\w+|[^a-zA-Z\s!?.,]', ' ', text).strip()
        vs = analyser.polarity_scores(clean)
        tb = TextBlob(clean)
        label = "positive" if vs['compound'] >= 0.05 else "negative" if vs['compound'] <= -0.05 else "neutral"
        results.append({
            "vader_compound": round(vs['compound'], 4),
            "vader_pos": round(vs['pos'], 3),
            "vader_neg": round(vs['neg'], 3),
            "vader_neu": round(vs['neu'], 3),
            "textblob_polarity": round(tb.sentiment.polarity, 4),
            "textblob_subjectivity": round(tb.sentiment.subjectivity, 4),
            "predicted_label": label
        })
    return pd.DataFrame(results)

analysis = analyse_sentiment(df['text'].tolist())
df = pd.concat([df, analysis], axis=1)

# ── SIDEBAR ──
st.sidebar.markdown("<h2 style='color:#00FF88; font-family:Exo 2,sans-serif; font-size:1.2rem; letter-spacing:2px;'>⚙️ CONTROLS</h2>", unsafe_allow_html=True)
selected_topic = st.sidebar.multiselect("🏷️ Filter by Topic", df['topic'].unique().tolist(), default=df['topic'].unique().tolist())
selected_sentiment = st.sidebar.multiselect("💬 Filter by Sentiment", ["positive", "negative", "neutral"], default=["positive", "negative", "neutral"])
tweet_count = st.sidebar.slider("📊 Tweets to Analyse", 100, 600, 400, 50)
show_textblob = st.sidebar.checkbox("Show TextBlob Comparison", True)

st.sidebar.markdown("---")
st.sidebar.markdown("<p style='color:#4B5563; font-size:0.75rem; font-family:Share Tech Mono,monospace;'>Built by <b style='color:#00FF88;'>Aravind Damera</b><br>Codec Technologies · 2026<br>NLP · VADER · TextBlob · ML</p>", unsafe_allow_html=True)

filtered = df[df['topic'].isin(selected_topic) & df['sentiment'].isin(selected_sentiment)].head(tweet_count)

# ── KPI ROW ──
total = len(filtered)
pos_count = len(filtered[filtered['predicted_label'] == 'positive'])
neg_count = len(filtered[filtered['predicted_label'] == 'negative'])
neu_count = len(filtered[filtered['predicted_label'] == 'neutral'])
pos_pct = (pos_count / total * 100) if total > 0 else 0
neg_pct = (neg_count / total * 100) if total > 0 else 0

c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.markdown(f'<div class="kpi-card kpi-tot"><div class="kpi-icon">🐦</div><div class="kpi-val">{total:,}</div><div class="kpi-lbl">TOTAL TWEETS</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown(f'<div class="kpi-card kpi-pos"><div class="kpi-icon">😊</div><div class="kpi-val">{pos_count:,}</div><div class="kpi-lbl">POSITIVE</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown(f'<div class="kpi-card kpi-neg"><div class="kpi-icon">😠</div><div class="kpi-val">{neg_count:,}</div><div class="kpi-lbl">NEGATIVE</div></div>', unsafe_allow_html=True)
with c4:
    st.markdown(f'<div class="kpi-card kpi-neu"><div class="kpi-icon">😐</div><div class="kpi-val">{neu_count:,}</div><div class="kpi-lbl">NEUTRAL</div></div>', unsafe_allow_html=True)
with c5:
    st.markdown(f'<div class="kpi-card kpi-pos"><div class="kpi-icon">📈</div><div class="kpi-val">{pos_pct:.1f}%</div><div class="kpi-lbl">POSITIVE RATE</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── TABS ──
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Overview", "🔍 Deep Analysis", "☁️ Word Cloud",
    "🤖 ML Classifier", "⚡ Live Analyser", "🐦 Tweet Feed"
])

# ══ TAB 1: OVERVIEW ══
with tab1:
    st.markdown('<div class="sec-tag">// 01 — OVERVIEW</div><div class="sec-title">SENTIMENT DISTRIBUTION</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        sent_counts = filtered['predicted_label'].value_counts()
        colors_pie = {'positive': '#00FF88', 'negative': '#FF4444', 'neutral': '#A855F7'}
        fig = go.Figure(data=[go.Pie(
            labels=[s.upper() for s in sent_counts.index],
            values=sent_counts.values,
            hole=0.55,
            marker=dict(colors=[colors_pie.get(s, '#888') for s in sent_counts.index],
                       line=dict(color='#04050F', width=3)),
            textfont=dict(size=13, color='white')
        )])
        fig.update_layout(
            title=dict(text='Overall Sentiment Split', font=dict(color='#E0E0F0', size=14)),
            paper_bgcolor='#080A18', plot_bgcolor='#080A18',
            font=dict(color='#E0E0F0'),
            legend=dict(bgcolor='#080A18', font=dict(color='#E0E0F0')),
            margin=dict(t=50, b=20, l=20, r=20),
            annotations=[dict(text=f'<b>{total}</b><br>Tweets', x=0.5, y=0.5,
                             font=dict(size=16, color='#00D4FF'), showarrow=False)]
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        topic_sent = filtered.groupby(['topic', 'predicted_label']).size().unstack(fill_value=0)
        fig2 = go.Figure()
        for sent, color in [('positive', '#00FF88'), ('negative', '#FF4444'), ('neutral', '#A855F7')]:
            if sent in topic_sent.columns:
                fig2.add_trace(go.Bar(
                    name=sent.upper(),
                    x=[t.split('&')[0].strip() for t in topic_sent.index],
                    y=topic_sent[sent],
                    marker_color=color,
                    marker_line_color='#04050F',
                    marker_line_width=1
                ))
        fig2.update_layout(
            barmode='group',
            title=dict(text='Sentiment by Topic', font=dict(color='#E0E0F0', size=14)),
            paper_bgcolor='#080A18', plot_bgcolor='#080A18',
            font=dict(color='#E0E0F0'),
            legend=dict(bgcolor='#080A18'),
            xaxis=dict(gridcolor='#151830', tickfont=dict(size=10)),
            yaxis=dict(gridcolor='#151830'),
            margin=dict(t=50, b=20, l=20, r=20)
        )
        st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        hourly = filtered.groupby(['hour', 'predicted_label']).size().unstack(fill_value=0).reset_index()
        fig3 = go.Figure()
        for sent, color in [('positive', '#00FF88'), ('negative', '#FF4444'), ('neutral', '#A855F7')]:
            if sent in hourly.columns:
                fig3.add_trace(go.Scatter(
                    x=hourly['hour'], y=hourly[sent],
                    name=sent.upper(), line=dict(color=color, width=2.5),
                    fill='tozeroy', fillcolor=color.replace(')', ',0.07)').replace('rgb', 'rgba') if 'rgb' in color else color + '12',
                    mode='lines+markers', marker=dict(size=5)
                ))
        fig3.update_layout(
            title=dict(text='Hourly Tweet Activity', font=dict(color='#E0E0F0', size=14)),
            paper_bgcolor='#080A18', plot_bgcolor='#080A18',
            font=dict(color='#E0E0F0'),
            xaxis=dict(title='Hour of Day', gridcolor='#151830'),
            yaxis=dict(title='Tweet Count', gridcolor='#151830'),
            legend=dict(bgcolor='#080A18'),
            margin=dict(t=50, b=20, l=20, r=20)
        )
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        day_order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        day_sent = filtered.groupby(['day', 'predicted_label']).size().unstack(fill_value=0)
        day_sent = day_sent.reindex([d for d in day_order if d in day_sent.index])
        fig4 = go.Figure()
        for sent, color in [('positive', '#00FF88'), ('negative', '#FF4444'), ('neutral', '#A855F7')]:
            if sent in day_sent.columns:
                fig4.add_trace(go.Bar(
                    name=sent.upper(), x=day_sent.index, y=day_sent[sent],
                    marker_color=color, marker_line_color='#04050F', marker_line_width=1
                ))
        fig4.update_layout(
            barmode='stack',
            title=dict(text='Daily Sentiment Pattern', font=dict(color='#E0E0F0', size=14)),
            paper_bgcolor='#080A18', plot_bgcolor='#080A18',
            font=dict(color='#E0E0F0'),
            xaxis=dict(gridcolor='#151830'),
            yaxis=dict(gridcolor='#151830'),
            legend=dict(bgcolor='#080A18'),
            margin=dict(t=50, b=20, l=20, r=20)
        )
        st.plotly_chart(fig4, use_container_width=True)

# ══ TAB 2: DEEP ANALYSIS ══
with tab2:
    st.markdown('<div class="sec-tag">// 02 — DEEP ANALYSIS</div><div class="sec-title">NLP SENTIMENT SCORES</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        fig = px.histogram(
            filtered, x='vader_compound', color='predicted_label',
            nbins=40, title='VADER Compound Score Distribution',
            color_discrete_map={'positive': '#00FF88', 'negative': '#FF4444', 'neutral': '#A855F7'},
            barmode='overlay'
        )
        fig.update_layout(paper_bgcolor='#080A18', plot_bgcolor='#080A18',
                         font=dict(color='#E0E0F0'), legend=dict(bgcolor='#080A18'),
                         xaxis=dict(gridcolor='#151830'), yaxis=dict(gridcolor='#151830'))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        if show_textblob:
            fig2 = px.scatter(
                filtered.sample(min(200, len(filtered))),
                x='vader_compound', y='textblob_polarity',
                color='predicted_label', size='likes',
                color_discrete_map={'positive': '#00FF88', 'negative': '#FF4444', 'neutral': '#A855F7'},
                title='VADER vs TextBlob Comparison',
                labels={'vader_compound': 'VADER Score', 'textblob_polarity': 'TextBlob Polarity'},
                opacity=0.75
            )
            fig2.update_layout(paper_bgcolor='#080A18', plot_bgcolor='#080A18',
                              font=dict(color='#E0E0F0'), legend=dict(bgcolor='#080A18'),
                              xaxis=dict(gridcolor='#151830'), yaxis=dict(gridcolor='#151830'))
            st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        fig3 = px.box(
            filtered, x='predicted_label', y='vader_compound',
            color='predicted_label',
            color_discrete_map={'positive': '#00FF88', 'negative': '#FF4444', 'neutral': '#A855F7'},
            title='Score Distribution by Sentiment Class'
        )
        fig3.update_layout(paper_bgcolor='#080A18', plot_bgcolor='#080A18',
                          font=dict(color='#E0E0F0'), legend=dict(bgcolor='#080A18'),
                          xaxis=dict(gridcolor='#151830'), yaxis=dict(gridcolor='#151830'),
                          showlegend=False)
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        fig4 = px.scatter(
            filtered.sample(min(200, len(filtered))),
            x='textblob_polarity', y='textblob_subjectivity',
            color='predicted_label',
            color_discrete_map={'positive': '#00FF88', 'negative': '#FF4444', 'neutral': '#A855F7'},
            title='Polarity vs Subjectivity (TextBlob)',
            opacity=0.7
        )
        fig4.update_layout(paper_bgcolor='#080A18', plot_bgcolor='#080A18',
                          font=dict(color='#E0E0F0'), legend=dict(bgcolor='#080A18'),
                          xaxis=dict(gridcolor='#151830'), yaxis=dict(gridcolor='#151830'))
        st.plotly_chart(fig4, use_container_width=True)

# ══ TAB 3: WORD CLOUD ══
with tab3:
    st.markdown('<div class="sec-tag">// 03 — WORD CLOUD</div><div class="sec-title">MOST FREQUENT WORDS</div>', unsafe_allow_html=True)

    wc_col1, wc_col2, wc_col3 = st.columns(3)
    sent_colors = {'positive': '#00FF88', 'negative': '#FF4444', 'neutral': '#A855F7'}
    sent_cmaps = {'positive': 'Greens', 'negative': 'Reds', 'neutral': 'Purples'}

    for col, sent in zip([wc_col1, wc_col2, wc_col3], ['positive', 'negative', 'neutral']):
        with col:
            texts = filtered[filtered['predicted_label'] == sent]['text']
            clean_texts = ' '.join([re.sub(r'http\S+|@\w+|#\w+|[^a-zA-Z\s]', ' ', t) for t in texts])
            stop_extra = {'will', 'just', 'been', 'like', 'really', 'now', 'more', 'very', 'so', 'can', 'the', 'is', 'are', 'was', 'it', 'this', 'that', 'in', 'of', 'to', 'and', 'a', 'for', 'on', 'at', 'with', 'have', 'has', 'had'}

            if clean_texts.strip():
                wc = WordCloud(
                    width=400, height=280,
                    background_color='#080A18',
                    colormap=sent_cmaps[sent],
                    max_words=60,
                    stopwords=stop_extra,
                    prefer_horizontal=0.8,
                    min_font_size=9
                ).generate(clean_texts)

                fig, ax = plt.subplots(figsize=(5, 3.5), facecolor='#080A18')
                ax.imshow(wc, interpolation='bilinear')
                ax.axis('off')
                ax.set_title(f'{sent.upper()} TWEETS',
                           color=sent_colors[sent], fontsize=11,
                           fontweight='bold', pad=8,
                           fontfamily='monospace')
                fig.tight_layout(pad=0.5)
                st.pyplot(fig)
                plt.close()
                count = len(texts)
                st.markdown(f"<p style='text-align:center; color:#4B5563; font-size:0.75rem; font-family:Share Tech Mono,monospace;'>{count} tweets analysed</p>", unsafe_allow_html=True)

# ══ TAB 4: ML CLASSIFIER ══
with tab4:
    st.markdown('<div class="sec-tag">// 04 — ML CLASSIFIER</div><div class="sec-title">TFIDF + LOGISTIC REGRESSION</div>', unsafe_allow_html=True)

    if st.button("🚀 Train ML Sentiment Classifier"):
        with st.spinner("Training NLP classifier..."):
            label_map = {'positive': 2, 'neutral': 1, 'negative': 0}
            X = df['text']
            y = df['predicted_label'].map(label_map)

            tfidf = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), stop_words='english')
            X_vec = tfidf.fit_transform(X)
            X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, random_state=42, stratify=y)

            model = LogisticRegression(max_iter=1000, random_state=42, C=1.0)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)

            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("✅ Accuracy", f"{acc:.4f}")
            mc2.metric("📊 Test Samples", f"{len(y_test):,}")
            mc3.metric("🧠 Features", "3,000 TF-IDF")
            mc4.metric("📐 N-grams", "1 & 2")

            col1, col2 = st.columns(2)
            with col1:
                cm = confusion_matrix(y_test, y_pred)
                fig, ax = plt.subplots(figsize=(5, 4), facecolor='#080A18')
                ax.set_facecolor('#080A18')
                sns.heatmap(cm, annot=True, fmt='d', cmap='RdPu', ax=ax,
                           xticklabels=['NEG', 'NEU', 'POS'],
                           yticklabels=['NEG', 'NEU', 'POS'],
                           linewidths=1, linecolor='#04050F')
                ax.set_title('Confusion Matrix', color='#E0E0F0', fontweight='bold', pad=10)
                ax.tick_params(colors='#888')
                st.pyplot(fig)
                plt.close()

            with col2:
                label_names = ['NEGATIVE', 'NEUTRAL', 'POSITIVE']
                report = classification_report(y_test, y_pred, target_names=label_names, output_dict=True)
                report_df = pd.DataFrame(report).T.iloc[:3][['precision', 'recall', 'f1-score']]
                fig2, ax2 = plt.subplots(figsize=(5, 4), facecolor='#080A18')
                ax2.set_facecolor('#080A18')
                x_pos = np.arange(len(report_df))
                width = 0.25
                for i, (metric, color) in enumerate([('precision', '#00FF88'), ('recall', '#00D4FF'), ('f1-score', '#A855F7')]):
                    ax2.bar(x_pos + i * width, report_df[metric], width, label=metric.upper(), color=color, alpha=0.85)
                ax2.set_xticks(x_pos + width)
                ax2.set_xticklabels(report_df.index, color='#888', fontsize=9)
                ax2.set_title('Classification Metrics', color='#E0E0F0', fontweight='bold')
                ax2.tick_params(colors='#888')
                ax2.legend(facecolor='#151830', labelcolor='#E0E0F0', fontsize=8)
                for spine in ax2.spines.values(): spine.set_color('#151830')
                ax2.set_ylim(0, 1.1)
                ax2.yaxis.grid(True, color='#151830')
                st.pyplot(fig2)
                plt.close()

            st.markdown("#### 🔑 Top Predictive Words per Class")
            feat_names = tfidf.get_feature_names_out()
            coefs = model.coef_
            class_names = ['NEGATIVE', 'NEUTRAL', 'POSITIVE']
            cols = st.columns(3)
            colors = ['#FF4444', '#A855F7', '#00FF88']
            for ci, (col, cname, color) in enumerate(zip(cols, class_names, colors)):
                with col:
                    top_idx = np.argsort(coefs[ci])[-12:][::-1]
                    top_words = [(feat_names[i], coefs[ci][i]) for i in top_idx]
                    fig, ax = plt.subplots(figsize=(4, 4), facecolor='#080A18')
                    ax.set_facecolor('#080A18')
                    words, scores = zip(*top_words)
                    ax.barh(range(len(words)), scores, color=color, alpha=0.8)
                    ax.set_yticks(range(len(words)))
                    ax.set_yticklabels(words, color='#C0C0D8', fontsize=8)
                    ax.set_title(cname, color=color, fontweight='bold', fontsize=10)
                    ax.tick_params(colors='#888')
                    for spine in ax.spines.values(): spine.set_color('#151830')
                    ax.xaxis.grid(True, color='#151830')
                    st.pyplot(fig)
                    plt.close()
    else:
        st.info("👆 'Train ML Sentiment Classifier' button click cheyyi!")

# ══ TAB 5: LIVE ANALYSER ══
with tab5:
    st.markdown('<div class="sec-tag">// 05 — LIVE ANALYSER</div><div class="sec-title">REAL-TIME SENTIMENT DETECTOR</div>', unsafe_allow_html=True)

    user_text = st.text_area(
        "🐦 Enter any tweet or text to analyse:",
        placeholder="e.g. India won the World Cup! This is the greatest moment ever! 🏆🇮🇳",
        height=120
    )

    col_btn1, col_btn2, _ = st.columns([1, 1, 3])
    with col_btn1:
        analyse_btn = st.button("⚡ ANALYSE NOW", use_container_width=True)
    with col_btn2:
        sample_btn = st.button("🎲 Random Tweet", use_container_width=True)

    if sample_btn:
        user_text = df.sample(1)['text'].values[0]
        st.markdown(f"<div style='background:#080A18; border:1px solid #151830; border-radius:10px; padding:14px; font-size:0.9rem; color:#C0C0D8; margin-bottom:10px;'>📌 {user_text}</div>", unsafe_allow_html=True)

    if analyse_btn and user_text.strip():
        analyser = SentimentIntensityAnalyzer()
        clean = re.sub(r'http\S+|@\w+|#\w+|[^a-zA-Z\s!?.,]', ' ', user_text).strip()
        vs = analyser.polarity_scores(clean)
        tb = TextBlob(clean)
        compound = vs['compound']

        if compound >= 0.05:
            sentiment = "POSITIVE"
            emoji = "😊"
            css_class = "live-result-pos"
            color = "#00FF88"
        elif compound <= -0.05:
            sentiment = "NEGATIVE"
            emoji = "😠"
            css_class = "live-result-neg"
            color = "#FF4444"
        else:
            sentiment = "NEUTRAL"
            emoji = "😐"
            css_class = "live-result-neu"
            color = "#A855F7"

        col1, col2 = st.columns([1, 1])
        with col1:
            st.markdown(f"""
            <div class="{css_class}">
                <div class="result-emoji">{emoji}</div>
                <div class="result-label" style="color:{color};">{sentiment}</div>
                <div style="font-family:'Share Tech Mono',monospace; font-size:0.75rem; color:#6B7280; margin-top:8px;">
                    VADER Compound: <span style="color:{color};">{compound:+.4f}</span>
                </div>
            </div>""", unsafe_allow_html=True)

        with col2:
            fig = go.Figure(go.Bar(
                x=['Positive', 'Negative', 'Neutral'],
                y=[vs['pos'], vs['neg'], vs['neu']],
                marker_color=['#00FF88', '#FF4444', '#A855F7'],
                text=[f"{v:.3f}" for v in [vs['pos'], vs['neg'], vs['neu']]],
                textposition='auto'
            ))
            fig.update_layout(
                title='VADER Score Breakdown',
                paper_bgcolor='#080A18', plot_bgcolor='#080A18',
                font=dict(color='#E0E0F0'),
                xaxis=dict(gridcolor='#151830'),
                yaxis=dict(gridcolor='#151830', range=[0, 1]),
                margin=dict(t=40, b=20, l=20, r=20),
                height=280
            )
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")
        lc1, lc2, lc3, lc4 = st.columns(4)
        lc1.metric("🎯 VADER Compound", f"{compound:+.4f}")
        lc2.metric("😊 Positive Score", f"{vs['pos']:.3f}")
        lc3.metric("😠 Negative Score", f"{vs['neg']:.3f}")
        lc4.metric("📝 TextBlob Polarity", f"{tb.sentiment.polarity:+.4f}")

    elif analyse_btn:
        st.warning("⚠️ Please enter some text to analyse!")

# ══ TAB 6: TWEET FEED ══
with tab6:
    st.markdown('<div class="sec-tag">// 06 — TWEET FEED</div><div class="sec-title">SIMULATED TWEET STREAM</div>', unsafe_allow_html=True)

    feed_filter = st.selectbox("Filter Feed:", ["All", "Positive Only", "Negative Only", "Neutral Only"])
    feed_topic = st.selectbox("Topic Filter:", ["All Topics"] + df['topic'].unique().tolist())

    feed_df = filtered.copy()
    if feed_filter == "Positive Only": feed_df = feed_df[feed_df['predicted_label'] == 'positive']
    elif feed_filter == "Negative Only": feed_df = feed_df[feed_df['predicted_label'] == 'negative']
    elif feed_filter == "Neutral Only": feed_df = feed_df[feed_df['predicted_label'] == 'neutral']
    if feed_topic != "All Topics": feed_df = feed_df[feed_df['topic'] == feed_topic]

    st.markdown(f"<p style='color:#4B5563; font-family:Share Tech Mono,monospace; font-size:0.75rem;'>Showing {min(30, len(feed_df))} of {len(feed_df)} tweets</p>", unsafe_allow_html=True)

    for _, row in feed_df.head(30).iterrows():
        sent = row['predicted_label']
        css = f"tweet-{sent}"
        badge_css = f"badge-{sent}"
        score = row['vader_compound']
        emoji = "😊" if sent == "positive" else "😠" if sent == "negative" else "😐"
        st.markdown(f"""
        <div class="tweet-card {css}">
            <div class="tweet-text">{row['text']}</div>
            <div class="tweet-meta">
                <span>👤 {row['username']}</span>
                <span>🏷️ {row['topic']}</span>
                <span>❤️ {row['likes']}</span>
                <span>🔄 {row['retweets']}</span>
                <span>⏰ {row['hour']}:00</span>
                <span class="{badge_css}">{emoji} {sent.upper()} ({score:+.3f})</span>
            </div>
        </div>""", unsafe_allow_html=True)

# ── FOOTER ──
st.markdown("""
<div class="footer">
    🧠 SentimentIQ · Built by <b style='color:#00FF88;'>Aravind Damera</b> · Codec Technologies Industrial Project · 2026<br>
    Python · Streamlit · VADER NLP · TextBlob · scikit-learn · Plotly · WordCloud
</div>
""", unsafe_allow_html=True)
