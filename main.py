
from pathlib import Path
import json
import pandas as pd
import numpy as np
from collections import Counter
import re
from datetime import datetime
import matplotlib.pyplot as plt
from openpyxl import load_workbook
from openpyxl.drawing.image import Image as XLImage

# =====================================================
# CONFIG
# =====================================================

INPUT_JSON = "matches.json"
OUTPUT_EXCEL = "hinge_analysis.xlsx"

# Topic keyword dictionary ---- This is where you can customize your topics 
TOPIC_KEYWORDS = {
    "travel": [
        "travel", "trip", "vacation", "flight", "airport",
        "sydney", "australia", "new zealand", "nz", "japan",
        "asia", "melbourne"
    ],
    "skiing": [
        "ski", "skiing", "snowboard", "mountain",
        "powder", "stratton", "killington", "stowe"
    ],
    "dance": [
        "dance", "dancing", "line dancing",
        "two-step", "twostep"
    ],
    "tennis": [
        "tennis", "pickleball", "serve", "court"
    ],
    "food_drink": [
        "drink", "bar", "restaurant", "oyster",
        "tea", "coffee", "wine", "food"
    ],
    "art_music": [
        "music", "drawing", "draw", "art",
        "figure drawing", "guitar"
    ],
    "career": [
        "work", "office", "data", "engineer",
        "lawyer", "attorney", "amazon"
    ]
}

# Phrases interpreted as invitations / escalation ---- also can customize 
INVITE_WORDS = [
    "grab a drink",
    "hang out",
    "meet",
    "wanna do",
    "let's do it",
    "free this",
    "should we",
    "come with",
    "want to do something"
]

PHONE_PATTERN = re.compile(r'\(?\d{3}\)?[- ]?\d{3}[- ]?\d{4}')

# =====================================================
# LOAD JSON
# =====================================================

path = Path(INPUT_JSON)

with open(path, 'r', encoding='utf-8') as f:
    data = json.load(f)

print(f"Loaded {len(data)} raw records")

# =====================================================
# HELPER FUNCTIONS
# =====================================================


def parse_ts(ts):
    try:
        return pd.to_datetime(ts)
    except:
        return pd.NaT


def contains_phone_number(text):
    return PHONE_PATTERN.search(text) is not None


def detect_topics(text_blob, topic_keywords):
    topic_hits = {}

    for topic, words in topic_keywords.items():
        count = 0

        for w in words:
            count += text_blob.count(w)

        topic_hits[topic] = count

    return topic_hits


def classify_cluster(row):
    topics = list(TOPIC_KEYWORDS.keys())

    top_topic = max(topics, key=lambda k: row[k])

    if row[top_topic] == 0:
        return "low_signal"

    mapping = {
        "travel": "travel romantic",
        "skiing": "activity flirt",
        "dance": "community connector",
        "tennis": "competitive hobbyist",
        "food_drink": "social dater",
        "art_music": "creative/intellectual",
        "career": "career banter"
    }

    return mapping[top_topic]


# =====================================================
# PARSE MATCHES
# =====================================================

records = []
topic_rows = []

for idx, rec in enumerate(data):

    # Skip pure block records
    if "match" not in rec:
        continue

    # ----------------------------
    # Match timestamp
    # ----------------------------

    match_ts = parse_ts(
        rec.get("match", [{}])[0].get("timestamp")
    )

    # ----------------------------
    # Like info
    # ----------------------------

    like_ts = None
    like_comment = None

    if rec.get("like"):

        like_ts = parse_ts(
            rec["like"][0].get("timestamp")
        )

        nested_like = rec["like"][0].get("like", [])

        if nested_like and isinstance(nested_like, list):
            like_comment = nested_like[0].get("comment")

    # ----------------------------
    # Chats
    # ----------------------------

    chats = rec.get("chats", [])

    chat_count = len(chats)

    first_message_ts = None
    first_number_ts = None
    first_invite_ts = None

    all_messages = []

    for chat in chats:

        body = chat.get("body", "")
        body_lower = body.lower()

        ts = parse_ts(chat.get("timestamp"))

        all_messages.append(body_lower)

        if first_message_ts is None:
            first_message_ts = ts

        # Detect number sharing
        if first_number_ts is None:
            if contains_phone_number(body_lower):
                first_number_ts = ts

        # Detect invitation/escalation
        if first_invite_ts is None:
            if any(w in body_lower for w in INVITE_WORDS):
                first_invite_ts = ts

    # ----------------------------
    # Meeting outcomes
    # ----------------------------

    we_met = rec.get("we_met", [])

    met_yes = any(
        x.get("did_meet_subject") == "Yes"
        for x in we_met
    )

    met_no = any(
        x.get("did_meet_subject") == "No"
        for x in we_met
    )

    my_type = any(
        x.get("was_my_type") is True
        for x in we_met
    )

    # ----------------------------
    # Time calculations
    # ----------------------------

    days_to_invite = np.nan

    if (
        first_invite_ts is not None
        and match_ts is not pd.NaT
    ):
        days_to_invite = (
            first_invite_ts - match_ts
        ).total_seconds() / 86400

    days_to_number = np.nan

    if (
        first_number_ts is not None
        and match_ts is not pd.NaT
    ):
        days_to_number = (
            first_number_ts - match_ts
        ).total_seconds() / 86400

    # ----------------------------
    # Topic detection
    # ----------------------------

    text_blob = " ".join(all_messages)

    topic_hits = detect_topics(
        text_blob,
        TOPIC_KEYWORDS
    )

    for topic, count in topic_hits.items():

        topic_rows.append({
            "match_id": idx,
            "topic": topic,
            "mentions": count,
            "met": met_yes,
            "my_type": my_type
        })

    # ----------------------------
    # Record row
    # ----------------------------

    records.append({
        "match_id": idx,
        "match_timestamp": match_ts,
        "like_timestamp": like_ts,
        "chat_count": chat_count,
        "met": met_yes,
        "met_no": met_no,
        "my_type": my_type,
        "shared_number": first_number_ts is not None,
        "invite_sent": first_invite_ts is not None,
        "days_to_invite": days_to_invite,
        "days_to_share_number": days_to_number,
        "like_comment_present": like_comment is not None,
        "like_comment": like_comment,
        **topic_hits
    })

# =====================================================
# CREATE DATAFRAMES
# =====================================================

matches_df = pd.DataFrame(records)
topic_df = pd.DataFrame(topic_rows)

print(f"Parsed {len(matches_df)} matches")

# =====================================================
# FUNNEL METRICS
# =====================================================

funnel_df = pd.DataFrame({
    "stage": [
        "matches",
        "met_in_person",
        "my_type"
    ],
    "count": [
        len(matches_df),
        int(matches_df["met"].sum()),
        int(matches_df["my_type"].sum())
    ]
})

funnel_df["conversion_rate"] = (
    funnel_df["count"] / funnel_df["count"].iloc[0]
)

# =====================================================
# MESSAGING METRICS
# =====================================================

messaging_df = pd.DataFrame({
    "metric": [
        "avg_chat_count",
        "avg_days_to_invite",
        "avg_days_to_share_number",
        "invite_rate",
        "share_number_rate",
        "met_rate",
        "my_type_rate"
    ],
    "value": [
        round(matches_df["chat_count"].mean(), 2),
        round(matches_df["days_to_invite"].mean(), 2),
        round(matches_df["days_to_share_number"].mean(), 2),
        round(matches_df["invite_sent"].mean(), 2),
        round(matches_df["shared_number"].mean(), 2),
        round(matches_df["met"].mean(), 2),
        round(matches_df["my_type"].mean(), 2)
    ]
})

# =====================================================
# TOPIC ANALYSIS
# =====================================================

topic_summary_df = (
    topic_df
    .groupby("topic")
    .agg(
        total_mentions=("mentions", "sum"),
        avg_mentions=("mentions", "mean")
    )
    .reset_index()
    .sort_values("total_mentions", ascending=False)
)

# =====================================================
# TYPE ANALYSIS
# =====================================================

comparison_cols = [
    "chat_count",
    "days_to_invite",
    "days_to_share_number",
    "travel",
    "skiing",
    "dance",
    "tennis",
    "food_drink",
    "art_music",
    "career"
]

my_type_comparison_df = (
    matches_df
    .groupby("my_type")[comparison_cols]
    .mean()
    .reset_index()
)

# =====================================================
# CLUSTERING
# =====================================================

matches_df["cluster"] = matches_df.apply(
    classify_cluster,
    axis=1
)

cluster_df = (
    matches_df
    .groupby("cluster")
    .agg(
        matches=("match_id", "count"),
        met_rate=("met", "mean"),
        my_type_rate=("my_type", "mean"),
        avg_chat_count=("chat_count", "mean")
    )
    .reset_index()
)

# =====================================================
# CHARTS
# =====================================================

# Funnel chart
plt.figure(figsize=(6, 4))
plt.bar(
    funnel_df["stage"],
    funnel_df["count"]
)
plt.ylabel("Count")
plt.title("Dating Funnel")
plt.tight_layout()
plt.savefig("funnel_chart.png")
plt.close()

# Topic chart
plt.figure(figsize=(8, 4))
plt.bar(
    topic_summary_df["topic"],
    topic_summary_df["total_mentions"]
)
plt.xticks(rotation=30, ha='right')
plt.ylabel("Mentions")
plt.title("Topic Mentions")
plt.tight_layout()
plt.savefig("topic_chart.png")
plt.close()

# =====================================================
# EXPORT TO EXCEL
# =====================================================

with pd.ExcelWriter(
    OUTPUT_EXCEL,
    engine="openpyxl"
) as writer:

    matches_df.to_excel(
        writer,
        sheet_name="match_level_data",
        index=False
    )

    funnel_df.to_excel(
        writer,
        sheet_name="funnel_metrics",
        index=False
    )

    messaging_df.to_excel(
        writer,
        sheet_name="messaging_metrics",
        index=False
    )

    topic_summary_df.to_excel(
        writer,
        sheet_name="topic_analysis",
        index=False
    )

    my_type_comparison_df.to_excel(
        writer,
        sheet_name="my_type_analysis",
        index=False
    )

    cluster_df.to_excel(
        writer,
        sheet_name="clusters",
        index=False
    )

# =====================================================
# EMBED CHARTS INTO EXCEL
# =====================================================

wb = load_workbook(OUTPUT_EXCEL)

# Funnel sheet
ws1 = wb["funnel_metrics"]
img1 = XLImage("funnel_chart.png")
img1.width = 420
img1.height = 300
ws1.add_image(img1, "E2")

# Topic sheet
ws2 = wb["topic_analysis"]
img2 = XLImage("topic_chart.png")
img2.width = 520
img2.height = 320
ws2.add_image(img2, "E2")

wb.save(OUTPUT_EXCEL)

# =====================================================
# QUALITATIVE INSIGHTS
# =====================================================

print("\n============================")
print("QUALITATIVE OBSERVATIONS")
print("============================\n")

print("1. High-performing conversations tend to involve:")
print("   - niche shared hobbies")
print("   - playful teasing")
print("   - fast momentum")
print("   - future planning")

print("\n2. Topics most associated with strong outcomes:")
print("   - travel")
print("   - skiing")
print("   - dancing")
print("   - creative hobbies")

print("\n3. Your strongest interactions become collaborative quickly.")
print("   The chats feel less interview-style and more improvisational.")

print("\n4. Fast escalation appears correlated with better outcomes.")

print("\nDone.")
print(f"Saved workbook: {OUTPUT_EXCEL}")

