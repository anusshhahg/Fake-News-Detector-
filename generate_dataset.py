"""
generate_dataset.py
--------------------
Generates a synthetic, labeled fake-vs-real news dataset (data/news.csv).

NOTE: This synthetic dataset exists so the project runs end-to-end out of the
box with no external downloads. For a production-grade model, swap in a
real-world dataset such as the Kaggle "Fake and Real News Dataset"
(https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset),
keeping the same two columns: `text` and `label` (1 = REAL, 0 = FAKE).
"""

import random
import csv
import os

random.seed(42)

TOPICS = [
    "the economy", "a new vaccine", "the national election", "climate policy",
    "a tech company merger", "a celebrity scandal", "a sports championship",
    "government spending", "a natural disaster", "space exploration",
    "immigration policy", "a stock market crash", "a viral social media trend",
    "a scientific breakthrough", "a public health warning", "a political rally",
    "a corporate data breach", "an education reform bill", "a wildlife conservation effort",
    "a cryptocurrency surge",
]

REAL_TEMPLATES = [
    "Officials confirmed on {day} that {topic} will be reviewed following a committee meeting held in the capital.",
    "According to a report released by researchers, {topic} shows measurable progress over the past year.",
    "The government announced updated guidelines regarding {topic}, citing data collected from multiple independent studies.",
    "Local authorities issued a statement clarifying details about {topic} after weeks of public inquiry.",
    "A peer-reviewed study published this week examined {topic} and found consistent results across three separate trials.",
    "Representatives from several organizations met to discuss {topic}, agreeing on a set of next steps.",
    "Data released by the statistics bureau indicates a gradual change linked to {topic} over the last quarter.",
    "The spokesperson explained that {topic} would be addressed through a formal policy review process.",
    "Experts interviewed by multiple news outlets agreed that {topic} requires further long-term monitoring.",
    "An official press briefing outlined the current status of {topic}, based on verified figures from the relevant department.",
]

FAKE_TEMPLATES = [
    "You won't BELIEVE what they're hiding about {topic} — click here before it's DELETED forever!!!",
    "SHOCKING: Secret insider reveals the TRUTH about {topic} that the media refuses to show you.",
    "BREAKING!!! {topic} is a total HOAX according to anonymous sources who wish to remain unnamed.",
    "Doctors HATE this one trick that instantly solves {topic} — governments don't want you to know!",
    "Leaked documents PROVE that {topic} was staged by a secret group controlling the world behind closed doors.",
    "This ONE weird fact about {topic} will change your life forever, share before they take it down!",
    "Exclusive: {topic} is actually a cover-up, according to a mysterious whistleblower nobody can verify.",
    "Wake up people! {topic} is all part of a massive conspiracy nobody in the mainstream media dares to mention.",
    "URGENT WARNING: {topic} is far more dangerous than officials admit, share this NOW to save your family!",
    "Unverified rumor spreading online claims {topic} was faked using actors paid by unnamed billionaires.",
]

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def make_row(is_real: bool) -> str:
    topic = random.choice(TOPICS)
    template = random.choice(REAL_TEMPLATES if is_real else FAKE_TEMPLATES)
    day = random.choice(DAYS)
    text = template.format(topic=topic, day=day)
    if is_real:
        extra = random.choice([
            "Follow-up coverage is expected once further verification is complete.",
            "Additional details will be published as they become available.",
            "The full report can be accessed through the official government website.",
            "Analysts noted the findings align with previous quarterly assessments.",
        ])
    else:
        extra = random.choice([
            "Thousands have already shared this before it gets taken offline!",
            "Mainstream media won't touch this story — figure out why.",
            "Forward this to everyone you know right now, don't wait!",
            "Sources refused to be named because 'they' are always watching.",
        ])
    return f"{text} {extra}"


def build_dataset(n_per_class: int = 300):
    rows = []
    for _ in range(n_per_class):
        rows.append((make_row(True), 1))
        rows.append((make_row(False), 0))
    random.shuffle(rows)
    return rows


def main():
    os.makedirs("data", exist_ok=True)
    rows = build_dataset(n_per_class=300)
    out_path = os.path.join("data", "news.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label"])
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
