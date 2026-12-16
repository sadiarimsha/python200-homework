# Video: https://youtu.be/GpHullp7Jn8

import os

from dotenv import load_dotenv
from openai import OpenAI
from prefect import flow, task
from supabase import create_client

from weather_model import WeatherClassifier

load_dotenv()

supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))
client = OpenAI()

FALLBACK = "No recommendation available."

SYSTEM_PROMPT = """You are a running coach. You will be given one day's
weather and a prediction about whether it is good for running.
Write exactly one sentence recommending what the runner should do that day.
Mention the weather detail that matters most. Do not disagree with the
prediction. Output only the sentence."""


def make_user_message(raw_row, record):
    features = ", ".join(
        f"{key}: {value}"
        for key, value in raw_row.items()
        if key not in ("id", "date", "created_at")
    )
    if record["good_for_running"]:
        prediction = "good for running"
    else:
        prediction = "not good for running"
    return (
        f"Date: {raw_row['date']}\n"
        f"Weather: {features}\n"
        f"Model prediction: {prediction} "
        f"(probability the day is good: {record['confidence']:.0%})"
    )


@task
def read_data():
    raw_rows = supabase.table("weather_raw").select("*").order("date").execute().data
    enriched_rows = supabase.table("weather_enriched").select("date").execute().data

    done_dates = {row["date"] for row in enriched_rows}
    todo = [row for row in raw_rows if row["date"] not in done_dates]

    print(f"Raw records: {len(raw_rows)}")
    print(f"Already enriched: {len(enriched_rows)}")
    print(f"To process this run: {len(todo)}")
    return todo


@task
def classify(todo):
    if len(todo) == 0:
        print("Nothing to classify")
        return []

    classifier = WeatherClassifier("models/weather_classifier.pkl")
    predictions = classifier.predict(todo)

    records = []
    for row, prediction in zip(todo, predictions):
        records.append(
            {
                "date": row["date"],
                "good_for_running": prediction.label == "good",
                "confidence": float(prediction.probability),
            }
        )

    good_days = sum(1 for r in records if r["good_for_running"])
    confidences = [r["confidence"] for r in records]
    print(f"Days classified as good: {good_days} out of {len(records)}")
    print(f"Confidence range: {min(confidences):.2f} to {max(confidences):.2f}")
    return records


@task
def enrich(todo, records):
    for i, (row, record) in enumerate(zip(todo, records), start=1):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": make_user_message(row, record)},
                ],
            )
            summary = response.choices[0].message.content.strip()
            if summary == "" or len(summary) > 300:
                summary = FALLBACK
        except Exception as error:
            print(f"API error on {record['date']}: {error}")
            summary = FALLBACK

        record["llm_summary"] = summary

        if i % 50 == 0:
            print(f"Enriched {i} of {len(records)} records")

    return records


@task
def load(records):
    if len(records) == 0:
        print("Rows upserted: 0")
        return

    response = (
        supabase.table("weather_enriched").upsert(records, on_conflict="date").execute()
    )
    print(f"Rows upserted: {len(response.data)}")


def verify():
    total = supabase.table("weather_enriched").select("date", count="exact").execute()
    print(f"Total rows in weather_enriched: {total.count}")

    sample = (
        supabase.table("weather_enriched")
        .select("date, good_for_running, confidence, llm_summary")
        .order("date")
        .limit(5)
        .execute()
    )
    for row in sample.data:
        print(row)

    good = (
        supabase.table("weather_enriched")
        .select("date", count="exact")
        .eq("good_for_running", True)
        .execute()
    )
    print(f"Days good for running: {good.count}")

# Most summaries match the weather and the prediction. A good one is
# 2023-03-22: it had 9.0 mm of rain, the model said skip, and the summary
# names the rain. One that seems off is 2023-01-04: the summary gives "a
# prediction of not good for running" as a reason, so it repeats the model
# instead of explaining the weather. My prompt tells the LLM not to disagree
# with the prediction, and it can't see which feature the model used. I also
# saw 2023-03-26 blame wind in one run and rain in the next, so the
# reasons can change between runs.

@flow(log_prints=True)
def weather_flow():
    todo = read_data()
    records = classify(todo)
    records = enrich(todo, records)
    load(records)
    verify()


if __name__ == "__main__":
    weather_flow()

# Reflection
# My classifier was trained on Chicago weather data, but I loaded Naperville
# weather in Week 9, so I would not expect the predictions to be perfectly
# accurate. The model learned what a good running day means for Chicago's
# climate, so a day that is normal in Naperville can look slightly unusual
# to it. The two cities are close together and have similar weather, though,
# so I expect the predictions to still be reasonable, just less reliable on
# borderline days.
#
# The LLM can't override the classifier. It only gets the prediction as part
# of its prompt and writes a sentence about it, and my prompt even tells it
# not to disagree, so it is purely additive. The good side is that the label
# stays consistent and reproducible. The bad side is that if the classifier
# is wrong, the LLM will confidently explain the wrong answer and make it
# sound believable, like the summary that used the prediction as its reason.
#
# With 50,000 records, my main concern would be latency, then cost. My run
# took about 5 minutes for 366 records, so 50,000 would take over 10 hours
# because I call the API one record at a time. gpt-4o-mini is cheap, but
# 50,000 calls still add up. I would send requests in parallel with a rate
# limit, retry failed calls, and upsert in batches so one crash doesn't lose
# everything, since my script only loads at the end. I would also keep the
# incremental check so nothing is processed twice.
