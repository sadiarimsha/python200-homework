# Video link: https://youtu.be/k-juUfSBR4c

import os
import requests
from dotenv import load_dotenv
from supabase import create_client
from openai import OpenAI
from prefect import flow, task

from weather_model import WeatherClassifier

load_dotenv()

supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
classifier = WeatherClassifier("models/weather_classifier.pkl")

LATITUDE = 41.75
LONGITUDE = -88.15

DAILY_VARIABLES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
]

SYSTEM_PROMPT = (
    "You write short running tips for a weather app. "
    "You get one day of weather plus a model's prediction about whether it is good for running. "
    "Reply with exactly one practical sentence. No bullet points, no headers."
)


@task(retries=2, retry_delay_seconds=10)
def extract():
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": "2023-01-01",
        "end_date": "2023-12-31",
        "daily": DAILY_VARIABLES,
        "timezone": "America/Chicago",
    }
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    daily = response.json()["daily"]

    # the API gives one list per variable, so I turn it into one dict per day
    rows = []
    for i in range(len(daily["time"])):
        row = {
            "date": daily["time"][i],
            "temperature_2m_max": daily["temperature_2m_max"][i],
            "temperature_2m_min": daily["temperature_2m_min"][i],
            "precipitation_sum": daily["precipitation_sum"][i],
            "wind_speed_10m_max": daily["wind_speed_10m_max"][i],
        }
        rows.append(row)

    print(f"Extracted {len(rows)} records from Open-Meteo")
    return rows


@task(retries=2, retry_delay_seconds=5)
def load_raw(rows):
    response = supabase.table("weather_raw").upsert(rows, on_conflict="date").execute()
    print(f"Upserted {len(response.data)} rows into weather_raw")


@task
def transform(raw_rows):
    # incremental check: find the dates that are already enriched and skip them
    result = supabase.table("weather_enriched").select("date").execute()
    done_dates = set()
    for item in result.data:
        done_dates.add(item["date"])

    new_rows = []
    for row in raw_rows:
        if row["date"] not in done_dates:
            new_rows.append(row)

    print(f"{len(new_rows)} records to transform, skipping {len(done_dates)} already enriched")

    if len(new_rows) == 0:
        print("Nothing new to transform.")
        return []

    predictions = classifier.predict(new_rows)

    enrichment_records = []
    for i in range(len(new_rows)):
        row = new_rows[i]
        prediction = predictions[i]

        is_good = prediction.label == "good"
        confidence = round(float(prediction.probability), 4)

        if is_good:
            verdict = "good for running"
        else:
            verdict = "not ideal for running"

        user_message = (
            f"Date: {row['date']}\n"
            f"High: {row['temperature_2m_max']} C, Low: {row['temperature_2m_min']} C\n"
            f"Precipitation: {row['precipitation_sum']} mm\n"
            f"Max wind: {row['wind_speed_10m_max']} km/h\n"
            f"Model prediction: {verdict} (confidence {confidence:.0%})"
        )

        try:
            response = openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                max_tokens=100,
            )
            summary = response.choices[0].message.content.strip()
            if summary == "":
                summary = "Recommendation unavailable."
        except Exception as error:
            print(f"LLM failed for {row['date']}: {error}")
            summary = "Recommendation unavailable."

        enrichment_records.append({
            "date": row["date"],
            "good_for_running": is_good,
            "confidence": confidence,
            "llm_summary": summary,
        })

        if (i + 1) % 50 == 0:
            print(f"Enriched {i + 1} of {len(new_rows)} records")

    print(f"Transform done: {len(enrichment_records)} records enriched")
    return enrichment_records


@task(retries=2, retry_delay_seconds=5)
def load_enriched(enrichment_records):
    if len(enrichment_records) == 0:
        print("No new enrichment records to load.")
        return

    response = (
        supabase.table("weather_enriched")
        .upsert(enrichment_records, on_conflict="date")
        .execute()
    )
    print(f"Upserted {len(response.data)} rows into weather_enriched")


@flow(log_prints=True)
def etl_pipeline():
    raw_rows = extract()
    load_raw(raw_rows)
    enrichment_records = transform(raw_rows)
    load_enriched(enrichment_records)
    print("ETL pipeline finished.")


if __name__ == "__main__":
    etl_pipeline()