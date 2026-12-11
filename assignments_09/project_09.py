# Video link: https://youtu.be/TPb7o0PgNMU

import os
from datetime import date

import requests
from dotenv import load_dotenv
from supabase import create_client

# Naperville, IL
CITY = "Naperville, IL"
LATITUDE = 41.75
LONGITUDE = -88.15
TIMEZONE = "America/Chicago"


def get_client():
    load_dotenv()
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")

    if not url or not key:
        raise ValueError("SUPABASE_URL or SUPABASE_KEY is missing. Check your .env file.")

    return create_client(url, key)


# Step 1: Extract
def extract():
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": "2023-01-01",
        "end_date": "2023-12-31",
        "daily": [
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_sum",
            "wind_speed_10m_max",
        ],
        "timezone": TIMEZONE,
    }

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    data = response.json()

    print("Status code:", response.status_code)
    print("City:", CITY)
    print("Days received:", len(data["daily"]["time"]))
    print("Units:", data["daily_units"])

    return data["daily"]


# Step 2: Transform
def transform(daily):
    records = []

    for i in range(len(daily["time"])):
        record = {
            "date": daily["time"][i],
            "temperature_2m_max": daily["temperature_2m_max"][i],
            "temperature_2m_min": daily["temperature_2m_min"][i],
            "precipitation_sum": daily["precipitation_sum"][i],
            "wind_speed_10m_max": daily["wind_speed_10m_max"][i],
        }
        records.append(record)

    print("Number of records:", len(records))
    print("First record:", records[0])
    print("Last record:", records[-1])

    # I expect 365 records because 2023 is not a leap year.
    # I got: 365, so it matches what I expected.
    # A different number could mean wrong dates or days missing from the response.

    return records


def count_rows(supabase):
    response = supabase.table("weather_raw").select("date", count="exact").execute()
    return response.count


# Step 3: Load
def load(supabase, records):
    print("Rows before load:", count_rows(supabase))

    response = (
        supabase.table("weather_raw")
        .upsert(records, on_conflict="date")
        .execute()
    )

    print("Upserted", len(response.data), "rows into weather_raw")
    print("Rows after load:", count_rows(supabase))

    # On the second run the row count stays the same. This shows the load is
    # idempotent: upsert updates existing dates instead of adding duplicates.


def days_from_july_4(row):
    difference = date.fromisoformat(row["date"]) - date(2023, 7, 4)
    return abs(difference.days)


# Step 4: Verify
def verify(supabase):
    print("Total rows:", count_rows(supabase))

    earliest = supabase.table("weather_raw").select("date").order("date").limit(1).execute()
    latest = supabase.table("weather_raw").select("date").order("date", desc=True).limit(1).execute()
    print("Earliest date:", earliest.data[0]["date"])
    print("Latest date:", latest.data[0]["date"])

    july = supabase.table("weather_raw").select("*").eq("date", "2023-07-04").execute()

    if july.data:
        print("Row for 2023-07-04:", july.data[0])
    else:
        before = (
            supabase.table("weather_raw").select("*")
            .lt("date", "2023-07-04").order("date", desc=True).limit(1).execute()
        )
        after = (
            supabase.table("weather_raw").select("*")
            .gt("date", "2023-07-04").order("date").limit(1).execute()
        )
        nearest = min(before.data + after.data, key=days_from_july_4)
        print("Nearest row to 2023-07-04:", nearest)


def main():
    supabase = get_client()

    print("\n--- Extract ---")
    daily = extract()

    print("\n--- Transform ---")
    records = transform(daily)

    print("\n--- Load ---")
    load(supabase, records)

    print("\n--- Verify ---")
    verify(supabase)


if __name__ == "__main__":
    main()