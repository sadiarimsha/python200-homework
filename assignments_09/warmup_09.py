import os
from datetime import date

from dotenv import load_dotenv
from supabase import create_client


# --- Supabase Connection ---

# Q1
# supabase-py needs two things:
#   1. The Project URL
#   2. An API key (the anon key, or the newer publishable key)
# The URL is in the "Connect" window at the top of the dashboard.
# The keys are in Project Settings > API Keys.
# They should not be hardcoded because anyone who can see the code (for example
# on GitHub) could use the key to read or change my data.

# Q2
def get_client():
    load_dotenv()
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")

    if not url:
        raise ValueError("SUPABASE_URL is missing. Check your .env file.")
    if not key:
        raise ValueError("SUPABASE_KEY is missing. Check your .env file.")

    return create_client(url, key)


# Q3
# Row Level Security (RLS) is a database rule system that controls which rows
# each user is allowed to read or change.
# I turned it off so my practice scripts can read and write without writing
# access policies first.
# I would keep it on in a real app with many users, such as a patient portal,
# where each person should only see their own records.


# --- supabase-py CRUD ---

# Q1
def insert_test_record(supabase):
    record = {
        "date": date.today().isoformat(),
        "temperature_2m_max": 4.5,
        "temperature_2m_min": -2.0,
        "precipitation_sum": 0.0,
        "wind_speed_10m_max": 15.0,
    }
    response = supabase.table("weather_raw").insert(record).execute()
    print("Inserted:", response.data)


# Running this twice on the same day causes a duplicate key error, because date
# is the primary key. To make it safe, use
# .upsert(record, on_conflict="date") instead of .insert(record).


# Q2
def get_records_by_date_range(supabase, start, end):
    response = (
        supabase.table("weather_raw")
        .select("*")
        .gte("date", start)
        .lte("date", end)
        .order("date")
        .execute()
    )
    return response.data


# Q3
# insert only adds new rows. It fails if the key already exists.
# Example: adding a log entry that should never overwrite an older one.
# upsert adds the row if the key is new, and updates it if the key exists.
# Example: reloading daily weather data when the pipeline runs again.
def safe_upsert(supabase, records):
    response = (
        supabase.table("weather_raw")
        .upsert(records, on_conflict="date")
        .execute()
    )
    print("Rows affected:", len(response.data))


# --- Idempotency ---

# Q1
# Idempotency matters because pipelines fail and get run again. Rerunning should
# not create duplicates or change the final result.
# Example: a pipeline with no unique key inserts 365 rows one at a time and
# crashes after row 180. When restarted, it begins at row 1 again, so the first
# 180 days are in the table twice and totals and averages are wrong.
# (If date is the primary key, a plain insert would instead stop with a
# duplicate key error and never load the remaining days.)


supabase = get_client()
today = date.today().isoformat()

try:
    insert_test_record(supabase)
except Exception as error:
    print("Insert failed:", error)

rows = get_records_by_date_range(supabase, today, today)
print("Rows for today:", rows)

if rows:
    safe_upsert(supabase, rows)