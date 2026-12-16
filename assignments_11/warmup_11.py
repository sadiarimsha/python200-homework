from prefect import task
from prefect.logging import get_run_logger


# --- Prefect Orchestration ---

# Prefect Question 1
# A @task is one single step of work (like extract or load_raw). Prefect
# tracks each task on its own: its state, its logs, and its retries.
# A @flow is the bigger function that calls the tasks in order. It is the
# thing you actually run, and the tasks show up inside it in the UI.
# I would NOT put @task on the Celsius to Fahrenheit helper. It is a
# small calculation in memory with no I/O, so it can't fail the way an
# API call or database write can, and retries or separate logging would
# not help. It would only add clutter to the UI. I'd just call it from
# inside a real task.


# Prefect Question 2
@task(retries=3, retry_delay_seconds=30)
def call_api():
    pass


# Prefect Question 3
# I would open the Prefect UI at http://localhost:4200, click into this
# flow run, and click the transform task (the red Failed one). Then I
# would open its Logs tab. I expect to find:
# - the error traceback with the exception type, the message, and the
#   line that crashed (for example a bad OpenAI key, a missing .pkl file,
#   or a KeyError on a column name)
# - the print messages from before the crash, like how many records it
#   was going to transform
# - how many attempts it made and the timestamps
# extract and load_raw are green, so I know the raw data is already safe
# in weather_raw. load_enriched never ran because it depends on transform.


# --- Production Patterns ---

# Production Question 1
# raise_for_status() checks the HTTP status code and raises an HTTPError
# if it is a 4xx or 5xx. That crashes the task on purpose, so Prefect
# marks it Failed, shows the error in the logs, and can retry it.
# With if response.status_code != 200: print("error"), the task only
# prints a message and keeps going, so Prefect thinks it succeeded.
# When the API returns a 500:
# - with raise_for_status(): extract fails (after its retries), and
#   load_raw, transform and load_enriched never run. No bad data is written.
# - with the print: extract still shows Completed, and the next tasks run
#   with empty or broken data. The run could look green while the
#   database ends up wrong or the pipeline crashes later for a confusing reason.


# Production Question 2
# The raw rows were already loaded before the crash. When I re-run from
# the start, load_raw sends the same dates again. With upsert and
# on_conflict="date", Supabase just updates the rows that already exist
# and adds any new ones, so I still end up with one row per date and no errors.
# With plain insert, the re-run would hit the primary key on date and fail
# with a duplicate key error, so the pipeline would stop at load_raw and
# never get to the transform step I just fixed. (And if the table had no
# primary key, I would end up with duplicate rows instead.)


# Production Question 3
@task
def log_upserted_count(enrichment_records):
    logger = get_run_logger()
    logger.info(f"Upserted {len(enrichment_records)} enrichment records")


# Production Question 4
# The incremental check looks at which dates are already in
# weather_enriched and only sends the missing ones through the ML model
# and the LLM. That makes re-runs safe: if some dates are already enriched
# from an earlier run, the next run only does the missing ones instead of
# redoing everything. I saw this myself when I deleted 71 rows and the
# next run only transformed those 71.
# Without the check, every run would classify and call the LLM for all 365 records:
# - cost: 365 OpenAI calls every run, and I pay again for rows I already have
# - time: my run took about 75 seconds for 100 records, so roughly
#   4 to 5 minutes for all 365, for a run that could have finished in seconds
# - correctness: the LLM does not give the same sentence every time, so
#   the summaries I already saved would get overwritten with new wording
#   on every run. The data would keep changing even though the weather
#   did not.