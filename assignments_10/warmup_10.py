import time

# ML vs. LLM in Pipelines

# ML/LLM Question 1
# The ML classifier gives back a fixed answer: a good_for_running label
# (yes/no) and a confidence number. It learned this from labeled weather
# data, so it gives the same answer every time for the same input and it is
# cheap and fast to run. The LLM gives back free text, a sentence that
# explains things in plain English. It is good at language but it has no
# training on our labeled data, so it is not a reliable predictor.
# If we swapped them, the LLM would make the good/skip call by guessing from
# the wording of the prompt. It could say different things on different runs,
# the confidence would not mean anything, and it would cost money for every
# row. The ML model can't write a recommendation at all, because it only
# outputs a class and a probability, not sentences.

# ML/LLM Question 2
# 1. Date to day-of-week: deterministic code, because there is an exact rule
#    for it and datetime already does it correctly every time.
# 2. Job posting level: an LLM, because the text is freeform and we have no
#    labeled data to train a model on.
# 3. Customer churn: a trained ML model, because we have 15 numeric features
#    and labels, which is exactly what ML is made for.
# 4. City names: an LLM, because the spellings are messy and there are
#    endless variations (a lookup table would also work if the list is small).
# 5. Summing revenue: deterministic code, because sum() is exact and an LLM
#    could get the math wrong.

# ML/LLM Question 3
# Incremental processing means the script only handles records that are not
# in the output table yet, so it skips dates already in weather_enriched.
# If it re-processed all 365 records every run, we would pay for 365 OpenAI
# calls every time and wait for them, even though nothing changed. It would
# also hurt data correctness: the LLM gives a different sentence each time,
# so old summaries would get overwritten for no reason, and if we used
# insert instead of upsert we would end up with duplicate rows.

# Prompt Design

# Prompt Question 1
two_sentence_prompt = """You are a running coach. You will be given one day's
weather and a prediction about whether it is good for running.
Write exactly two sentences. The first sentence must state the prediction
(good for running or not good for running). The second sentence must explain
the reasoning using the weather details. Output only the two sentences."""

# For the validation I would have to change the check from one sentence to
# two sentences. I would split the text into sentences and make sure there
# are exactly two, raise the max length limit, and also check that the first
# sentence actually mentions the prediction.


# Prompt Question 2
def call_with_retry(client, messages, max_retries=3):
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
            )
            return response
        except Exception as error:
            print(f"Attempt {attempt + 1} failed: {error}")
            if attempt < max_retries - 1:
                time.sleep(2)
    return None


# I would use this in a production pipeline when calling an API over the
# network, because things like rate limits, timeouts and short outages
# happen a lot and usually go away if you wait a bit. Retrying means one
# bad call does not break a run that has thousands of records.