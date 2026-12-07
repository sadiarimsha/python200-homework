import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save plots to files instead of opening windows
import pandas as pd
from dotenv import load_dotenv
from scipy.stats import pearsonr
from smolagents import CodeAgent, OpenAIServerModel, tool

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
Path("outputs").mkdir(exist_ok=True)

df = None
DATA_DIR = Path("happiness_project")

COLUMN_NAMES = {
    "Country": "country",
    "Regional indicator": "region",
    "Happiness score": "happiness_score",
    "Ladder score": "happiness_score",  # the 2024 file uses this name
    "GDP per capita": "gdp_per_capita",
}


@tool
def load_happiness_data() -> dict:
    """Load and merge the yearly World Happiness CSV files (2015-2024) into memory.

    Must be called before any other tool. Adds a year column taken from each file name.

    Returns:
        A dict with "shape" (rows, columns) and "columns" (list of column names).
    """
    global df
    frames = []
    for path in sorted(DATA_DIR.glob("world_happiness_*.csv")):
        year_df = pd.read_csv(path, sep=";", decimal=",")
        year_df = year_df.rename(columns=COLUMN_NAMES)
        year_df["year"] = int(path.stem.split("_")[-1])  # no year column in the files
        frames.append(year_df)
    df = pd.concat(frames, ignore_index=True)
    return {"shape": list(df.shape), "columns": list(df.columns)}


@tool
def summarize_column(column: str) -> dict:
    """Return descriptive statistics (count, mean, std, min, quartiles, max) for one column.

    Args:
        column: Name of the column to summarize, e.g. happiness_score.

    Returns:
        A dict of statistics, or {"error": ...} if no data is loaded or the column is missing.
    """
    if df is None:
        return {"error": "No data loaded. Call load_happiness_data first."}
    if column not in df.columns:
        return {"error": f"Column not found: {column}"}
    return df[column].describe().to_dict()


@tool
def compute_correlation(col1: str, col2: str) -> dict:
    """Compute the Pearson correlation coefficient and p-value between two numeric columns.

    Args:
        col1: Name of the first numeric column.
        col2: Name of the second numeric column.

    Returns:
        A dict with col1, col2, pearson_r and p_value (4 decimals), or {"error": ...}.
    """
    if df is None:
        return {"error": "No data loaded. Call load_happiness_data first."}
    if col1 not in df.columns or col2 not in df.columns:
        return {"error": "Column not found."}
    data = df[[col1, col2]].dropna()  # pearsonr fails on NaN
    try:
        r, p = pearsonr(data[col1], data[col2])
    except Exception as e:
        return {"error": str(e)}
    return {
        "col1": col1,
        "col2": col2,
        "pearson_r": round(float(r), 4),
        "p_value": round(float(p), 4),
    }


@tool
def get_top_n_countries(column: str, year: int, n: int = 5) -> dict:
    """Return the top N countries ranked by a column for one year, highest first.

    Args:
        column: Column to rank by, e.g. happiness_score.
        year: Year to rank, between 2015 and 2024.
        n: How many countries to return. Defaults to 5.

    Returns:
        A dict with "top_countries": a list of dicts with country and the column value,
        or {"error": ...} on bad input.
    """
    if df is None:
        return {"error": "No data loaded. Call load_happiness_data first."}
    if column not in df.columns:
        return {"error": f"Column not found: {column}"}
    year_df = df[df["year"] == year]
    if year_df.empty:
        return {"error": f"No data for year {year}"}
    top = year_df.sort_values(column, ascending=False).head(n)
    return {"top_countries": top[["country", column]].to_dict("records")}


model = OpenAIServerModel(api_key=api_key, model_id="gpt-4o-mini")

SYSTEM_PROMPT = """
You are a data analyst assistant for the World Happiness dataset.
Use the available tools for loading data, summarizing columns, computing correlations,
and ranking countries. Write Python code directly only when the tools are not sufficient
(for example, when creating custom plots or computing something the tools don't cover).
Be concise and student-friendly in your responses. When writing code for analysis or plots, use the DataFrame df if it is provided."""

agent = CodeAgent(
    tools=[load_happiness_data, summarize_column, compute_correlation, get_top_n_countries],
    model=model,
    instructions=SYSTEM_PROMPT,
    additional_authorized_imports=["pandas", "matplotlib.pyplot", "scipy.stats"],
    max_steps=8,
)

queries = [
    "Load the happiness data and tell me its shape and column names.",
    "Summarize the happiness_score column.",
    "What is the correlation between gdp_per_capita and happiness_score? Is it statistically significant?",
    "Show me the top 5 happiest countries in 2020.",
    "Plot happiness_score over the years as a line chart, with one line per region. Save the plot to outputs/happiness_by_region.png.",
]

def ask(query):
    # passing df=None would hide the real DataFrame from the agent
    extra = {"df": df} if df is not None else None
    return agent.run(query, reset=False, additional_args=extra)

if __name__ == "__main__":
    # Task 3
    for query in queries:
        print(f"\n--- Query: {query} ---")
        response = ask(query)
        print(response)

    # Task 4
    my_query_1 = "Which 3 countries had the highest gdp_per_capita in 2022?"
    response_1 = ask(my_query_1)
    print(response_1)
    # Comment: code generation. The agent used df directly (nlargest) instead of the
    # get_top_n_countries tool, but got the same answer (Luxembourg, Singapore, Ireland).

    my_query_2 = "Which 3 countries improved their happiness_score the most between 2015 and 2024?"
    response_2 = ask(my_query_2)
    print(response_2)
    # Comment: code generation. No tool compares two years, so the agent merged the 2015
    # and 2024 data in pandas.
    print("Plot saved:", Path("outputs/happiness_by_region.png").exists())

# Reflection
#
# 1. The agent reported pearson_r = 0.6313, p_value = 0.0 and significant = True. The
#    numbers and the significance call were right (p = 0.0 means p < 0.0001 after
#    rounding). But it only returned the values; it did not explain the strength or
#    direction in words (a moderate-to-strong positive relationship), so the
#    interpretation was thinner than I expected.
#
# 2. The agent was less capable than I expected when it could not see the data. On my
#    first run, the plot query made up sample data and still reported that the plot was
#    created. After I passed df to the agent, it wrote correct groupby code. It also
#    sometimes skipped my tools and used df directly (the 2022 GDP query) when it
#    could access the data.
#
# 3. A tool that returns average happiness_score by region for a given year. It would help
#    answer comparison questions like "Which region is happiest?" without the agent
#    writing groupby code each time.