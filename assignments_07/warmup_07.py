import json
import os
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no popup windows; the CodeAgent runs matplotlib in this process
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from openai import OpenAI
from scipy.stats import pearsonr
import pandas as pd
from smolagents import CodeAgent, OpenAIServerModel, ToolCallingAgent, tool

load_dotenv()
client = OpenAI()
MODEL = "gpt-4o-mini"
Path("outputs").mkdir(exist_ok=True)

# Q1
def celsius_to_fahrenheit(celsius: float) -> str:
    """Convert a Celsius temperature to Fahrenheit and return it as a formatted string."""
    fahrenheit = (celsius * 9 / 5) + 32
    return f"{celsius}°C is {fahrenheit}°F"


celsius_schema = {
    "type": "function",
    "function": {
        "name": "celsius_to_fahrenheit",
        "description": "Convert a Celsius temperature to Fahrenheit.",
        "parameters": {
            "type": "object",
            "properties": {
                "celsius": {"type": "number", "description": "Temperature in Celsius"}
            },
            "required": ["celsius"],
        },
    },
}

for c in [0, 100, -40]:
    print(celsius_to_fahrenheit(c))


# Q2
def get_current_time() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


time_schema = {
    "type": "function",
    "function": {
        "name": "get_current_time",
        "description": "Get the current date and time.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}

tools = [time_schema]
functions = {"get_current_time": get_current_time}


def run_agent(query):
    messages = [{"role": "user", "content": query}]
    response = client.chat.completions.create(model=MODEL, messages=messages, tools=tools)
    msg = response.choices[0].message
    if not msg.tool_calls:
        return msg.content

    messages.append(msg)
    for call in msg.tool_calls:
        args = json.loads(call.function.arguments)
        result = functions[call.function.name](**args)
        messages.append({"role": "tool", "tool_call_id": call.id, "content": str(result)})

    final = client.chat.completions.create(model=MODEL, messages=messages, tools=tools)
    return final.choices[0].message.content


# Prediction:
# - Tool call? No. The only tool is get_current_time, which is irrelevant here,
#   so the model should answer from its own knowledge (100°C = 212°F).
# - API calls: 1 (no tool call means no second round trip).
print(run_agent("Convert 100 degrees Celsius to Fahrenheit"))
# Was I correct? Yes. No tool was called; the model answered from its own knowledge.

# Q3
tools.append(celsius_schema)
functions["celsius_to_fahrenheit"] = celsius_to_fahrenheit

response_a = run_agent("What is 37 degrees Celsius in Fahrenheit?")
print("Response A:", response_a)
# Tool called: yes. A specific conversion request matches the celsius_to_fahrenheit schema.

response_b = run_agent("What is the boiling point of water in plain English?")
print("Response B:", response_b)
# Tool called: no. This is a general knowledge question; no tool applies.

# --- Lesson 03 ---

# Q4
class CsvManager:
    def __init__(self):
        self.df = None

    def load_csv(self, filename):
        path = Path("resources") / filename
        if not path.exists():
            return {"error": f"File not found: {filename}"}
        self.df = pd.read_csv(path)
        return {"shape": list(self.df.shape), "columns": list(self.df.columns)}

    def summarize_column(self, column):
        if self.df is None:
            return {"error": "No CSV loaded."}
        if column not in self.df.columns:
            return {"error": f"Column not found: {column}"}
        return self.df[column].describe().to_dict()

    def compute_correlation(self, col1, col2):
        if self.df is None:
            return {"error": "No CSV loaded."}
        if col1 not in self.df.columns or col2 not in self.df.columns:
            return {"error": "Column not found."}
        data = self.df[[col1, col2]].dropna()  # pearsonr fails on NaN
        r, p = pearsonr(data[col1], data[col2])
        return {
            "col1": col1,
            "col2": col2,
            "pearson_r": round(float(r), 4),
            "p_value": round(float(p), 4),
        }


csv_manager = CsvManager()

tools_schema = [
    {
        "type": "function",
        "function": {
            "name": "load_csv",
            "description": "Load a CSV file from the resources folder.",
            "parameters": {
                "type": "object",
                "properties": {"filename": {"type": "string", "description": "e.g. bike_commute.csv"}},
                "required": ["filename"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_column",
            "description": "Return descriptive statistics for one column of the loaded CSV.",
            "parameters": {
                "type": "object",
                "properties": {"column": {"type": "string", "description": "Column name"}},
                "required": ["column"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute_correlation",
            "description": "Compute the Pearson correlation and p-value between two columns of the loaded CSV.",
            "parameters": {
                "type": "object",
                "properties": {
                    "col1": {"type": "string", "description": "First column name"},
                    "col2": {"type": "string", "description": "Second column name"},
                },
                "required": ["col1", "col2"],
            },
        },
    },
]

node_tools = {
    "load_csv": csv_manager.load_csv,
    "summarize_column": csv_manager.summarize_column,
    "compute_correlation": csv_manager.compute_correlation,
}

SYSTEM_PROMPT = "You are a data analysis assistant. Use the tools to load and analyze CSV files."


def run_agent_cycle(messages, user_input, max_rounds=5):
    messages.append({"role": "user", "content": user_input})
    for _ in range(max_rounds):
        response = client.chat.completions.create(model=MODEL, messages=messages, tools=tools_schema)
        msg = response.choices[0].message
        messages.append(msg.model_dump(exclude_none=True))  # plain dict so it prints as JSON
        if not msg.tool_calls:
            return msg.content
        for call in msg.tool_calls:
            args = json.loads(call.function.arguments)
            result = node_tools[call.function.name](**args)
            messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": json.dumps(result, default=str)}
            )
    return "Stopped: tool-round limit reached."


# Q5
messages = [{"role": "system", "content": SYSTEM_PROMPT}]
result = run_agent_cycle(
    messages,
    "Load bike_commute.csv and compute the correlation between avg_traffic_density and avg_speed_kmh.",
)
print(result)

# Q6
# Roles in the ReAct loop:
# system    = standing instructions that set the agent's behavior (written by the developer)
# user      = the question/goal from the person
# assistant = the model's turn: either a tool request (Act, after reasoning) or the final answer
# tool      = the result of running a tool, fed back so the model can Observe and decide the next step
print(json.dumps(messages, indent=2, default=str))

# --- Lesson 04 ---

# Q7
@tool
def load_csv(filename: str) -> dict:
    """Load a CSV file from the resources folder.

    Args:
        filename: Name of the CSV file, e.g. bike_commute.csv.
    """
    return csv_manager.load_csv(filename)


@tool
def summarize_column(column: str) -> dict:
    """Return descriptive statistics for one column of the loaded CSV.

    Args:
        column: Name of the column to summarize.
    """
    return csv_manager.summarize_column(column)


@tool
def plot_scatter(x_col: str, y_col: str) -> str:
    """Save a scatter plot of two columns of the loaded CSV to the outputs folder.

    Args:
        x_col: Column for the x-axis.
        y_col: Column for the y-axis.
    """
    df = csv_manager.df
    if df is None:
        return "No CSV loaded."
    plt.figure()
    plt.scatter(df[x_col], df[y_col])
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    path = f"outputs/{y_col}_vs_{x_col}.png"
    plt.savefig(path)
    plt.close()
    return f"Saved plot to {path}"


@tool
def compute_correlation(col1: str, col2: str) -> dict:
    """Compute the Pearson correlation and p-value between two columns of the loaded CSV.

    Args:
        col1: Name of the first column.
        col2: Name of the second column.
    """
    return csv_manager.compute_correlation(col1, col2)


print(compute_correlation.description)
# smolagents builds the name, description, argument names/types and return type
# automatically. In Q4 I wrote all of that by hand as JSON. It needs from me:
# type hints on every argument and the return value, a clear docstring summary,
# and an "Args:" section describing each parameter.

# Q8
TOOLS = [load_csv, summarize_column, plot_scatter, compute_correlation]
model = OpenAIServerModel(model_id=MODEL, api_key=os.getenv("OPENAI_API_KEY"))

tool_agent = ToolCallingAgent(tools=TOOLS, model=model)
code_agent = CodeAgent(
    tools=TOOLS,
    model=model,
    additional_authorized_imports=["pandas", "matplotlib.pyplot"],
)

prompt = "Load bike_commute.csv. Plot avg_heart_rate vs duration_min as a scatter plot with green dots."

response_tool = tool_agent.run(prompt)
response_code = code_agent.run(prompt, additional_args={"csv_manager": csv_manager})
print("ToolCallingAgent:", response_tool)
print("CodeAgent:", response_code)

# - ToolCallingAgent: called load_csv, then plot_scatter. Dots are default blue because
#   plot_scatter has no color option, so "green" was silently ignored.
# - CodeAgent: also called plot_scatter instead of writing its own matplotlib code, so
#   its dots are blue too. Neither agent changed the color.
# - Agents prefer the tools they are given even when a tool can't satisfy the whole
#   request. A CodeAgent can write its own code, but only if it decides to. Tool agents
#   fit tasks an existing tool fully covers; code agents fit requests no tool supports.

# Q9
# 1. A ToolCallingAgent is better for a repeatable task with a fixed, well-defined
#    action, e.g. looking up a customer record or running an approved database query.
#    The task needs predictable, auditable behavior, and a tool can only do exactly
#    what it was written to do.
# 2. A CodeAgent runs code the LLM just wrote. That code may be wrong or unsafe
#    (deleting files, overwriting data, leaking data, an infinite loop), and nobody
#    reviewed it before it ran. A ToolCallingAgent can only call tools I wrote.