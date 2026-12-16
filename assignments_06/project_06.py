from pathlib import Path
from dotenv import load_dotenv
from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI

# Step 1: Setup
if load_dotenv():
    print("API key loaded successfully.")
else:
    print("Warning: could not load API key. Check your .env file.")

# change this path if your folders are different
docs_dir = Path("../../python-200/lessons/06_AI_augmentation/resources/groundwork_docs")
assert docs_dir.exists(), f"Document directory not found: {docs_dir}"


# Step 2: Load the documents
documents = SimpleDirectoryReader(str(docs_dir)).load_data()

print("Number of documents:", len(documents))
for doc in documents:
    print(doc.metadata["file_name"])


# Step 3: Build the index and query engine
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")
Settings.llm = OpenAI(model="gpt-4o-mini")

index = VectorStoreIndex.from_documents(documents)
query_engine = index.as_query_engine(similarity_top_k=3)
print("Index built successfully. Ready to answer questions.")


def print_source(node):
    print("Document:", node.node.metadata["file_name"])
    print("Score:", round(node.score, 4))
    print("Text:", node.node.get_content()[:200])
    print()


# Step 4: Query the assistant
questions = [
    "What are Groundwork's hours on weekends?",
    "Do you offer any dairy-free milk options?",
    "How does the loyalty program work?",
    "How did Groundwork Coffee get started?",
    "Do you offer catering or wholesale orders?",
]

for question in questions:
    response = query_engine.query(question)
    print("\nQuestion:", question)
    print("Answer:", response)
    print("Top source:")
    print_source(response.source_nodes[0])

# All five matched the main facts and sounded confident.
# Surprise: top source for hours was our_story.txt and for dairy-free was
# seasonal_specials.txt, but those answers are in faq.txt and menu.txt.
# Catering left out the 72 hour notice. 5 pounds is the minimum for wholesale
# pricing, which the answer did not say clearly.


# Step 5: Find a failure
print("\n--- Failure test ---")
question = "Which of your drinks are caffeine-free?"
response = query_engine.query(question)
print("Question:", question)
print("Answer:", response)
for node in response.source_nodes:
    print_source(node)

# Asked about caffeine-free drinks. Hard because there is no list or caffeine
# info, and drinks are in two files.
# Wrong: it said the Iced Lavender Lemonade is caffeine-free with no coffee, but
# the file says it has cold brew. It retrieved that file, so the model guessed or
# misread. It also suggested a Horchata Latte without espresso (not in the docs).
# It still sounded confident, so check important answers against the source.
# Change: add caffeine info, tell the model not to guess, and test again.


# Step 6: Reflection
# 1. Loading, indexing, and the query engine took 3 lines, plus 2 for models.
#    The keyword lesson needed its own functions, without chunking or
#    embeddings. A framework saves work but hides some settings.
# 2. A school district could help substitute teachers search school policies
#    and emergency procedures.
# 3. RAG cannot stop all mistakes. Documents can be outdated, or the model can
#    misread a correct chunk, like in my caffeine test.
