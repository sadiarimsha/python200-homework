from dotenv import load_dotenv
import os

if load_dotenv():
    print("API key loaded successfully.")
else:
    print("Warning: could not load API key. Check your .env file.")

import string
from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI
from llama_index.core.evaluation import FaithfulnessEvaluator, RelevancyEvaluator


# --- RAG Concepts ---

# Concepts Q1
# A: RAG. Many PDFs that change often, so no retraining needed.
# B: Fine-tuning. 3,000 examples can teach a rare writing style.
# C: Prompt engineering. One short report can go right in the prompt.

# Concepts Q2
# People may not check a wrong answer if it sounds sure. "I am not sure" tells
# them to check. Example: a wrong medicine dose could hurt someone.
# A clear, confident tone sounds expert, so we trust it even if it is wrong.

# Concepts Q3
# 1. Extract text - get text from the files.
# 2. Split into chunks - break it into small pieces.
# 3. Embed chunks - turn each piece into numbers.
# 4. Receive query - the user asks a question.
# 5. Embed query - turn the question into numbers.
# 6. Retrieve chunks - find the closest pieces.
# 7. Inject into prompt - add those pieces as context.
# 8. Generate response - the model answers.

# --- Keyword RAG ---

def simple_keyword_retrieval(query, documents, verbose=True):
    """Keyword retrieval using token overlap scoring."""
    stopwords = {
        "a", "an", "the", "and", "or", "in", "on", "of", "for", "to", "is",
        "are", "was", "were", "by", "with", "at", "from", "that", "this",
        "as", "be", "it", "its", "their", "they", "we", "you", "our"
    }
    translator = str.maketrans("", "", string.punctuation)

    query_words = {
        w.translate(translator)
        for w in query.lower().split()
        if w not in stopwords
    }
    if verbose:
        print(f"\nQuery tokens (filtered): {sorted(query_words)}")

    scores = []
    for name, content in documents.items():
        content_words = {
            w.translate(translator)
            for w in content.lower().split()
            if w not in stopwords
        }
        overlap = query_words & content_words
        score = len(overlap)
        scores.append((score, name, content))
        if verbose:
            print(f"[{name}] overlap={score} -> {sorted(overlap)}")

    scores.sort(reverse=True)
    best = next(((name, content) for score, name, content in scores if score > 0), None)
    if best:
        if verbose:
            print(f"\nSelected best match: {best[0]}")
        return [best]
    else:
        if verbose:
            print("\nNo overlapping keywords found.")
        return [("None found", "No relevant content.")]


documents = {
    "menu.txt": "We serve espresso, lattes, cappuccinos, and cold brew. Pastries include croissants and muffins baked fresh daily. Oat milk and almond milk are available.",
    "hours.txt": "We are open Monday through Friday from 7am to 7pm. On weekends we open at 8am and close at 5pm. We are closed on Thanksgiving and Christmas Day.",
    "hiring.txt": "We are currently hiring baristas and shift supervisors. Send your resume to jobs@groundworkcoffee.com.",
    "loyalty.txt": "Join our loyalty program to earn one point per dollar spent. Redeem 100 points for a free drink of your choice.",
}

# Keyword Q1
print("\n--- Keyword Q1 ---")
query = "What are your hours on weekends?"
result = simple_keyword_retrieval(query, documents, verbose=True)
print("Selected document:", result[0][0])
# Picked loyalty.txt (wrong). It tied at 1 with hours.txt and hiring.txt.
# "your" is not a stopword, and ties sort by file name in reverse.

# Keyword Q2
print("\n--- Keyword Q2 ---")
query = "Do you have anything without caffeine?"
result = simple_keyword_retrieval(query, documents, verbose=True)
print("Selected document:", result[0][0])
# Nothing was selected because all scores were 0. Not helpful: menu.txt was the
# best place to look, but it has no matching words and no caffeine info.
# Semantic search would be better because it compares meaning.

# Keyword Q3
# Prediction: nothing, because loyalty.txt does not have "sign", "up", or "rewards".
print("\n--- Keyword Q3 ---")
query = "How do I sign up for rewards?"
result = simple_keyword_retrieval(query, documents, verbose=True)
print("Selected document:", result[0][0])
# Correct. Keyword search does not know "rewards" is like "loyalty program".


# --- Semantic RAG Concepts ---

# Semantic Q1
# 1. A list of numbers that represents the meaning of text.
# 2. 0.85 is more relevant. Its meaning is closer to the query than 0.30.
# 3. It compares meaning, not exact words.

# Semantic Q2
# | Feature                 | Keyword RAG                    | Semantic RAG        |
# |-------------------------|--------------------------------|---------------------|
# | What is compared?       | Exact word overlap             | Embeddings          |
# | What is retrieved?      | Full document                  | Relevant chunks     |
# | Can it handle synonyms? | No                             | Yes, usually        |
# | Storage format          | Plain text dictionary          | Vector store        |
# | Relevance score         | Number of overlapping keywords | Cosine similarity   |

# --- LlamaIndex ---

Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")
Settings.llm = OpenAI(model="gpt-4o-mini")

# change this path if your folders are different
pdf_folder = "../../python-200/lessons/06_AI_augmentation/resources/brightleaf_pdfs"

docs = SimpleDirectoryReader(pdf_folder).load_data()
index = VectorStoreIndex.from_documents(docs)
query_engine = index.as_query_engine(similarity_top_k=3)


def print_sources(response):
    for node in response.source_nodes:
        print("File:", node.node.metadata["file_name"])
        print("Score:", round(node.score, 4))
        print("Text:", node.node.get_content()[:150])
        print()


# LlamaIndex Q1
print("\n--- LlamaIndex Q1 ---")
questions = [
    "What employee benefits does BrightLeaf offer?",
    "What are BrightLeaf's security policies?",
]

for q in questions:
    response = query_engine.query(q)
    print("\nQuestion:", q)
    print("Answer:", response)
    print_sources(response)

# Benefits: top chunk was relevant, the other 2 mostly were not. Answer was
# confident with no hedging. Unexpected: partnerships.pdf.
# Security: top chunk was relevant, the other 2 were not. Answer was confident
# with no hedging. Unexpected: employee_benefits.pdf scored close (0.61 vs 0.65).

# LlamaIndex Q2
print("\n--- LlamaIndex Q2 ---")
q = "What employee benefits does BrightLeaf offer?"

for k in [1, 5]:
    engine = index.as_query_engine(similarity_top_k=k)
    response = engine.query(q)
    print("\nsimilarity_top_k =", k)
    print("Answer:", response)
    print_sources(response)

# Main points were the same. k=5 listed a few more wellness details and added
# unrelated chunks. It also called the leave "generous" (opinion).
# More context is not always better because it can add noise and use more tokens.

# LlamaIndex Q3
print("\n--- LlamaIndex Q3 ---")
q = "How many employees does BrightLeaf have, and how much does it spend on their benefits each year?"
response = query_engine.query(q)
print("Question:", q)
print("Answer:", response)
for node in response.source_nodes:
    print("File:", node.node.metadata["file_name"])
    print("Score:", round(node.score, 4))
    print("Text:", node.node.get_content())  # full chunk this time
    print()

# Expected: it would struggle because I found no employee count or total cost.
# Actual: it said this was not specified and did not guess.
# Change: add that data to the documents and test more questions like this.

# LlamaIndex Q4
print("\n--- LlamaIndex Q4 ---")
judge = OpenAI(model="gpt-4o-mini", temperature=0.2)
faithfulness = FaithfulnessEvaluator(llm=judge)
relevancy = RelevancyEvaluator(llm=judge)

eval_questions = [
    "What employee benefits does BrightLeaf offer?",
    "What is BrightLeaf's current stock price?",
]

for q in eval_questions:
    response = query_engine.query(q)
    f_result = faithfulness.evaluate_response(query=q, response=response)
    r_result = relevancy.evaluate_response(query=q, response=response)
    print("\nQuestion:", q)
    print("Answer:", response)
    print("Faithfulness:", f_result.score)
    print("Relevancy:", r_result.score)

# Faithfulness 1.0: judge says the answer is supported by the chunks.
# 0.0: judge says it is not, so it may be made up.
# Relevancy: do the answer and chunks address the question? Faithfulness only
# checks support.
# Scores: benefits 1.0 and 1.0. Stock price 1.0 and 0.0. It made up no price,
# but probably failed relevancy because it could not answer.
# 1.0 is not "complete": it left out the $600 limit and 5% match.
# LLM-as-a-judge: an LLM grades the output. Good answers can be worded many
# ways, so exact matching does not work well. The judge can be wrong too.