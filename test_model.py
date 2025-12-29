import warnings
import logging
from transformers import pipeline

# 1. Disable Python warnings
warnings.filterwarnings("ignore")

# 2. Silence Hugging Face / Transformers logs
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

# 3. Load summarizer
summarizer = pipeline(
    "summarization",
    model="./lightweight-summarizer",
    tokenizer="./lightweight-summarizer",
    device=-1  # CPU
)

# 4. Input text
text = "Machine learning is a branch of artificial intelligence that allows systems to learn from data."

# 5. Generate summary (use max_new_tokens, not max_length)
result = summarizer(
    text,
    max_new_tokens=30,
    do_sample=False
)

# 6. Print ONLY the summary
print(result[0]["summary_text"])
