from datasets import load_dataset
from transformers import (
    T5Tokenizer,
    T5ForConditionalGeneration,
    Trainer,
    TrainingArguments
)

MODEL_NAME = "t5-small"

# Load tokenizer and model
tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)
model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME)

# Load dataset
dataset = load_dataset("json", data_files="train.json")

# Preprocess function
def preprocess(batch):
    inputs = ["summarize: " + text for text in batch["input"]]
    model_inputs = tokenizer(
        inputs,
        max_length=512,
        truncation=True,
        padding="max_length"
    )

    labels = tokenizer(
        batch["summary"],
        max_length=150,
        truncation=True,
        padding="max_length"
    )

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

tokenized_dataset = dataset.map(preprocess, batched=True)

# Training configuration
training_args = TrainingArguments(
    output_dir="./lightweight-summarizer",
    per_device_train_batch_size=1,
    num_train_epochs=3,
    logging_steps=50,
    save_steps=500,
    save_total_limit=2,
    report_to="none",
    fp16=False
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"]
)

# Train
trainer.train()

# Save model
model.save_pretrained("./lightweight-summarizer")
tokenizer.save_pretrained("./lightweight-summarizer")
