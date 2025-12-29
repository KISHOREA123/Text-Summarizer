# Text Summarization Model

## Description about the Model

This is a lightweight text summarization model built using T5-small. It takes long text and creates short summaries while keeping the important information.

- **Model**: T5-small (60M parameters)
- **Purpose**: Converts long text into concise summaries
- **Training Data**: 70+ examples covering AI, web development, and software topics
- **Runs on**: CPU (no GPU needed)

## How to run this

## Create Virtual environment (Use Python 3.11)
```bash
python -m venv venv
```

### 1. Install dependencies
```bash
pip install transformers datasets torch
```

### 2. Train the model
```bash
python train_summarizer.py
```
This creates a folder called `lightweight-summarizer` with your trained model.

### 3. Test the model
```bash
python test_model.py
```
This will show you a sample summary output.

### 4. Use with your own text
Edit `test_model.py` and change the `text` variable to your own content, then run it again.
