#!/usr/bin/env python3
"""
DiscrimText: Batch Data-Complete Performance Evaluator
Calculates token-level text completion predictability (PredAcc) for an entire folder of .txt files
and exports the results to an Excel sheet.
"""
import os
import argparse
import pandas as pd
import nltk
from nltk.tokenize import WordPunctTokenizer
from openai import OpenAI
import anthropic
from tqdm import tqdm

# Ensure NLTK resources are available
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

tokenizer = WordPunctTokenizer()

def get_chatgpt_completion(prefix_text: str, max_tokens: int) -> str:
    """Fetches text completion from ChatGPT-3.5."""
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "You are a text completion engine. Continue the provided text naturally. Output only the exact continuation."},
            {"role": "user", "content": prefix_text}
        ],
        temperature=0.0,
        max_tokens=max_tokens
    )
    return response.choices[0].message.content.strip()

def get_claude_completion(prefix_text: str, max_tokens: int) -> str:
    """Fetches text completion from Claude 2."""
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    response = client.messages.create(
        model="claude-2.1",
        max_tokens=max_tokens,
        temperature=0.0, 
        system="You are a text completion engine. Continue the provided text naturally. Output only the exact continuation.",
        messages=[{"role": "user", "content": prefix_text}]
    )
    return response.content[0].text.strip()

def compute_data_complete_accuracy(text: str, model: str) -> float:
    """Computes PredAcc(t_i) using exact token matching."""
    words = text.split()
    total_words = len(words)
    if total_words == 0: 
        return 0.0

    # 1. Halve the text
    half_idx = total_words // 2
    prefix_str = " ".join(words[:half_idx])
    target_str = " ".join(words[half_idx:])
    
    max_gen_tokens = len(tokenizer.tokenize(target_str)) 

    # 2. Get the predicted continuation
    try:
        if model == "chatgpt":
            predicted_str = get_chatgpt_completion(prefix_str, max_tokens=max_gen_tokens)
        elif model == "claude":
            predicted_str = get_claude_completion(prefix_str, max_tokens=max_gen_tokens)
        else:
            raise ValueError("Model must be 'chatgpt' or 'claude'")
    except Exception as e:
        print(f"\nAPI Error for {model}: {e}")
        return None

    # 3. Tokenize
    target_tokens = tokenizer.tokenize(target_str.lower())
    pred_tokens = tokenizer.tokenize(predicted_str.lower())
    
    N = len(target_tokens)
    if N == 0: 
        return 0.0

    # 4. Calculate Token-Level Accuracy
    correct_matches = sum(1 for j in range(N) if j < len(pred_tokens) and pred_tokens[j] == target_tokens[j])
    return correct_matches / N

def main():
    parser = argparse.ArgumentParser(description="Batch Evaluate Data-Complete Performance (PredAcc) and save to Excel")
    parser.add_argument("--input_dir", required=True, help="Path to the directory containing .txt files")
    parser.add_argument("--output_file", required=True, help="Path to save the output Excel file (.xlsx)")
    args = parser.parse_args()

    # Check API keys
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("Missing OPENAI_API_KEY environment variable")
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise RuntimeError("Missing ANTHROPIC_API_KEY environment variable")

    # Ensure output directory exists
    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)

    # Get all .txt files
    files = [f for f in os.listdir(args.input_dir) if f.endswith(".txt")]
    if not files:
        print(f"No .txt files found in {args.input_dir}")
        return

    results = []

    # Process each file
    for filename in tqdm(files, desc="Evaluating Texts"):
        file_path = os.path.join(args.input_dir, filename)
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read().strip()

        if not text:
            continue

        # Compute accuracy for both models
        chatgpt_acc = compute_data_complete_accuracy(text, "chatgpt")
        claude_acc = compute_data_complete_accuracy(text, "claude")

        results.append({
            "Filename": filename,
            "Word_Count": len(text.split()),
            "ChatGPT_Accuracy": chatgpt_acc,
            "Claude_Accuracy": claude_acc
        })

    # Save to Excel
    df = pd.DataFrame(results)
    df.to_excel(args.output_file, index=False)
    print(f"\nSuccessfully processed {len(results)} files.")
    print(f"Results saved to: {args.output_file}")

if __name__ == "__main__":
    main()
