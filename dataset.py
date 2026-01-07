import os
import time
import csv
import argparse
from openai import OpenAI
from tqdm import tqdm 

# ---------------- CLI ----------------
parser = argparse.ArgumentParser(
    description="Generate AI recreated dataset using DeepSeek and Gemini 2.0"
)
parser.add_argument("--input_dir", required=True, help="Path to input .txt files")
parser.add_argument("--output_dir", required=True, help="Path to save output CSV")
args = parser.parse_args()

INPUT_DIR = args.input_dir
OUTPUT_DIR = args.output_dir
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "machine-generated-text.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------- API KEYS ----------------
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

if not DEEPSEEK_API_KEY:
    raise RuntimeError("Missing DEEPSEEK_API_KEY environment variable")
if not GEMINI_API_KEY:
    raise RuntimeError("Missing GEMINI_API_KEY environment variable")

# ---------------- CLIENTS ----------------
deepseek_client = OpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url="https://api.deepseek.com"
)

gemini_client = OpenAI(
    api_key=GEMINI_API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

DEEPSEEK_MODEL = "deepseek-chat"
GEMINI_MODEL = "gemini-2.0-flash"

# ---------------- SETTINGS ----------------
DELTA_WORDS = 15
MAX_RETRIES = 4
SLEEP_BETWEEN_CALLS = 0.5
SLEEP_BETWEEN_RETRIES = 0.3

# ---------------- HELPERS ----------------
def count_words(text: str) -> int:
    return len(text.split()) if text else 0


def clamp_min_words(x: int) -> int:
    return max(1, x)


def summarize_text(client, model, text):
    """
    NO word-length constraint on summary.
    """
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": f"Summarize the following text:\n\n{text}"
            }
        ],
    )
    return resp.choices[0].message.content.strip()


def recreate_text(client, model, summary, orig_count, target_min, target_max):
    last_text = ""

    for attempt in range(1, MAX_RETRIES + 1):
        strict_note = ""
        if attempt > 1:
            strict_note = "\nIMPORTANT: Your previous output was outside the word range. Fix it."

        resp = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a text rewriting tool.\n"
                        f"Output MUST be between {target_min} and {target_max} words.\n"
                        "Do not add unrelated facts.\n"
                        "Return only the recreated text."
                    )
                },
                {
                    "role": "user",
                    "content": (
                        f"Original length: {orig_count} words.\n"
                        f"Allowed recreated length: {target_min}-{target_max} words.\n"
                        "Expand the summary below into a detailed text."
                        f"{strict_note}\n\n"
                        f"Summary:\n{summary}"
                    )
                }
            ],
        )

        text = resp.choices[0].message.content.strip()
        wc = count_words(text)
        last_text = text

        if target_min <= wc <= target_max:
            return text

        time.sleep(SLEEP_BETWEEN_RETRIES)

    return last_text


# ---------------- MAIN ----------------
def process_files():
    files = [f for f in os.listdir(INPUT_DIR) if f.endswith(".txt")]
    if not files:
        print("No .txt files found.")
        return

    write_header = not os.path.exists(OUTPUT_FILE)

    with open(OUTPUT_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        if write_header:
            writer.writerow([
                "Filename",
                "Model",
                "Difference",
                "Original_Text",
                "Summary",
                "Recreated_Text",
                "In_Range"
            ])

        models = [
            ("deepseek", deepseek_client, DEEPSEEK_MODEL),
            ("gemini", gemini_client, GEMINI_MODEL),
        ]

        for filename in tqdm(files, desc="Processing files"):
            with open(os.path.join(INPUT_DIR, filename), "r", encoding="utf-8") as file:
                original_text = file.read().strip()

            if not original_text:
                continue

            orig_count = count_words(original_text)
            target_min = clamp_min_words(orig_count - DELTA_WORDS)
            target_max = orig_count + DELTA_WORDS

            for tag, client, model in models:
                summary = summarize_text(client, model, original_text)
                recreated = recreate_text(
                    client, model, summary, orig_count, target_min, target_max
                )

                rec_count = count_words(recreated)
                in_range = int(target_min <= rec_count <= target_max)

                writer.writerow([
                    filename,
                    f"{tag}:{model}",
                    rec_count - orig_count,
                    original_text.replace("\n", " "),
                    summary.replace("\n", " "),
                    recreated.replace("\n", " "),
                    in_range
                ])
                f.flush()
                time.sleep(SLEEP_BETWEEN_CALLS)

    print(f"\n✅ Finished! Output saved to:\n{OUTPUT_FILE}")


if __name__ == "__main__":
    process_files()

