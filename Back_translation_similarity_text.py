
import argparse
import asyncio
from googletrans import Translator
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Initialize the sentence embedding model
embedder = SentenceTransformer('paraphrase-MiniLM-L6-v2')


# Function to compute Back-Translation Similarity
async def back_translation_similarity(
    text, translator, target_language='ar'
):
    # Step 1: Forward Translation (English to Arabic)
    translated = await translator.translate(
        text, src='en', dest=target_language
    )
    translated_text = translated.text

    # Step 2: Backward Translation (Arabic to English)
    back_translated = await translator.translate(
        translated_text, src=target_language, dest='en'
    )
    back_translated_text = back_translated.text

    # Step 3: Generate embeddings
    eorig = embedder.encode([text])[0]
    ebt = embedder.encode([back_translated_text])[0]

    # Step 4: Compute cosine similarity
    similarity_score = cosine_similarity(
        [eorig], [ebt]
    )[0][0]

    return similarity_score


# Function to process the input file
async def process_file(
    input_path, output_path, target_language='ar'
):
    with open(input_path, 'r', encoding='utf-8') as infile:
        text_segments = infile.readlines()

    similarity_scores = []

    async with Translator() as translator:

        for segment in text_segments:
            segment = segment.strip()

            if not segment:
                continue

            score = await back_translation_similarity(
                segment,
                translator,
                target_language
            )

            similarity_scores.append((segment, score))

    # Write results to output file
    with open(output_path, 'w', encoding='utf-8') as outfile:
        for segment, score in similarity_scores:
            outfile.write(f"Original Text: {segment}\n")
            outfile.write(
                f"Back-Translation Similarity Score: {score}\n\n"
            )


if __name__ == '__main__':

    parser = argparse.ArgumentParser(
        description='Back-Translation Similarity Calculation'
    )

    parser.add_argument(
        'input_file',
        type=str,
        help='Path to the input file with text segments'
    )

    parser.add_argument(
        'output_file',
        type=str,
        help='Path to the output file to save similarity scores'
    )

    parser.add_argument(
        'target_language',
        type=str,
        nargs='?',
        default='ar',
        help='Target language code (default: ar for Arabic)'
    )

    args = parser.parse_args()

    asyncio.run(
        process_file(
            args.input_file,
            args.output_file,
            args.target_language
        )
    )

    print(
        f"Back-Translation Similarity Scores saved to "
        f"{args.output_file}"
    )
