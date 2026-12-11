import argparse
import asyncio

import numpy as np
import torch
from googletrans import Translator
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Initialize the sentence embedding model.
embedder = SentenceTransformer('paraphrase-MiniLM-L6-v2')


def embed_full_text(text):
    """Embed the complete text without exceeding the model's token limit."""
    tokenizer = embedder.tokenizer
    max_length = embedder.max_seq_length
    chunk_size = max_length - tokenizer.num_special_tokens_to_add(pair=False)

    if chunk_size <= 0:
        raise ValueError('Invalid embedding model sequence length.')

    token_ids = tokenizer.encode(
        text.strip(),
        add_special_tokens=False,
        truncation=False
    )

    if not token_ids:
        raise ValueError('Cannot embed empty text.')

    # Preserve the original embedding procedure for short texts.
    if len(token_ids) <= chunk_size:
        return embedder.encode([text])[0]

    embeddings = []
    weights = []
    embedder.eval()

    with torch.no_grad():
        for start in range(0, len(token_ids), chunk_size):
            chunk = token_ids[start:start + chunk_size]

            # Add special tokens without decoding or re-tokenizing the chunk.
            ids = tokenizer.build_inputs_with_special_tokens(chunk)
            if len(ids) > max_length:
                raise ValueError('Chunk exceeds the embedding token limit.')

            input_ids = torch.tensor(
                [ids], dtype=torch.long, device=embedder.device
            )
            inputs = {
                'input_ids': input_ids,
                'attention_mask': torch.ones_like(input_ids)
            }

            if 'token_type_ids' in tokenizer.model_input_names:
                inputs['token_type_ids'] = torch.tensor(
                    [tokenizer.create_token_type_ids_from_sequences(chunk)],
                    dtype=torch.long,
                    device=embedder.device
                )

            embedding = embedder(inputs)['sentence_embedding'][0]
            embeddings.append(embedding.cpu().numpy())
            weights.append(len(chunk))

    # Aggregate chunk embeddings using their content-token counts.
    return np.average(np.asarray(embeddings), axis=0, weights=weights)


# Function to compute Back-Translation Similarity.
async def back_translation_similarity(
    text, translator, target_language='ar'
):
    # Step 1: Forward translation.
    translated = await translator.translate(
        text, src='en', dest=target_language
    )
    translated_text = translated.text

    # Step 2: Backward translation.
    back_translated = await translator.translate(
        translated_text, src=target_language, dest='en'
    )
    back_translated_text = back_translated.text

    # Step 3: Generate complete-text embeddings.
    eorig = embed_full_text(text)
    ebt = embed_full_text(back_translated_text)

    # Step 4: Compute cosine similarity.
    similarity_score = cosine_similarity([eorig], [ebt])[0][0]
    return similarity_score


# Function to process the input file (one sample per non-empty line).
async def process_file(input_path, output_path, target_language='ar'):
    with open(input_path, 'r', encoding='utf-8') as infile:
        text_segments = infile.readlines()

    similarity_scores = []

    async with Translator() as translator:
        for segment in text_segments:
            segment = segment.strip()
            if not segment:
                continue

            score = await back_translation_similarity(
                segment, translator, target_language
            )
            similarity_scores.append((segment, score))

    with open(output_path, 'w', encoding='utf-8') as outfile:
        for segment, score in similarity_scores:
            outfile.write(f'Original Text: {segment}\n')
            outfile.write(f'Back-Translation Similarity Score: {score}\n\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Back-Translation Similarity Calculation'
    )
    parser.add_argument('input_file', type=str,
                        help='Path to the input file with text segments')
    parser.add_argument('output_file', type=str,
                        help='Path to the output file to save similarity scores')
    parser.add_argument('target_language', type=str, nargs='?', default='ar',
                        help='Target language code (default: ar for Arabic)')

    args = parser.parse_args()
    asyncio.run(process_file(
        args.input_file, args.output_file, args.target_language
    ))
    print(f'Back-Translation Similarity Scores saved to {args.output_file}')
