import argparse    
from googletrans import Translator
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Initialize necessary components
translator = Translator()  # Google Translate API (can be substituted with a different translator)
embedder = SentenceTransformer('paraphrase-MiniLM-L6-v2')  # Example model, can be changed

# Function to compute Back-Translation Similarity
def back_translation_similarity(text, target_language='ar'):
    # Step 1: Forward Translation (English to Arabic)
    translated_text = translator.translate(text, src='en', dest=target_language).text
    
    # Step 2: Backward Translation (Arabic to English)
    back_translated_text = translator.translate(translated_text, src=target_language, dest='en').text  # Arabic back to English
    
    # Step 3: Similarity Calculation
    eorig = embedder.encode([text])[0]  # Encode the original text to embedding
    ebt = embedder.encode([back_translated_text])[0]  # Encode the back-translated text to embedding
    
    # Cosine similarity between the embeddings (Step 8)
    similarity_score = cosine_similarity([eorig], [ebt])[0][0]
    
    return similarity_score

def process_file(input_path, output_path, target_language='ar'):
    with open(input_path, 'r', encoding='utf-8') as infile:
        text_segments = infile.readlines()
    
    similarity_scores = []
    
    for segment in text_segments:
        segment = segment.strip()  # Remove leading/trailing whitespace
        score = back_translation_similarity(segment, target_language)
        similarity_scores.append((segment, score))
    
    # Write results to output file
    with open(output_path, 'w', encoding='utf-8') as outfile:
        for segment, score in similarity_scores:
            outfile.write(f"Original Text: {segment}\n")
            outfile.write(f"Back-Translation Similarity Score: {score}\n\n")

if __name__ == '__main__':
    # Argument parser to get input and output paths and the target language
    parser = argparse.ArgumentParser(description='Back-Translation Similarity Calculation')
    parser.add_argument('input_file', type=str, help='Path to the input file with text segments')
    parser.add_argument('output_file', type=str, help='Path to the output file to save similarity scores')
    parser.add_argument('target_language', type=str, default='ar', help='Target language code for translation (default: "ar" for Arabic)')
    
    args = parser.parse_args()

    # Process the file and calculate similarity scores
    process_file(args.input_file, args.output_file, args.target_language)

    print(f"Back-Translation Similarity Scores saved to {args.output_file}")
