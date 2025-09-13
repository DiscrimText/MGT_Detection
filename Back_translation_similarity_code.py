import pandas as pd
from openai import OpenAI
import os
import time
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import argparse

# Configure DeepSeek API
client = OpenAI(
    api_key="sk-e17da7ffe75e432c824c3ac3c98ad3bb",  # Replace with your API key
    base_url="https://api.deepseek.com/v1"
)

def extract_code_from_response(response_text, language="java"):
    """Extract code from API response based on the language."""
    code_blocks = re.findall(r'```(?:' + language + r')?\s*(.*?)\s*```', response_text, re.DOTALL)
    if code_blocks:
        return code_blocks[0].strip()
    else:
        return response_text.strip()

def translate_python_to_java(python_code):
    """Send Python code to DeepSeek API for Java translation."""
    try:
        response = client.chat.completions.create(
            model="deepseek-coder",
            messages=[{"role": "system", "content": "You are an expert at converting Python code to Java. Provide only the Java code without any additional explanation, comments, or markdown formatting."},
                      {"role": "user", "content": f"Convert this Python code to Java:\n\n{python_code}"}],
            temperature=0.1,
            max_tokens=2000
        )
        raw_response = response.choices[0].message.content.strip()
        java_code = extract_code_from_response(raw_response, language="java")
        return java_code, raw_response
    except Exception as e:
        print(f"API Error: {str(e)}")
        return f"Error: {str(e)}", ""

def translate_java_to_python(java_code):
    """Send Java code to DeepSeek API for Python translation."""
    try:
        response = client.chat.completions.create(
            model="deepseek-coder",
            messages=[{"role": "system", "content": "You are an expert at converting Java code to Python. Provide only the Python code without any additional explanation, comments, or markdown formatting."},
                      {"role": "user", "content": f"Convert this Java code to Python:\n\n{java_code}"}],
            temperature=0.1,
            max_tokens=2000
        )
        raw_response = response.choices[0].message.content.strip()
        python_code_back = extract_code_from_response(raw_response, language="python")
        return python_code_back, raw_response
    except Exception as e:
        print(f"API Error: {str(e)}")
        return f"Error: {str(e)}", ""

def compute_cosine_similarity(text1, text2):
    """Compute the cosine similarity between two text strings."""
    vectorizer = TfidfVectorizer().fit_transform([text1, text2])
    similarity_matrix = cosine_similarity(vectorizer[0:1], vectorizer[1:2])
    return similarity_matrix[0][0]

# Function to process input and output paths
def process_code(input_path, output_path):
    # Load input data from Excel
    df_input = pd.read_excel(input_path)

    # Initialize output dataframe
    if os.path.exists(output_path):
        df_output = pd.read_excel(output_path)

        # Ensure required columns exist
        if 'java_code' not in df_output.columns:
            df_output['java_code'] = ''
        if 'translation_status' not in df_output.columns:
            df_output['translation_status'] = 'Pending'
        if 'raw_response' not in df_output.columns:
            df_output['raw_response'] = ''
        if 'back_translated_python' not in df_output.columns:
            df_output['back_translated_python'] = ''
        if 'cosine_similarity' not in df_output.columns:
            df_output['cosine_similarity'] = 0.0
    else:
        df_output = df_input.copy()
        df_output['java_code'] = ''
        df_output['translation_status'] = 'Pending'
        df_output['raw_response'] = ''
        df_output['back_translated_python'] = ''
        df_output['cosine_similarity'] = 0.0

    # Process each row
    for index, row in df_output.iterrows():
        if row['translation_status'] != 'Completed' and pd.notna(row['code']):
            python_code = row['code']
            print(f"Processing row {index + 1}/{len(df_output)}...")

            # Step 1: Translate Python to Java
            java_code, raw_response = translate_python_to_java(python_code)

            # Step 2: Translate the Java back to Python
            back_python_code, _ = translate_java_to_python(java_code)

            # Step 3: Compute cosine similarity
            cosine_sim = compute_cosine_similarity(python_code, back_python_code)

            # Save the results to the output DataFrame
            df_output.at[index, 'java_code'] = java_code
            df_output.at[index, 'raw_response'] = raw_response
            df_output.at[index, 'back_translated_python'] = back_python_code
            df_output.at[index, 'cosine_similarity'] = cosine_sim
            df_output.at[index, 'translation_status'] = 'Completed' if 'Error:' not in java_code else 'Failed'

            # Save after each translation
            df_output.to_excel(output_path, index=False)
            print(f"Saved row {index + 1}")

            # Add delay to avoid rate limiting
            time.sleep(1)

    print("Translation, back-translation, and similarity calculation complete.")
    print(f"Output saved to: {output_path}")

# Main execution
if __name__ == "__main__":
    # Set up argument parser
    parser = argparse.ArgumentParser(description="Translate Python code to Java, back-translate to Python, and compute cosine similarity.")
    parser.add_argument("input_path", help="Path to the input Excel file containing Python code.")
    parser.add_argument("output_path", help="Path to save the output Excel file.")

    # Parse arguments
    args = parser.parse_args()

    # Process the input file and generate output
    process_code(args.input_path, args.output_path)
