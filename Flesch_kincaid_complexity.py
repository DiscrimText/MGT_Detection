import os  
import nltk
import syllapy
import pandas as pd 
import argparse

# Step 1: Text Preprocessing
def segment_sentences(text): 
    """Segment the text into sentences."""
    return nltk.sent_tokenize(text)

# Step 2: Statistical Feature Extraction
def count_words(text):
    """Count the total number of words in the text."""
    words = nltk.word_tokenize(text)
    return len([word for word in words if word.isalpha()])

def count_syllables(text):
    """Count the total number of syllables in the text."""
    words = nltk.word_tokenize(text)
    total_syllables = sum(syllapy.count(word) for word in words if word.isalpha())
    return total_syllables

# Step 3: Complexity Calculation
def flesch_kincaid_readability_score(text):
    sentences = segment_sentences(text)  # Step 1
    Nwords = count_words(text)  # Step 2
    Nsyllables = count_syllables(text)  # Step 2
    Nsentences = len(sentences)  # Step 2
    
    if Nsentences == 0 or Nwords == 0:
        return 0  # To prevent division by zero

    # Average Sentence Length (ASL) and Average Syllables per Word (ASW)
    ASL = Nwords / Nsentences
    ASW = Nsyllables / Nwords

    # Flesch-Kincaid Readability Score formula
    complexity_score = 0.39 * ASL + 11.8 * ASW - 15.59
    return complexity_score

# Function to process all files in the input folder and output the results to Excel
def process_folder(input_folder, output_file):
    # List to store results
    results = []
    
    # Loop over all text files in the input folder
    for filename in os.listdir(input_folder):
        if filename.endswith(".txt"):
            file_path = os.path.join(input_folder, filename)
            
            # Read the content of the file
            with open(file_path, 'r', encoding='utf-8') as file:
                text = file.read()
            
            # Calculate Flesch-Kincaid Readability Score
            score = flesch_kincaid_readability_score(text)
            
            # Append the result to the list
            results.append({'File Name': filename, 'Readability Score': score})
    
    # Create a DataFrame from the results list
    df = pd.DataFrame(results)

    # Write the DataFrame to an Excel file
    df.to_excel(output_file, index=False)

# Main function to handle command-line arguments and execution
if __name__ == "__main__":
    # Setup argument parser
    parser = argparse.ArgumentParser(description="Process text files and calculate Flesch-Kincaid Readability Scores.")
    parser.add_argument('input_folder', type=str, help="Path to the input folder containing .txt files")
    parser.add_argument('output_file', type=str, help="Path to the output Excel file")
    
    # Parse the command-line arguments
    args = parser.parse_args()
    
    # Process the files and generate the Excel output
    process_folder(args.input_folder, args.output_file)
    
    print(f"Process completed! Results saved to {args.output_file}")
