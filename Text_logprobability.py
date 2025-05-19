import os
import argparse
import openai
import anthropic
import pandas as pd
from tqdm import tqdm

# API Keys
OPENAI_API_KEY = "your-openai-api-key"  # Replace with your OpenAI API Key
ANTHROPIC_API_KEY = "your-anthropic-api-key"  # Replace with your Anthropic API Key

openai.api_key = OPENAI_API_KEY
client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

class LogProbabilityCalculator:
    def __init__(self):
        pass

    def calculate_logprobs(self, text):
        results = {
            'chatgpt': None,
            'claude2': None,
            'errors': []
        }
        
        # ChatGPT 3.5 calculation
        try:
            chatgpt_response = openai.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": text}],
                max_tokens=1,
                logprobs=True,
                top_logprobs=5
            )
            if chatgpt_response.choices[0].logprobs:
                results['chatgpt'] = sum([lp.logprob for lp in chatgpt_response.choices[0].logprobs.content])
        except Exception as e:
            results['errors'].append(f"ChatGPT Error: {str(e)}")
        
        # Claude 2 calculation
        try:
            claude_response = client.messages.create(
                model="claude-2.1",
                max_tokens=1,
                messages=[{"role": "user", "content": text}],
                logprobs=True,
                top_logprobs=5
            )
            if claude_response.logprobs:
                results['claude2'] = sum([lp.logprob for lp in claude_response.logprobs])
        except Exception as e:
            results['errors'].append(f"Claude Error: {str(e)}")
            
        return results

def process_files(input_path, output_file):
    calculator = LogProbabilityCalculator()
    data = []
    
    txt_files = [f for f in os.listdir(input_path) if f.endswith('.txt')]
    
    for filename in tqdm(txt_files, desc="Processing files"):
        file_path = os.path.join(input_path, filename)
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            
            results = calculator.calculate_logprobs(text)
            
            data.append({
                'Filename': filename,
                'ChatGPT LogProb': results['chatgpt'],
                'Claude2 LogProb': results['claude2'],
                'Errors': '; '.join(results['errors']) if results['errors'] else None
            })
            
        except Exception as e:
            data.append({
                'Filename': filename,
                'ChatGPT LogProb': None,
                'Claude2 LogProb': None,
                'Errors': str(e)
            })
    
    # Create and save Excel file
    df = pd.DataFrame(data)
    df.to_excel(output_file, index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Calculate Log Probabilities using ChatGPT 3.5 and Claude 2')
    parser.add_argument('input_folder', type=str, help='Path to folder containing text files')
    parser.add_argument('--output', '-o', default='log_probs.xlsx', 
                       help='Output Excel file path (default: log_probs.xlsx)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input_folder):
        print(f"Error: Input folder '{args.input_folder}' does not exist!")
        exit(1)
    
    process_files(args.input_folder, args.output)
    print(f"\nResults saved to {args.output}")
