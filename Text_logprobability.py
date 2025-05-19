import os
import argparse
import json
import openai
import anthropic
from tqdm import tqdm

# API Keys
OPENAI_API_KEY = "your-openai-api-key"  # Replace with your OpenAI API Key
ANTHROPIC_API_KEY = "your-anthropic-api-key"  # Replace with your Anthropic API Key

openai.api_key = OPENAI_API_KEY
anthropic.api_key = ANTHROPIC_API_KEY

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class LogProbabilityCalculator:
    def __init__(self, model_name='gpt-3.5-turbo', model_type='chatgpt'):
        self.model_name = model_name
        self.model_type = model_type
        
    def calculate_logprob(self, text):
        if self.model_type == 'chatgpt':
            return self._get_logprob_chatgpt(text)
        elif self.model_type == 'claude2':
            return self._get_logprob_claude2(text)
        else:
            raise ValueError("Unsupported model type")
    
    def _get_logprob_chatgpt(self, text):
        # Call the OpenAI API for ChatGPT 3.5
        try:
            response = openai.Completion.create(
                model=self.model_name,
                prompt=text,
                max_tokens=1000,
                logprobs=5,  # Number of top tokens to consider for log probability
                temperature=0.0
            )
            logprobs = response['choices'][0]['logprobs']['token_logprobs']
            return sum(logprobs)
        except Exception as e:
            print(f"Error in ChatGPT API: {e}")
            return None
    
    def _get_logprob_claude2(self, text):
        # Call the Anthropic API for Claude 2
        try:
            response = anthropic.Completion.create(
                model="claude-2",
                prompt=text,
                max_tokens=1000,
                logprobs=5  # For Claude, you can adjust according to the API's support
            )
            # Assuming Claude 2 provides similar logprob output as GPT
            logprobs = response['choices'][0]['logprobs']
            return sum(logprobs)
        except Exception as e:
            print(f"Error in Claude 2 API: {e}")
            return None

def process_files(input_path, output_file, calculator):
    # Get all txt files in input directory
    txt_files = [f for f in os.listdir(input_path) if f.endswith('.txt')]
    
    if not txt_files:
        print(f"No .txt files found in {input_path}")
        return
    
    results = []
    
    for filename in tqdm(txt_files, desc="Processing files"):
        input_path_file = os.path.join(input_path, filename)
        
        try:
            with open(input_path_file, 'r', encoding='utf-8') as f:
                text = f.read()
            
            logprob = calculator.calculate_logprob(text)
            results.append({
                "filename": filename,
                "log_probability": logprob,
                "text_length": len(text),
                "tokens": len(text.split())
            })
                
        except Exception as e:
            print(f"\nError processing {filename}: {str(e)}")
            results.append({
                "filename": filename,
                "error": str(e)
            })
    
    # Save results
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Text Log Probability Calculator')
    parser.add_argument('input_folder', type=str, help='Path to folder containing input text files')
    parser.add_argument('--output_file', type=str, default='log_probs.json',
                      help='Output JSON file path (default: log_probs.json)')
    parser.add_argument('--model', type=str, default='gpt-3.5-turbo',
                      help='Pretrained model name (default: gpt-3.5-turbo)')
    parser.add_argument('--model_type', type=str, default='chatgpt',
                      choices=['chatgpt', 'claude2'], help="Choose model: 'chatgpt' or 'claude2'")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input_folder):
        print(f"Error: Input folder '{args.input_folder}' does not exist!")
        exit(1)
    
    print(f"\n{'='*40}")
    print(f"Initializing model: {args.model}")
    print(f"Model type: {args.model_type}")
    print(f"Input folder: {args.input_folder}")
    print(f"Output file: {args.output_file}")
    print(f"{'='*40}\n")
    
    calculator = LogProbabilityCalculator(model_name=args.model, model_type=args.model_type)
    process_files(args.input_folder, args.output_file, calculator)
    print("\nLog probability calculation complete!")

the output should be in one excel sheet
