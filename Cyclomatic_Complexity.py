import pandas as pd
import os
from radon.complexity import cc_visit
import argparse

# Function to process the code and compute cyclomatic complexity
def compute_complexity(input_folder, output_folder):
    # List to store the results
    complexity_data = []

    # Loop through all Excel files in the input folder
    for filename in os.listdir(input_folder):
        if filename.endswith('.xlsx'):
            input_file = os.path.join(input_folder, filename)
            
            # Read the Excel file
            df = pd.read_excel(input_file)

            # Process each row in the Excel file
            for index, row in df.iterrows():
                # Get the file number and formatted code
                file_name = str(row['Fileno.'])
                code = row['formatted_code']

                # Ensure that the code is a valid string
                if isinstance(code, str):
                    # Define the full path to save the .py file
                    output_file = os.path.join(output_folder, f"{file_name}.py")

                    # Write the code to a .py file (if not empty)
                    with open(output_file, 'w', encoding='utf-8') as f:
                        f.write(code)
                    
                    # Calculate the Cyclomatic Complexity using cc_visit
                    try:
                        # Parse the code and calculate the complexity
                        parsed_code = cc_visit(code)
                        complexity = sum([block.complexity for block in parsed_code])
                    except Exception as e:
                        complexity = None
                        print(f"Error calculating complexity for file {file_name}: {e}")
                else:
                    # If the code is not a valid string, set complexity to None
                    complexity = None

                # Append the result to the list
                complexity_data.append({
                    'Fileno.': file_name,
                    'Complexity': complexity
                })

    # Create a DataFrame for the complexity data
    complexity_df = pd.DataFrame(complexity_data)

    # Define the path to save the output Excel file
    output_excel = os.path.join(output_folder, 'complexity_results.xlsx')

    # Write the complexity data to an Excel file
    complexity_df.to_excel(output_excel, index=False)

    print(f"Complexity data has been saved to {output_excel}")

# Main function to parse command-line arguments
def main():
    # Set up argument parsing
    parser = argparse.ArgumentParser(description="Compute Cyclomatic Complexity of Python code.")
    
    # Define arguments for input folder and output folder
    parser.add_argument('input_folder', type=str, help="Path to the input folder containing Excel files.")
    parser.add_argument('--output_folder', type=str, required=True, help="Path to the output folder where results and Python files will be saved.")
    
    # Parse the command-line arguments
    args = parser.parse_args()
    
    # Call the function with the provided arguments
    compute_complexity(args.input_folder, args.output_folder)

if __name__ == "__main__":
    main()
