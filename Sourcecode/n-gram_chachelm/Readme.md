# Computation of Naturalness (same as Ray et al.)

## Table of Contents
 
1. [Overview](#overview)
2. [Prerequisites](#prerequisites)
3. [Preprocessing](#preprocessing)
    - [Step 1: Extract and Preprocess Text Files](#step-1-extract-and-preprocess-text-files)
4. [Evaluation](#evaluation)
    - [Step 2: Prepare Evaluation Directory](#step-2-prepare-evaluation-directory)
5. [Training](#training)
    - [Step 3: Train Language Model](#step-3-train-language-model)
6. [Testing](#testing)
    - [Step 4: Run Tests](#step-4-run-tests)
7. [Troubleshooting](#troubleshooting)
8. [License](#license)

## Overview

This project preprocesses text files, trains a language model using n-grams, and evaluates the model's performance through 10-fold cross-validation.

## Prerequisites

- Python 3.x (for text preprocessing)
- Python 2.7 (for legacy n-gram training and evaluation scripts)
- NLTK (for text tokenization)
- G++ compiler
- SRILM toolkit (for n-gram language modeling)

The Naturalness component uses a separate environment due to its legacy dependencies.

## Preprocessing

### Step 1: Extract and Preprocess Text Files

1. **Extract Text Files**: Ensure all text files are in a directory called `input_dir`.

2. **Run Preprocessing Script**:
    ```bash
    ./walk.py input_dir output_dir
    ```
    - `output_dir` will contain:
        - `0.txt`: Un-tokenized text.
        - `0.txt.lines`: Tokenized text stored in lines.
        - `0.txt.tokens`: Tokenized text written in a single line (for training LM).

3. **Modify Lexer for Other Formats**: (Optional)
    - To process other types of text or formats, modify the lexer in `walk.py`:
        ```python
        os.system('python process_text.py %s' % output)
        ```

## Evaluation

### Step 2: Prepare Evaluation Directory

1. **Rename Output Folder**:
    ```bash
    mv output_dir files
    ```

2. **Create Evaluation Directory Structure**:
    ```bash
    mkdir -p evaluation/data/sample_project/files
    mv files/* evaluation/data/sample_project/files
    ```


## Training

### Step 3: Train Language Model

1. **Run Training Script**:

   ```bash
   cd evaluation
   python2.7 bin/train.py data/sample_project 3
   ```

   - `3` denotes the order of the global n-gram model.
   - The legacy training script requires Python 2.7 and the SRILM toolkit.

## Testing

### Step 4: Run Tests

1. **Compile the Completion Program**:

   From the `evaluation` directory, execute:

   ```bash
     cd code
     make -B CC="g++ -std=gnu++98" CXX="g++ -std=gnu++98"
     cp completion ../completion
     cd ..
   ```

2. **Find Full Command List**:

   ```bash
   ./completion
   ```

3. **Necessary Parameters**:

   ```text
   -INPUT_FILE         Path to the input file
   -NGRAM_FILE         Path to the n-gram model file
   -NGRAM_ORDER        Order of the n-gram language model
   ```

4. **Optional Parameters**:

   ```text
   -ENTROPY                Calculate cross-entropy instead of token suggestions
   -TEST                   Test mode without debug information
   -FILES                  Evaluate multiple files
   -DEBUG                  Output debug information
   -OUTPUT_FILE            Specify the output file
   -BACKOFF                Enable the back-off technique
   -CACHE                  Enable the local cache model
   -CACHE_ONLY             Use only the local cache model
   -CACHE_ORDER            Maximum n-gram order used in the cache
   -CACHE_DYNAMIC_LAMBDA   Enable dynamic interpolation weighting
   -CACHE_LAMBDA           Specify a fixed interpolation weight
   -WINDOW_CACHE           Enable sliding-window caching
   -WINDOW_SIZE            Specify the cache window size
   -FILE_CACHE             Build the cache using file-level context
   -SCOPE_FILE             Specify the scope file
   -RELATED_FILE           Enable caching using related files
   -FILE_DIR               Directory containing the related files
   ```

5. **Naturalness Configuration for DiscrimText**:

   To compute cross-entropy using the global n-gram and local cache configuration described in DiscrimText, execute:

   ```bash
   ./completion -INPUT_FILE <input_file> \
   -NGRAM_FILE <ngram_model_file> \
   -NGRAM_ORDER 3 \
   -CACHE \
   -CACHE_ORDER 6 \
   -WINDOW_CACHE \
   -WINDOW_SIZE 500 \
   -CACHE_DYNAMIC_LAMBDA \
   -ENTROPY
   ```

   The experimental configuration uses:

   - Global n-gram order: 3
   - Local cache order: 6
   - Sliding cache window: 500 tokens
   - Dynamic interpolation weighting

6. **Example Scripts**:

   Refer to `entropy.bat` and `suggestion.bat` for additional examples of cross-entropy computation and text suggestions. Use the configuration specified above for DiscrimText experiments.

## Troubleshooting

- **SRILM Tools Issue**: If `ngram` and `ngram-count` do not work, download and compile the [SRILM Toolkit](http://www.speech.sri.com/projects/srilm/download.html) for your operating system. Replace the existing binaries in `evaluation/bin/` with the compiled versions.

- **Python Compatibility**: Use Python 2.7 for the legacy n-gram training and evaluation scripts.

- **Compilation Issue**: Ensure G++, Make, and the zlib development library are installed before compiling the completion program.

- **Input File Format**: Ensure the training and testing files are appropriately tokenized before executing the n-gram model.

## License

Refer to the original n-gram implementation for licensing information.

