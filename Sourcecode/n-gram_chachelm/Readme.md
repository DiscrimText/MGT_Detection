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

This component preprocesses text, trains n-gram language models and computes token-level cross-entropy using a global model and a local cache. The inherited training script supports 10-fold cross-validation; this is separate from DiscrimText's five-seed detector evaluation.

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

2. **Run Preprocessing Script**: From the `preprocess/` directory, with a new or empty output directory:
    ```bash
    python3 walk.py input_dir output_dir
    ```
    - `output_dir` will contain:
        - `0.txt`: Un-tokenized text.
        - `0.txt.lines`: Tokenized text stored in lines.
        - `0.txt.tokens`: Tokenized text grouped into lines by the legacy buffering procedure (for training LM).

## Evaluation

### Step 2: Prepare Evaluation Directory

From the `n-gram_chachelm` directory, after preprocessing in `preprocess/`:

1. **Rename Output Folder**:
    ```bash
    mv preprocess/output_dir files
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
   - The legacy training script requires Python 2.7 and working SRILM binaries.
   - The script creates fold-specific language models. For DiscrimText evaluation, use the global ARPA model fitted on the designated external reference corpus, without evaluation-document overlap. Do not train on held-out evaluation texts. Record the exact reference corpus, training command and model file used; the inherited fold-training command is not by itself an exact reproduction of the paper's reference model.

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

   To compute cross-entropy with the corrected global n-gram and local cache implementation, execute (replace the example paths with actual paths):

   ```bash
   ./completion -INPUT_FILE "path/to/document.txt.tokens" \
   -NGRAM_FILE "path/to/reference.3grams" \
   -NGRAM_ORDER 3 \
   -BACKOFF \
   -CACHE \
   -CACHE_ORDER 6 \
   -WINDOW_CACHE \
   -WINDOW_SIZE 500 \
   -CACHE_DYNAMIC_LAMBDA \
   -ENTROPY
   ```

   The corrected configuration uses:

   - Global n-gram order: 3
   - Local cache order: 6
   - Sliding cache window: 500 tokens
   - Dynamic interpolation weighting (gamma = 1)
   - ARPA backoff enabled

   The output `Entropy` is the mean negative log2 token probability (in bits per token). For independent documents, run the command separately or use `-FILES` with one tokenized document path per line. The local cache is reset for each document. Keep the original experimental artifacts separate from this corrected implementation; recompute features and downstream results before claiming numerical equivalence with the reported experiments. The exact transformation from entropy to the paper's Naturalness feature, if any, must match the experimental procedure.
6. **Example Scripts**:

   Refer to `entropy.bat` and `suggestion.bat` for additional examples of cross-entropy computation and text suggestions. Use the configuration specified above for DiscrimText experiments.

## Troubleshooting

- **SRILM Tools Issue**: If `ngram` and `ngram-count` do not work, download and compile the [SRILM Toolkit](http://www.speech.sri.com/projects/srilm/download.html) for your operating system. Replace the existing binaries in `evaluation/bin/` with the compiled versions.

- **Python Compatibility**: Use Python 2.7 for the legacy n-gram training and evaluation scripts.

- **Compilation Issue**: Ensure G++, Make, and the zlib development library are installed before compiling the completion program.

- **Input File Format**: Ensure the training and testing files are appropriately tokenized before executing the n-gram model.

## License

Refer to the original n-gram implementation for licensing information.

