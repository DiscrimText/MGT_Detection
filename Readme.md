# Detecting Machine-Generated Text via Difficulty-Conditioned Human-Reference Modeling
<p align="center">
    <img src="overview.png" alt="Framework Overview" width="750">
</p>
 

DiscrimText is a novel approach for detecting machine-generated text (MGT) produced by large language models (LLMs). Unlike traditional detection methods, DiscrimText models human-reference behavior using four complementary measurements:

- **Naturalness**: Quantifies linguistic predictability based on token sequence patterns.
- **Text Complexity**: Quantifies linguistic difficulty using readability-based structural and lexical characteristics.
- **Data-Complete Performance**: Measures exact continuation recoverability using text-completion models.
- **Back-Translation Similarity**: Measures semantic stability by comparing original and back-translated text representations.

## Requirements

- NVIDIA GPU with CUDA support
- Python >= 3.10
- Install required packages using:
 
```bash
pip install -r requirements.txt
```

## Machine-generated Text detection with DiscrimText

This repository contains instructions on how to classify Machine generated text with **DiscrimText**, including how to access the dataset.
  
### Dataset for training n-gram model and testing dataset
<p align="left">
    <img src="dataset_structure.PNG" alt="TestingDataset" width="300">
</p>

#### 1. `N-gram training Datasets`
Use the N-gram text data to train the N-gram model using this link: [N-gram Text Data](https://www.kaggle.com/datasets/ltcmdrdata/plain-text-wikipedia-202011)

#### 2. `Testing Datasets`
Use the testing datasets to evaluate the detection performance of DiscrimText using this link: [Testing Datasets](https://drive.google.com/drive/folders/1LAFNx1BRSh4RJ6HvXL6Q7ATdAuupolej?usp=sharing)

- **Machine-Generated_text**:
    - **Summarize Text**:
      - The text is passed through **Gemini** and **DeepSeek** models to generate a summary.
    - **Generate Text from Summary**:
      - After obtaining the summaries, send these summaries back to the **Gemini** and **DeepSeek** models to generate a more readable and detailed version of the summary.

#### 3. `Machine Generated Datasets`
To create the Machine-Generated Text (MGT) dataset, execute:
```bash
python dataset.py --input_dir <path_to_input_txt_files> --output_dir <path_to_output_folder>

```

#### Data structure
```plaintext
Test Dataset (for text Completion Models)
    ├── Human Constructed Text
    │   ├── File (1).txt
    │   ├── File (2).txt
    │   └── ...
    └── Machine Generated Text
        ├── File (1).txt
        ├── File (2).txt
        └── ...
```

###  `Computation of Features`

#### 1. `Compute naturalness using N-gram model`

To train the N-gram model, use the N-gram training dataset.
It includes various text files:

- Example files: `File (1).txt`, `File (2).txt`, etc.

Use the code provided in the [N-gram Model](Sourcecode/n-gram_chachelm) folder. Follow the instructions to preprocess the data, train the model, and compute text naturalness.

To reproduce the experimental configuration, use the following command:

```bash
./completion -INPUT_FILE <input_file> \
-NGRAM_FILE <ngram_model_file> \
-NGRAM_ORDER 3 -CACHE -CACHE_ORDER 6 \
-WINDOW_CACHE -WINDOW_SIZE 500 \
-CACHE_DYNAMIC_LAMBDA -ENTROPY
```

#### 2. `Complexity`
To compute the Flesch-Kincaid Complexity of text use the following command.
```bash
python Flesch_kincaid_complexity.py /path/to/input/folder /path/to/output_results.xlsx
```
#### 3. `Performance`

- Compute performance using text completion models like ChatGPT-3.5 and Claude 2.
- Provide incomplete text as prompts to the models and ask them to complete it.
- Evaluate the prediction accuracy of the model's completions and use the scores as feature(performance) for text detection.
```bash
python Text_completion_accuracy.py --input_dir "path/to/.txt/files" --output_file "path/to/save/excel_sheet.xlsx"
```  

#### 4. `Back-Translation Similarity`
To compute the Back-Translation Similarity between an original text and its back-translated version, use the following command.
```bash
python Back_translation_similarity_text.py /path/to/input_dataset.txt /path/to/output_results.txt ar
```



## Steps for Machine Generated Text Detection

### 1. **Feature Computation**

Compute the required features for each text sample:

- **Naturalness:** Naturalness score computed using an n-gram model trained on the reference corpus.
- **Text Complexity:** Text complexity measured using the Flesch-Kincaid Grade Level.
- **Data-Complete Performance:** Token-level prediction accuracy obtained from text-completion models (e.g., ChatGPT-3.5 and Claude-2) by predicting the missing continuation of a passage.
- **Back-Translation Similarity:** Semantic consistency measured by translating the text to a pivot language and back to the original language, followed by embedding similarity calculation.

The extracted features should be stored in an Excel file along with their corresponding class labels.


### 2. **Human-Reference Modeling and Machine-Generated Text Detection**

DiscrimText does not train a classifier using machine-generated samples. Instead, it learns human-reference behavior using only human-written text:

- Train two Ridge regression functions:
  - $F_1(N,C)$ to estimate expected Data-Complete Performance.
  - $F_2(N,C)$ to estimate expected Back-Translation Similarity.
- Estimate human residual variability using five-fold out-of-fold prediction on the human reference-fitting set.
- Calibrate the anomaly threshold using a disjoint human-written calibration set.
- Detect machine-generated text by measuring positive deviations from human-reference expectations.

To perform machine-generated text detection, run:

```bash
python Discrimtext.py --train_excel train_features.xlsx --test_excel test_features.xlsx --output_excel results.xlsx
```

To perform the ablation study, run:

```bash
python Discrimtext.py --train_excel train_features.xlsx --test_excel test_features.xlsx --output_excel ablation_results.xlsx --ablation
```

