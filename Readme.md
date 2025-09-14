# Detecting Machine-Generated Text with Data Naturalness and Data Complete Performance
![Framework_overview](Overview.PNG)


DiscrimText is a novel approach for detecting machine-generated text (MGT) produced by large language models (LLMs). Unlike traditional detection methods, DiscrimText integrates three key features to improve detection performance:

- **Naturalness**: Quantifies the linguistic predictability of the data.
- **Prediction Accuracy**: Measures the Prediction Accuracy of text-completion models on the data.
- **Perturbation Discrepancy**: Evaluates the sensitivity of the text to minor perturbations.
- **Back-Translation Similarity**: Measures the consistency of the data’s meaning when translated into another language and back to the original.
- **Data Complexity**: Quantifies the structural and lexical diversity of the data scores.

## Machine-generated Text detection with DiscrimText

This repository contains instructions on how to classify Machine generated text with **DiscrimText**, including how to access the dataset.
  
### Downloading Dataset for training n-gram model and testing dataset
<p align="left">
    <img src="dataset_structure.PNG" alt="TestingDataset" width="300">
</p>

#### 1. `N-gram training Datasets`
Download the N-gram text data to train the N-gram model using this link: [N-gram Text Data](https://drive.google.com/file/d/14HJJzGIT5aQDSpQ6l96k1iYUdDZIEe5R/view?usp=sharing)
```bash
python ngram_dataset.py --output_folder <path_to_output_folder>
```
#### 2. `testing Datasets`

```bash
python Data_download.py --output_folder <path_to_output_folder>
```
- **Machine-Generated_text**:
    - **Summarize Text**:
      - The text is passed through **Gemini** and **DeepSeek** models to generate a summary.
    - **Generate Text from Summary**:
      - After obtaining the summaries, send these summaries back to the **Gemini** and **DeepSeek** models to generate a more readable and detailed version of the summary.

#### Data structure
```plaintext
Test Dataset (for text Completion Models)
    ├── Human Constructed Text
    │   ├── File1.txt
    │   ├── File2.txt
    │   └── ...
    └── Machine Generated Text
        ├── File1.txt
        ├── File2.txt
        └── ...
```

###  `Computation of Features`
#### 1. `Compute naturalness using N-gram model`
To train the N-gram model use N-gram training dataset. It includes various text files:

- Example files: `file1.txt`, `file2.txt`, etc.
To train the N-gram model and compute the naturalness, you can use the code provided in the [Ngram Model](https://github.com/DiscrimText/MGT_Detection/tree/main/Source_code/n-gram_chachelm) repository. Follow the instructions in the repository to preprocess the data and train the model and compute naturalness of text.

### 2. `Compute Perturbation Discrepancy` 
#### 1. `Text` 
Compute the log probability of the text using the following command.

```bash
python Text_log_probability.py /path/to/text/files --output text_results.xlsx
```
#### 1. `Code`
Compute the log probability of the Code using the following command.
```bash
python Code_log_Probability.py /path/to/python/files --output code_results.xlsx
```

#### `Adding Perturbation`
##### 1 `Adding Text Perturbation`
Adding perturbation to text using this command
```bash
python Text_perturbator.py path/to/input_folder --output_folder path/to/output_folder --n_perturb 3 --span_length 2 --mask_pct 0.4 --model t5-large
```
After adding perturbation use the same commands to compute log probability of perturbated text
##### 2 `Adding Code Perturbation`
Adding perturbation to text using this command
```bash
python Code_perturbator.py /path/to/input/folder --output_folder /path/to/output/folder --n_perturbations 50 --alpha 0.5 --beta 0.5 --lambda_spaces 3 --lambda_newlines 2
```
After adding perturbation use the same commands to compute log probability of perturbated code


#### 3. `Performance`

- Compute performance using text completion models like ChatGPT-3.5 and Claude 2.
- Provide incomplete text as prompts to the models and ask them to complete it.
- Evaluate the prediction accuracy of the model's completions and use the scores as feature(performance) for text detection.

#### 4. `Back-Translation Similarity`
##### 1. `For Text`
To compute the Back-Translation Similarity between an original text and its back-translated version, use the following command.
```bash
python Back_translation_similarity_text.py /path/to/input/folder/input_dataset.xlsx /path/to/output/folder/output_results.xlsx
```
##### 2. `For Code`
To compute the Back-Translation Similarity between an original code and its back-translated version, use the following command.
```bash
python Back_translation_similarity_code.py /path/to/input_file.xlsx /path/to/output_file.xlsx
```
#### 5. `Complexity`
##### 1. `For Text Flesch-Kincaid Complexity`
To compute the Flesch-Kincaid Complexity of text use the following command.
```bash
python Flesch_kincaid_complexity.py /path/to/input/folder --output_folder /path/to/output/folder
```
##### 2. `For Code Cyclomatic Complexity`
To compute the Cyclomatic Complexity of code use the following command
```bash
python Cyclomatic_Complexity.py /path/to/input/folder --output_folder /path/to/output/folder

```
## Steps for Machine Generated Text Detection

### 1. **Naturalness, Prediction Accuracy, Perturbation Discrepancy, Back Similarity and Complexity Computing**
   - **Naturalness:** Naturalness score computed with the N-gram model.
   - **Prediction Accuracy:** Performance score get from data complete models e.g ChatGPT3.5 and Claude2.
   - **Perturbation Discrepancy:** Perturbation Discrepancy values computed with the difference of Log probability before and after the perturbation of data (ChatGPT3.5 and Claude2).
   - **Back-Translation Similarity:** Similarity of the Data's meaning after translating it to another language and back to the original language.
   - **Text Complexity:** Text complexity evaluated using readability scores such as Flesch-Kincaid(for text) and Cyclomatic Complexity(for code).


### 2. **Training and Testing the Classifier**
    - Combine Naturalness score, Prediction Accuracy, Perturbation Discrepancy, Back Similarity and Complexity metrics.
    - Train an SVM classifier to distinguish between HCT and MGT.
To perform machine generated text detection use the following scripts available in the repository:

   ```bash
   python Classifier.py --datasets_dir path_to_your_datasets_folder
   ```
Replace path_to_your_datasets_folder with the actual path to your datasets folder containing performance, naturalness scores and perturbation discrepancy.


