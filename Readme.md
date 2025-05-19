# Detecting Machine-Generated Text with Naturalness and Data Complete Performance
![Framework_overview](DiscrimText_Overview.PNG)


DiscrimText is a novel approach for detecting machine-generated text (MGT) produced by large language models (LLMs). Unlike traditional detection methods that rely on isolated linguistic features or simple probabilistic metrics, DiscrimText integrates three key features to improve detection performance:

- **Naturalness**: Quantifies the linguistic predictability of the text.
- **Prediction Accuracy**: Measures the Prediction Accuracy of text-completion models on the text.
- **Perturbation Discrepancy**: Evaluates the sensitivity of the text to minor perturbations.

## Machine-generated Text detection with DiscrimText

This repository contains instructions on how to classify Machine generated text with **DiscrimText**, including how to access the dataset.
  
### Downloading Dataset for training n-gram model and testing dataset
<p align="left">
    <img src="dataset_stucture.PNG" alt="TestingDataset" width="300">
</p>

#### 1. `n-gram training Datasets`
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
      - After obtaining the summaries, we send these summaries back to the **Gemini** and **DeepSeek** models to generate a more readable and detailed version of the summary.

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
To train the N-gram model use n-gram training dataset. It includes various text files:

- Example files: `file1.txt`, `file2.txt`, etc.
To train the N-gram model and compute the naturalness, you can use the code provided in the [Ngram Model](https://github.com/DiscrimText/MGT_Detection/tree/main/Source_code/n-gram_chachelm) repository. Follow the instructions in the repository to preprocess the data and train the model and compute naturalness of text.

#### 2. `Compute Perturbation` 
Compute the log probability of the text using the following commands.

For Chatgpt
```bash
python Text_logprobability.py /path/to/text/files --model gpt-3.5-turbo --model_type chatgpt --output_file chatgpt_log_probs.json

```
For Claude 
```bash
python Text_logprobability.py /path/to/text/files --model claude-2 --model_type claude2 --output_file claude_log_probs.json

```


##### `Adding Perturbation`
Adding perturbation to text using this command
```bash
python perturbation.py path/to/input_folder --output_folder path/to/output_folder \
--n_perturb 3 --span_length 2 --mask_pct 0.4 --model t5-large
```
After adding perturbation use the same commands to compute log probability of perturbated text


#### 3. `Performance`

- Compute performance using text completion models like ChatGPT-3.5 and Claude 2.
- Provide incomplete text as prompts to the models and ask them to complete it.
- Evaluate the prediction accuracy of the model's completions and use the scores as feature(performance) for text detection.

## Steps for Machine Generated Text Detection

### 1. **Naturalness, Prediction Accuracy and Perturbation Discrepancy Computing**
   - **Naturalness:** Naturalness score computed with the N-gram model.
   - **Prediction Accuracy:** Performance score get from text complete models(ChatGPT3.5 and Claude2) using prompts.
   - **Perturbation Discrepancy:** Perturbation Discrepancy values Computed with the difference of Log probability before and after the perturbation of text(ChatGPT3.5 and Claude2).

### 2. **Training and Testing the Classifier**
    - Combine performance metrics and naturalness scores and perturbation discrepency metric.
    - Train an SVM classifier to distinguish between HCT and MGT.
To perform machine generated text detection use the following scripts available in the repository:

   ```bash
   python Classifier.py --datasets_dir path_to_your_datasets_folder
   ```
Replace path_to_your_datasets_folder with the actual path to your datasets folder containing performance, naturalness scores and perturbation discrepancy.


