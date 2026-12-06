# BBC News Article Classification using NLP

An end-to-end natural language processing and machine learning project that classifies news articles into five categories: **business, entertainment, politics, sport and technology**.

The project compares Bag of Words, TF-IDF and custom text preprocessing across classical machine learning classifiers. It uses training-only cross-validation to select a model and a separate held-out test set to evaluate its performance.

## Results at a glance

| Metric | Result |
| --- | ---: |
| Test accuracy | **97.65%** |
| Test macro F1-score | **97.61%** |
| Mean cross-validation macro F1-score | 97.12% |
| Correct test predictions | 623 / 638 |
| Incorrect test predictions | 15 / 638 |
| Best model | Custom Bag of Words + Multinomial Naive Bayes |

## Dataset

The BBC News Classification dataset contains 2,225 articles published in 2004–2005. After checking for invalid records and conflicting labels, 101 duplicate articles were removed, leaving 2,124 articles.

| Dataset split | Articles |
| --- | ---: |
| Original dataset | 2,225 |
| Cleaned dataset | 2,124 |
| Training set (70%) | 1,486 |
| Held-out test set (30%) | 638 |

The input feature is the `text` column and the target is the `category` column. The split is stratified to preserve class proportions, using a random seed of 101.

![Training category distribution](outputs/01_category_counts.png)

## Project workflow

```mermaid
flowchart TD
    A[Raw news articles] --> B[Data cleaning and duplicate removal]
    B --> C[Stratified train-test split]
    C --> D[Training data exploration]
    D --> E[Text preprocessing and vectorization]
    E --> F[Five-fold cross-validation of seven models]
    F --> G[Select best model and refit on training data]
    G --> H[Held-out test evaluation]
    C --> I[Held-out test data]
    I --> H
    H --> J[Error analysis and model serialization]
```

The vocabulary and any TF-IDF weights are fitted within each training fold, not on its validation data or on the held-out test set. This helps prevent data leakage.

## Exploratory data analysis

The notebook investigates category balance, article length, outliers and frequent words. Technology and politics articles tend to be longer, but the length distributions overlap substantially, so the classifiers use article text rather than length alone.

![Article length distributions](outputs/02_length_distributions.png)

![Article lengths by category](outputs/04_length_boxplot.png)

![Most frequent tokens by category](outputs/05_top_words_by_category.png)

## Text preprocessing and feature engineering

- **Custom analyzer:** removes punctuation, converts text to lowercase, tokenizes and removes English stopwords.
- **Bag of Words:** represents documents as numerical word-count vectors using `CountVectorizer`.
- **TF-IDF:** adjusts word-count features according to their frequency across the corpus and normalizes document vectors.
- **Sparse matrices:** store non-zero feature values efficiently without allocating space for every zero.

The demonstrated custom Bag of Words training matrix contains 1,486 articles and 27,956 vocabulary features. Only 0.53% of the matrix entries are non-zero. Sparse storage uses approximately 2.52 MiB compared with 316.95 MiB for an equivalent dense matrix.

![Sparse matrix density](outputs/06_sparse_density.png)

## Model comparison

Seven configurations were evaluated using five-fold stratified cross-validation on the training data. The model with the highest mean macro F1-score was selected for final testing.

| Model | Validation accuracy | Validation macro F1 |
| --- | ---: | ---: |
| **Custom BoW + Naive Bayes** | **97.31%** | **97.12%** |
| BoW + Naive Bayes | 97.17% | 96.99% |
| TF-IDF + Logistic Regression | 96.57% | 96.42% |
| Custom TF-IDF + Naive Bayes | 95.69% | 95.44% |
| TF-IDF + Random Forest | 94.62% | 94.47% |
| TF-IDF + Naive Bayes | 92.20% | 91.59% |
| Majority baseline | 23.69% | 7.66% |

![Cross-validation model comparison](outputs/07_model_comparison.png)

The custom Bag of Words pipeline achieved the highest mean validation score. Its advantage over default Bag of Words was small (0.14 percentage points in macro F1), so the results do not establish that custom preprocessing is consistently superior. Adding TF-IDF to Naive Bayes reduced performance in this experiment.

## Final model evaluation

The selected model was refitted on the complete training set and evaluated on the held-out test set.

| Category | Precision | Recall | F1-score | Test articles |
| --- | ---: | ---: | ---: | ---: |
| Business | 98.60% | 93.38% | 95.92% | 151 |
| Entertainment | 98.18% | 97.30% | 97.74% | 111 |
| Politics | 95.28% | 100.00% | 97.58% | 121 |
| Sport | 100.00% | 99.34% | 99.67% | 151 |
| Technology | 95.37% | 99.04% | 97.17% | 104 |
| **Macro average** | **97.49%** | **97.81%** | **97.61%** | **638** |

### Confusion matrix

![Held-out test confusion matrix](outputs/08_confusion_matrix.png)

Sport was the strongest category by F1-score. All 121 political articles were correctly classified, while business accounted for 10 of the 15 test errors, including five articles predicted as politics and four as technology.

![Per-category evaluation metrics](outputs/09_category_metrics.png)

### Understanding the learned features

The notebook examines learned word associations through Naive Bayes log-probability contrasts. Words such as *shares* and *economy* are associated with business, *election* with politics, *rugby* with sport and *software* with technology.

![Learned category-specific word features](outputs/10_learned_features.png)

## Repository structure

```text
BBC-News-Article-Classification/
├── BBC_News_Classification.ipynb
├── text_preprocessing.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── bbc-text.csv                 # Download separately
└── outputs/
    ├── 01_category_counts.png
    ├── ...                         # Other generated plots
    ├── 10_learned_features.png
    ├── cv_model_comparison.csv
    ├── test_classification_report.csv
    └── news_classifier.joblib       # Generated locally
```

The dataset and serialized model are not intended to be committed to Git. The notebook regenerates the model, plots and evaluation reports.

## Installation and usage

### 1. Download the dataset

- [BBC CSV mirror on GitHub](https://github.com/osamaalaa70/BBC_News_Text_Classification/blob/main/bbc-text.csv) — use the **Download raw file** option.
- [Original BBC dataset and research attribution](https://derekgreene.com/bbc/).

Create the `data` folder if it does not exist and save the CSV as `data/bbc-text.csv`, relative to the notebook. The CSV must contain `category` and `text` columns.

### 2. Install dependencies

Open a terminal in the project folder. Python 3.11 or 3.12 is recommended.

```bash
python -m pip install -r requirements.txt
```

The notebook supports NLTK English stopwords when available. The reported results used the scikit-learn English stopwords fallback (318 words). Keep this same preprocessing configuration if you want to reproduce the reported scores; using NLTK instead may change the results.

### 3. Run the notebook

```bash
python -m notebook
```

Open `BBC_News_Classification.ipynb`, restart the kernel and run all cells from top to bottom. The notebook can also be opened in VS Code using the correct Python environment.

### 4. Make a prediction

After running the notebook, pass a new article to the trained pipeline:

```python
article = "The football team won the championship after scoring twice in the final."
print(best_model.predict([article])[0])
```

Expected example category: `sport`. The pipeline automatically preprocesses and vectorizes the text before predicting its class.

To reuse the locally saved model in a later session, run from the project directory with the helper module and compatible dependencies installed:

```python
import joblib

model = joblib.load("outputs/news_classifier.joblib")
print(model.predict([article])[0])
```

Only load serialized models that you created or otherwise trust.

## Technologies used

Python · Pandas · NumPy · Matplotlib · Seaborn · NLTK · Scikit-learn · Joblib · Jupyter Notebook

## Key findings and limitations

- Classical NLP and machine learning can achieve strong results on this five-category dataset without deep learning.
- Bag of Words outperformed TF-IDF when paired with Naive Bayes in the recorded experiment.
- The corpus consists of historical BBC articles, so the test score does not establish performance on current news, other publishers or unseen topics.
- The model always chooses one of the five known categories; it does not detect whether an article belongs outside those categories.
- Duplicate removal handles normalized exact duplicates, not all possible near-duplicate articles. A random stratified split also does not measure performance on future news.

## Data attribution

BBC News dataset (2004–2005), compiled for research by Derek Greene and Pádraig Cunningham. See the [original dataset page](https://derekgreene.com/bbc/) and their ICML 2006 paper, *Practical Solutions to the Problem of Diagonal Dominance in Kernel Document Clustering*.

Copyright in the original news articles belongs to the BBC. The dataset is provided separately for research/non-commercial use and is not redistributed with this repository.
