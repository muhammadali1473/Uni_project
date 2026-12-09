# Machine Learning, Deep Learning and Data Science in IntelliRAG

## Honesty statement

* **Pretrained, not trained.** The transformer (`all-MiniLM-L6-v2`) is used for *inference only*. No transformer is trained or fine-tuned in this project.
* **Classifier trained on user labels only.** There is no bundled or synthetic training set. The classifier trains on documents/text the user labels (or a CSV they import). With too little data it refuses to train and reports no metrics.
* **Benchmark is separate.** An optional button trains/evaluates on the public *20 Newsgroups* dataset to demonstrate evaluation on a standard corpus; its labels differ from the project categories and it needs internet to download.
* **Metrics are measured.** Accuracy/precision/recall/F1/confusion matrix come from real predictions on a stratified hold-out set (≥20 samples and ≥5 per class) or stratified k-fold cross-validation (≥3 per class). Otherwise "not available" is shown.

## Machine learning (scikit-learn)

### TF-IDF
Term Frequency × Inverse Document Frequency weights a word by how often it appears in a document and how rare it is across documents. We use unigrams+bigrams with sublinear tf (`1+log tf`) after NLTK preprocessing.

### Logistic Regression
A linear model: `P(class k | x) = softmax(Wx + b)`. Trained by minimising cross-entropy loss with L2 regularisation. Gives calibrated-ish probabilities used as the confidence score.

### Multinomial Naive Bayes
Assumes word counts are conditionally independent given the class: `P(c|d) ∝ P(c) Π P(w|c)`. Very fast and strong for small text datasets.

### K-Means clustering
Chunks are represented by their 384-d embeddings. K-Means repeatedly (1) assigns each point to the nearest centroid and (2) moves each centroid to the mean of its points, minimising inertia (sum of squared distances). If *k* is not given we pick the *k* in 2…10 with the best **silhouette score**. Cluster keywords are the top mean-TF-IDF terms of its chunks; representative chunks are those closest to the centroid. PCA projects to 2-D for plotting.

### Similarity
* **TF-IDF cosine** – lexical similarity.
* **Semantic cosine** – similarity of transformer embeddings.
* Cosine is implemented in NumPy: `cos(A,B) = A·B / (‖A‖‖B‖)` and cross-checked against scikit-learn in tests.

### Evaluation
`accuracy`, weighted/macro `precision`, `recall`, `F1`, full `classification_report`, and the confusion matrix (rendered as a Seaborn heatmap).

## Deep learning (PyTorch + Transformers)

`all-MiniLM-L6-v2`: 6 transformer encoder layers, hidden size 384, 12 attention heads, ~22 M parameters, WordPiece tokenizer, mean pooling → 384-d sentence vector.

1. Text → WordPiece tokens → ids.
2. Token + position embeddings.
3. Six layers of multi-head **self-attention** + feed-forward networks: every token's representation is updated using all other tokens, capturing context.
4. Mean pooling over tokens (ignoring padding).
5. L2 normalisation → dot product = cosine similarity.

`GET /api/dl/models` returns the *live* architecture read from the loaded model (`config.hidden_size`, layers, heads, parameter count), the real tokenisation, embedding vectors, and timings.

**Pretrained vs from scratch.** Pretrained = weights learnt earlier by the model's authors on huge data; we only run forward passes (`torch.no_grad()`, `model.eval()`). Training from scratch would randomly initialise weights and optimise them on our own corpus — far more data and compute than a student project has.

## Data science libraries – where each is used

| Library | Concrete uses |
|---|---|
| NumPy | cosine similarity, vector/matrix algebra lab (dot, norm, det, inverse, eigenvalues, SVD), embedding statistics, PCA via SVD, array handling for FAISS |
| Pandas | DataFrames of documents/chunks, cleaning (dedupe, missing values), describe/summaries, search/filter, CSV & Excel export, spreadsheet ingestion |
| Matplotlib | distribution charts, histograms, cluster scatter, metric bars, rendering pipeline (Agg backend → base64 PNG) |
| Seaborn | confusion-matrix heatmaps, correlation heatmap, similarity heatmaps, styled bar/hist/scatter |
| NLTK | tokenisation, stop-words, WordNet lemmatisation, keywords |
| spaCy | named-entity recognition (needs `en_core_web_sm`; shown as unavailable otherwise) |
| scikit-learn | TF-IDF, LogisticRegression, MultinomialNB, KMeans, PCA, metrics, train/test split, cross-validation |
| PyTorch | runtime for the transformer; device selection; `no_grad` inference |
| Sentence-Transformers | pretrained embedding model |
| FAISS | exact cosine nearest-neighbour search |
