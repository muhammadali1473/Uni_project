# Viva Preparation – IntelliRAG

Short answers in simple English. Use the files in brackets to show the code.

## A. The project

**1. What is IntelliRAG?** A web app where you upload documents, then ask questions and get answers with citations. It also contains labs that show the Machine Learning, Deep Learning and Data Science used underneath.

**2. What problem does it solve?** Students have many lecture files. Searching them by keyword misses meaning, and chatbots can invent facts. IntelliRAG finds the right passages first and makes the AI answer from them.

**3. Why is it not just a PDF chatbot?** It has its own ML models (classification, clustering, similarity), a deep-learning embedding model, charts, a dataset explorer and an evaluation section — all computed from real data.

## B. RAG

**4. What is RAG?** Retrieval-Augmented Generation: first *retrieve* relevant text from your documents, then *generate* an answer using only that text.

**5. Why not send the whole document to Grok?** Documents are too long, it is expensive, and the model gets distracted. Retrieval sends only the best few passages.

**6. What is chunking and why overlap?** We split text into small pieces (≈800 characters). Overlap (≈120) stops an idea being cut in half at a boundary. [`chunking_service.py`]

**7. What is an embedding?** A list of 384 numbers that represents the meaning of a text. Similar meanings give similar numbers.

**8. How do you find relevant chunks?** Embed the question, then find chunk vectors with the highest cosine similarity using FAISS. [`vector_store.py`]

**9. What is cosine similarity?** The cosine of the angle between two vectors: `A·B / (‖A‖‖B‖)`. 1 = same direction (same meaning), 0 = unrelated.

**10. What is FAISS?** A library from Meta for fast vector search. We use the exact (flat) index, which is accurate and fast enough at this scale.

**11. What if the answer is not in the documents?** The prompt tells Grok to say so, and the UI shows a note. It must not make up sources.

**12. How are citations created?** Each retrieved chunk is numbered `[1]`, `[2]`… in the prompt with its file and page. Grok cites those numbers; the UI shows the matching file/page/snippet. [`citations.py`]

**13. How does multi-document search work?** All documents share one index. A per-document cap in the reranker keeps one file from taking all slots. [`reranker.py`]

**14. What does the reranker do?** It mixes the semantic score (80%) with keyword overlap (20%) to order results better.

## C. Deep learning

**15. Which deep-learning model?** `all-MiniLM-L6-v2`, a transformer with 6 layers and 384-dimensional output, run with PyTorch.

**16. Did you train it?** **No.** It is pretrained; we only use it for inference. Saying otherwise would be wrong.

**17. Pretrained vs from scratch?** Pretrained models already learnt language from huge data. Training from scratch needs random weights, huge data and GPUs.

**18. What is a transformer?** A neural network that uses *self-attention*: each word looks at all other words to understand context.

**19. What is self-attention?** For each token, the model computes how much to focus on every other token and mixes their information accordingly.

**20. What is pooling?** Combining all token vectors into one sentence vector — here by averaging.

**21. Why normalise vectors?** Then a simple dot product equals cosine similarity, which is faster.

## D. Machine learning

**22. Which ML algorithms?** TF-IDF + Logistic Regression, TF-IDF + Naive Bayes (classification) and K-Means (clustering).

**23. What is TF-IDF?** A word weight: high if the word is frequent in this document but rare in others.

**24. Logistic Regression vs Naive Bayes?** Logistic Regression learns weights for each word and is usually more accurate; Naive Bayes is simpler, faster and good on tiny datasets.

**25. Where does the training data come from?** From the user: they label documents or import a CSV. We do not invent data. With too little data the app refuses to train and says why.

**26. How do you evaluate?** On data the model did not train on: a stratified hold-out split, or cross-validation for small data. We report accuracy, precision, recall, F1 and a confusion matrix.

**27. What is a confusion matrix?** A table of actual vs predicted classes. The diagonal is correct predictions.

**28. Precision vs recall vs F1?** Precision: of predicted X, how many were X. Recall: of real X, how many we found. F1: their harmonic mean.

**29. How does K-Means work?** Pick k centres, assign points to the nearest centre, move centres to the mean, repeat until stable.

**30. How do you choose k?** Try k=2…10 and take the best silhouette score (how well separated the clusters are). [`clustering.py`]

**31. What is the 20 Newsgroups benchmark?** A standard public text dataset. We use it only to demonstrate evaluation on real labelled data; it is not your data.

## E. Data science libraries

**32. Where is NumPy used?** Cosine similarity, matrix algebra lab, embedding statistics, PCA via SVD. [`numpy_operations.py`]

**33. Where is Pandas used?** DataFrames of documents/chunks, cleaning, summaries, search, CSV/Excel export, reading CSV/XLSX uploads. [`dataframe_manager.py`]

**34. Where are Matplotlib and Seaborn used?** Server-side charts: distributions, cluster plot (Matplotlib); confusion and correlation heatmaps (Seaborn). [`visualization.py`]

**35. NLTK vs spaCy here?** NLTK does tokenising, stop-words and lemmatising; spaCy does named-entity recognition.

**36. What is lemmatisation?** Reducing a word to its dictionary form: "networks" → "network".

## F. System & deployment

**37. Why FastAPI?** It is fast, async, has automatic validation (Pydantic) and automatic API docs at `/docs`.

**38. How is streaming done?** Server-Sent Events: the backend forwards Grok's tokens as they arrive; the Streamlit app renders them live with `st.write_stream`.

**39. How is the API key protected?** It exists only in the backend `.env`/Render environment. The Streamlit app never sees it.

**40. Why Streamlit + Render?** Streamlit lets the whole project stay in Python; the backend needs a long-running server with enough RAM and disk for PyTorch, FAISS and uploads, which Render provides.

**41. What happens when a document is deleted?** Its vectors are removed from FAISS, its rows from the database, and the file from disk.

**42. What is OCR?** Reading text from images. Scanned PDF pages with no text layer are rendered and sent to Tesseract (if installed).

**42b. Which LLM do you use?** Any OpenAI-compatible chat API. The code is written for xAI Grok; the demo currently runs on Groq (`openai/gpt-oss-120b`) by changing `XAI_BASE_URL` and `XAI_MODEL`. Note Groq (the company) is different from Grok (xAI).

**43. What are the limitations?** Single-user (no login); Tesseract and spaCy model must be installed separately; classifier quality depends on how many labels you provide; Grok and Tavily need API keys; legacy `.doc/.ppt` need LibreOffice.

**44. What would you improve?** User accounts, fine-tuning the embedding model, cross-encoder reranking, hybrid BM25 search, pgvector, background job queue (Celery), evaluation of RAG answers.

## G. Demo script (5 minutes)

1. Dashboard (live counts). 2. Upload 3 PDFs/PPTX → watch progress. 3. Ask a multi-document question → show citations and the sources panel. 4. Ask something not in the documents → it says so. 5. Web mode → live Tavily sources. 6. History → reopen a conversation. 7. Open the API docs at `http://127.0.0.1:8000/docs` to show the ML/DL endpoints (`/api/ml/*`, `/api/dl/*`, `/api/data/*`) and run `pytest` to show the tests.
