# Advancing-Arabic-Medical-QA (AraHealthQA 2025)

**Paper**: Egyhealth at General Arabic Health QA (MedArabiQ): An Enhanced RAG Framework with Large-Scale Arabic Q&A Medical Data
🔗 https://aclanthology.org/2025.arabicnlp-sharedtasks.31.pdf

**Authors:** Hossam Amer, Rawan Tarek Taha, Gannat Elsayed, Ensaf Hussein Mohamed
**Affiliation:** School of Information Technology and Computer Science, Nile University, Giza, Egypt
**Contact:** [hossamyasseramer@gmail.com](mailto:hossamyasseramer@gmail.com), [rawantarek516@gmail.com](mailto:rawantarek516@gmail.com), [gelsayed@nu.edu.eg](mailto:gelsayed@nu.edu.eg), [EnMohamed@nu.edu.eg](mailto:EnMohamed@nu.edu.eg)

A prototype **Retrieval-Augmented Generation (RAG)** system for **Arabic medical question answering**, leveraging a large-scale Arabic Q&A dataset. This repository implements a modular pipeline that combines **preprocessing, specialty classification, query enhancement, hybrid retrieval, and LLM-based answer generation**.

---

## 📄 Project Overview

Arabic medical QA systems face challenges due to:

- Scarcity of high-quality Arabic datasets.
- Arabic language complexity (rich morphology, multiple dialects, diverse writing forms).

To address these, we designed an **enhanced RAG pipeline** that leverages approximately **1 million Arabic medical Q&A pairs** from sources including **MedArabiQ**, **AHD**, and **MAQA Arabic**. Experimental results show that this approach **improves answer relevance and quality**, achieving a **BERTScore of 0.86** versus 0.82 for baseline systems.

**Key Features:**

- Arabic-specific text preprocessing and normalization.
- Medical specialty classification using a fine-tuned AraBERT model.
- Query enhancement with Google Gemma (optional).
- Hybrid retrieval combining **vector embeddings (ChromaDB)** and **BM25 re-ranking**.
- LLM-based answer generation using **ChatGroq** (or interchangeable providers).
- Modular, end-to-end RAG pipeline optimized for large datasets.

---

## 🏗 System Architecture

The pipeline consists of the following components:

1. **Preprocessing:** Noise removal, Arabic word normalization (e.g., Alef variants → ﺍ, final Yaa → ﻯ, remove Tatweel), and category harmonization.
2. **Query Correction (Gemma):** Optional typo correction to improve query understanding.
3. **Medical Specialty Classification:** Fine-tuned AraBERT model classifies queries into 20 medical specialties.
4. **Query Processing & Filtering:** Search is applied only to the top 5 predicted specialties, reducing search space.
5. **Hybrid Retrieval:** Retrieve candidate QA pairs using embeddings + BM25, followed by **re-ranking** (Score = 0.7·Cosine + 0.3·BM25).
6. **LLM Generation:** Generate coherent answers using retrieved context.

**System Diagram:**

```
User Input → Gemma (optional) → Specialty Classifier → Filtered Query → Embedding Retrieval → Re-ranking → LLM → Response
```

---

## 🛠 Repository Structure

- `main.ipynb`: Main notebook implementing the end-to-end pipeline.
- `README.md`: Project overview, instructions, and usage.

---

## ⚙️ Requirements

- **Python:** 3.8+ (tested on 3.11.13)
- **GPU:** Optional, for faster transformer/embedding inference
- **Python packages:**

  - `chromadb`, `rank_bm25`, `sentence_transformers==4.1.0`
  - `langchain==0.1.20`, `langchain-core==0.1.52`, `langchain-groq==0.1.0`
  - `transformers`, `torch`, `pandas`, `scikit-learn`, `tqdm`, `numpy`

- **External APIs (optional):**

  - Google Gemma (`google.genai`) for query enhancement
  - ChatGroq or other LLM provider for generation

**Quick Install:**

```bash
pip install chromadb rank_bm25 sentence_transformers==4.1.0
pip install --no-cache-dir "langchain==0.1.20" "langchain-core==0.1.52" "langchain-groq==0.1.0"
pip install transformers torch pandas scikit-learn tqdm numpy
```

---

## 🔧 Configuration

- **Dataset Path:** Update in `main.ipynb` to your local dataset, e.g.,
  `/kaggle/input/maqa-dataset/Balanced/Balanced/Train.xlsx`
- **ChromaDB Persistent Storage:** Update folders if not using Kaggle:
  `/kaggle/working/finalbgd`, `/kaggle/working/Database`
- **API Keys:**

  - Google Gemma: `genai.Client(api_key="API_KEY")`
  - ChatGroq: replace API key in `get_llm`
  - **Do not commit keys**; use environment variables or a secret manager.

---

## ▶️ How to Run

1. Open `main.ipynb` in **Jupyter**, **Colab**, or **Kaggle**.
2. Update dataset paths and API keys.
3. Run cells sequentially.

**Example Usage:**

```python
# Retrieve top QA pairs for a query
top_pairs = Advance_RAG("ما هي أعراض التهاب الزائدة الدودية؟")
for p in top_pairs:
    print(p)

# Run the full RAG pipeline with LLM generation
Pipeline("ما هو علاج ضغط الدم؟")
```

**Key Functions:**

- `preprocess_arabic_text(text)`: Arabic text cleaning and normalization.
- `classif_speciality(enhanced_query)`: Specialty classification.
- `enhance_query_with_gemma(raw_query)`: Optional query enhancement.
- `Advance_RAG(user_query)`: Full retrieval pipeline, returns top QA pairs.
- `Pipeline(query)`: Integrates retrieval with LLM answer generation.

---

## 📊 Experimental Results

- **Classifier Accuracy:** 0.74 F1-score for 20 specialties.
- **Retrieval Performance:** Precision@5 ~0.068; MRR ~0.259
- **Full Pipeline BERTScore:** 0.8620 (vs. 0.8287 for baseline naïve RAG)

---

## ⚠️ Disclaimer

This is a **research prototype** for Arabic medical QA. It is **not a medical advice system**. Always defer to qualified healthcare professionals.

---

## 📚 References

1. Abdelhay, M. et al., _Deep learning for Arabic healthcare: Medicalbot_, 2023.
2. Abu Daoud, M. et al., _MedArabiQ: Benchmarking LLMs on Arabic Medical Tasks_, 2025.
3. Al-Majmar, N. et al., _AHD: Arabic Healthcare Dataset_, 2024.
4. Alhuzali, H. et al., _MentalQA: Annotated Arabic Mental Healthcare QA Corpus_, 2024.
5. Antoun, W. et al., _AraBERT: Transformer-based model for Arabic NLP_, 2020.
6. Labadi, J., _Altibbi: Arabic online medical forum_, 2025.

---
