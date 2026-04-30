# 🚗 Vehicle Similarity Search — FAISS Vector Database Project

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-Vector_DB-orange?style=for-the-badge&logo=meta&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-red?style=for-the-badge&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF-green?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-14%2C993_Cars-purple?style=for-the-badge)

**Find similar used vehicles using semantic vector search — no SQL, no exact matching, just meaning.**

[Features](#-features) · [How It Works](#-how-it-works) · [Installation](#-installation) · [Usage](#-usage) · [Project Structure](#-project-structure) · [Tech Stack](#-tech-stack)

</div>

---

## Problem Statement

Traditional search is **exact matching**:
```sql
SELECT * FROM cars WHERE brand = 'Toyota' AND fuel = 'Diesel'
```

- Misses "Toyota Innova Crysta" if you searched "Toyota Innova"  
- Can't handle "luxury diesel SUV automatic" as a free-text query  
- No concept of *how similar* two results are  

**This project solves that** using a **Vector Database (FAISS)** — every car is converted into a mathematical vector, and search finds the *nearest vectors* to your query. Similar cars cluster together in vector space.

---

##  Features

| Feature | Description |
|---|---|
|  **Semantic Search** | Understand free-text queries like "budget diesel hatchback" |
|  **Millisecond Search** | FAISS searches 15,000 vectors in < 5ms |
|  **Similarity Scores** | Each result shows a % match score |
|  **Streamlit Web UI** | Clean, interactive browser-based interface |
|  **Persistent Index** | Build once, reload instantly — no re-training needed |
|  **Rich Metadata** | Shows brand, model, year, price, km driven per result |

---

##  How It Works

```
RAW CSV DATA
     │
     ▼
┌─────────────────────────────────────────────────────────┐
│  TEXT DESCRIPTION BUILDER                               │
│  "Honda City 2019 Petrol Manual first owner 45,000 km"  │
└───────────────────────┬─────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────┐
│  TF-IDF VECTORIZER                                      │
│  Text → [0.0, 0.71, 0.0, 0.45, 0.53, ...]  (300 dims)  │
└───────────────────────┬─────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────┐
│  L2 NORMALIZATION                                       │
│  Scale each vector to unit length ( |v| = 1.0 )        │
└───────────────────────┬─────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────┐
│  FAISS IndexFlatIP                                      │
│  Store 14,993 vectors · Cosine Similarity Search       │
└─────────────────────────────────────────────────────────┘
```

### Search Flow

```
User Query: "Toyota diesel automatic first owner"
       │
       ▼  vectorize + normalize
Query Vector: [0.0, 0.82, 0.11, 0.44, ...]
       │
       ▼  index.search(query_vec, k=5)
FAISS finds top-5 nearest vectors in ~2ms
       │
       ▼  retrieve metadata
┌─────────────────────────────────────────────┐
│  #1  Toyota Fortuner 2023 Diesel Auto  91%  │
│  #2  Toyota Innova Crysta 2022 D Auto  84%  │
│  #3  Toyota Land Cruiser 2020 D Auto   79%  │
│  #4  Mercedes GLE 2021 Diesel Auto     68%  │
│  #5  BMW X5 2019 Diesel Automatic      65%  │
└─────────────────────────────────────────────┘
```

---

##  Project Structure

```
vehicle-similarity-search/
│
├──  vehicle_search.py          ← Build pipeline (run once to create index)
├──  app.py                     ← Streamlit web application
├──  requirements.txt           ← Python dependencies
├──  LEARN_VECTOR_DATABASE.txt  ← Complete learning guide
│
├──  used_cars_dataset_v2.csv   ← Raw dataset (14,993 Indian used cars)
│
└──  artifacts/                 ← Auto-generated after running vehicle_search.py
    ├── vehicles.index            ← FAISS index (all 14,993 vectors)
    ├── vectorizer.pkl            ← TF-IDF model (needed for query vectorization)
    ├── vehicles_meta.csv         ← Original DataFrame for displaying results
    └── embeddings.npy            ← Raw numpy embeddings array
```

---

##  Installation

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/vehicle-similarity-search.git
cd vehicle-similarity-search
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

**requirements.txt**
```
faiss-cpu>=1.7.4
scikit-learn>=1.3.0
pandas>=2.0.0
numpy>=1.24.0
streamlit>=1.28.0
```

---

##  Usage

### Step 1 — Build the Vector Index (run once)

```bash
python vehicle_search.py
```

Expected output:
```
[✓] Loaded 14993 vehicles from 'used_cars_dataset_v2.csv'
[✓] Built text descriptions
[✓] Created embeddings of shape: (14993, 300)
[✓] FAISS index built — 14993 vectors indexed
[✓] Artifacts saved to 'artifacts/'
```

>  This step only needs to be run **once**. The index is saved to disk and reloaded automatically by the web app.

---

### Step 2 — Launch the Streamlit Web App

```bash
streamlit run app.py
```

Then open your browser at: **http://localhost:8501**

---

### Step 3 — Search!

Type any natural language query into the search box:

| Query Example | What It Finds |
|---|---|
| `Toyota Innova Petrol Automatic first owner` | Innova variants with matching specs |
| `Budget car petrol manual under 3 lakh` | Affordable small cars |
| `BMW luxury sedan automatic low mileage` | Premium sedans with low usage |
| `Hyundai Creta 2020 Diesel` | Creta models near that year/fuel |
| `Second hand Maruti Swift cheap` | Budget Swift listings |

---

##  Tech Stack

### FAISS — Facebook AI Similarity Search

> A library for efficient similarity search over dense vectors. Developed by Meta AI Research.

```python
import faiss

dim   = 300                          # vector dimension
index = faiss.IndexFlatIP(dim)       # Inner Product index (= cosine when normalized)
index.add(embeddings)                # add all 14,993 vectors

distances, indices = index.search(query_vec, k=5)  # find top-5 in ~2ms
```

| Index Type | Method | Best For |
|---|---|---|
| `IndexFlatL2` | Exact · Euclidean distance | Small datasets, exact results |
| `IndexFlatIP` | Exact · Cosine similarity | **Used in this project** |
| `IndexIVFFlat` | Approximate · Clustered | 1M+ vectors, faster search |
| `IndexHNSW` | Approximate · Graph-based | Best speed/accuracy tradeoff |

---

### TF-IDF Vectorization

> Converts car descriptions into 300-dimensional numerical vectors.

**TF-IDF = Term Frequency × Inverse Document Frequency**

- Words like `"owner"` that appear in every listing → **near-zero weight** (ignored)
- Words like `"Innova"` or `"Fortuner"` that are specific → **high weight** (important)

```python
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(
    max_features=300,    # keep top 300 most informative terms
    ngram_range=(1, 2)   # single words AND word pairs ("Diesel Manual", "first owner")
)
```

---

### Cosine Similarity

After L2 normalization, the dot product between two vectors equals their cosine similarity:

```
similarity = v1 · v2   (ranges from 0.0 to 1.0)

1.0 = Identical  |  0.5 = Somewhat Similar  |  0.0 = Completely Different
```

This is why two Toyota Fortuners get a score of **0.91** — they point in nearly the same direction in 300-dimensional space.

---

##  Dataset

| Property | Value |
|---|---|
| **File** | `used_cars_dataset_v2.csv` |
| **Total Records** | 14,993 used cars |
| **Unique Brands** | 43 (Maruti Suzuki, Hyundai, Honda, Toyota…) |
| **Columns** | Brand, Model, Year, Age, KM Driven, Transmission, Owner, FuelType, Price |
| **Source** | Indian used car market listings |

**Top Brands in Dataset:**

```
Maruti Suzuki ████████████████████  4,615
Hyundai       ██████████            2,468
Honda         █████                 1,291
Toyota        ████                  1,116
Mahindra      ███                     744
```

---

##  Learning Goals

This project teaches you:

- ✅ **What a vector database is** and why it's different from SQL
- ✅ **How FAISS works** — indexing, search, distance metrics
- ✅ **Text embeddings** — turning words into numbers (TF-IDF)
- ✅ **Cosine similarity** — measuring how "close" two vectors are
- ✅ **Building a real search pipeline** from raw CSV → web app

>  For a complete explanation of every concept, read `LEARN_VECTOR_DATABASE.txt` included in this project.

---

##  Possible Extensions

| Idea | Difficulty | Description |
|---|---|---|
| Neural Embeddings | Medium | Replace TF-IDF with `sentence-transformers` for true semantic understanding |
| Price Filtering | Easy | Add sidebar sliders to filter by price range |
| ChromaDB Version | Easy | Rewrite using ChromaDB for simpler code |
| IVF Index | Medium | Use `IndexIVFFlat` for faster search when scaling to millions of cars |
| REST API | Medium | Wrap search in a FastAPI endpoint |
| Hybrid Scoring | Hard | Combine vector similarity with price/year preferences |

---

##  App Preview

```
┌──────────────────────────────────────────────────────────────────┐
│   Vehicle Similarity Search                                    │
│  Powered by FAISS Vector Database · 15,000+ Used Cars           │
├──────────────────────────────────────────────────────────────────┤
│    14,993      43 Brands      300 Dims       FAISS FlatIP    │
├──────────────────────────────────────────────────────────────────┤
│   [Toyota Innova Diesel Automatic first owner          ]   │
├──────────────────────────────────────────────────────────────────┤
│  #1  Toyota Innova Hycross · Petrol · Auto · 2024  ████  91%   │
│  #2  Toyota Innova Crysta  · Diesel · Auto · 2022  ███   84%   │
│  #3  Toyota Fortuner       · Diesel · Auto · 2023  ███   79%   │
└──────────────────────────────────────────────────────────────────┘
```

---

##  Acknowledgements

- **[FAISS](https://github.com/facebookresearch/faiss)** — Facebook AI Research
- **[scikit-learn](https://scikit-learn.org/)** — TF-IDF implementation
- **[Streamlit](https://streamlit.io/)** — Web app framework
- **Dataset** — Indian Used Cars Market

---

<div align="center">

Made with  as a Vector Database Learning Project

⭐ Star this repo if it helped you learn!

</div>
