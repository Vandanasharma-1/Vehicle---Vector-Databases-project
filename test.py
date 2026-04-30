

import pandas as pd
import numpy as np
import faiss
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
import os



# STEP 1 — LOAD & CLEAN DATA


def load_data(csv_path: str) -> pd.DataFrame:
    """Load the CSV and drop rows with missing critical fields."""
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=['Brand', 'model', 'Transmission', 'FuelType', 'Owner'])
    df = df.reset_index(drop=True)
    print(f"Loaded {len(df)} vehicles from '{csv_path}'")
    return df



# STEP 2 — BUILD TEXT DESCRIPTIONS (what gets turned into vectors)


def build_descriptions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Combine key fields into a single text description per car.
    This text is what the embedding model 'reads'.

    Example output:
        "Maruti Suzuki Swift 2019 Petrol Manual first owner 45000 km"
    """
    def row_to_text(row):
        return (
            f"{row['Brand']} {row['model']} {int(row['Year'])} "
            f"{row['FuelType']} {row['Transmission']} {row['Owner']} owner "
            f"{row['kmDriven']}"
        )

    df['description'] = df.apply(row_to_text, axis=1)
    print(f"Built text descriptions (sample: '{df['description'][0]}')")
    return df



# STEP 3 — VECTORIZE (TF-IDF Embeddings)


def vectorize(df: pd.DataFrame, max_features: int = 300):
    """
    Convert text descriptions into numerical vectors using TF-IDF.

    TF-IDF = Term Frequency x Inverse Document Frequency
    - Common words like 'owner', 'km' get LOW weight
    - Specific words like 'Innova', 'Diesel' get HIGH weight

    After vectorization, we normalize to unit length so that
    cosine similarity = dot product (required for FAISS IndexFlatIP).
    """
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
    raw_matrix = vectorizer.fit_transform(df['description'])          # sparse → dense
    embeddings = normalize(raw_matrix.toarray()).astype('float32')    # L2 normalize
    print(f"Created embeddings of shape: {embeddings.shape}  "
          f"({embeddings.shape[0]} cars × {embeddings.shape[1]} dimensions)")
    return vectorizer, embeddings


# STEP 4 — BUILD FAISS INDEX


def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    """
    Create a FAISS index and add all vehicle embeddings.

    IndexFlatIP = Flat (exact search) using Inner Product (dot product).
    Because vectors are L2-normalized, Inner Product = Cosine Similarity.
    Score of 1.0 = identical,  0.0 = completely different.
    """
    dim = embeddings.shape[1]                   # number of dimensions
    index = faiss.IndexFlatIP(dim)              # create the index
    index.add(embeddings)                       # add all vectors at once
    print(f"[✓] FAISS index built — {index.ntotal} vectors indexed")
    return index



# STEP 5 — SAVE ARTIFACTS


def save_artifacts(index, vectorizer, df, embeddings, output_dir: str = "."):
    """Save the FAISS index, vectorizer, metadata, and embeddings to disk."""
    os.makedirs(output_dir, exist_ok=True)
    faiss.write_index(index, os.path.join(output_dir, "vehicles.index"))
    with open(os.path.join(output_dir, "vectorizer.pkl"), "wb") as f:
        pickle.dump(vectorizer, f)
    df.to_csv(os.path.join(output_dir, "vehicles_meta.csv"), index=False)
    np.save(os.path.join(output_dir, "embeddings.npy"), embeddings)
    print(f"[✓] Artifacts saved to '{output_dir}/'")

# STEP 6 — LOAD ARTIFACTS (for reuse without re-training)


def load_artifacts(artifact_dir: str):
    """Load pre-built FAISS index, vectorizer, and metadata from disk."""
    index      = faiss.read_index(os.path.join(artifact_dir, "vehicles.index"))
    with open(os.path.join(artifact_dir, "vectorizer.pkl"), "rb") as f:
        vectorizer = pickle.load(f)
    df         = pd.read_csv(os.path.join(artifact_dir, "vehicles_meta.csv"))
    print(f"[✓] Loaded artifacts — {index.ntotal} vectors in index")
    return index, vectorizer, df



# STEP 7 — SEARCH


def search_vehicles(query: str, index, vectorizer, df, top_k: int = 5) -> pd.DataFrame:
    """
    Find the top_k most similar vehicles for a free-text query.

    How it works:
      1. Convert query text → vector  (same vectorizer as training)
      2. Normalize the query vector
      3. Ask FAISS to find the nearest vectors in the index
      4. Return the matching rows from the DataFrame

    Parameters:
        query   : e.g. "Toyota Fortuner Diesel Automatic first owner"
        top_k   : how many results to return (default 5)

    Returns:
        DataFrame with matching cars + similarity_score column
    """
    # Vectorize the query
    q_vec = vectorizer.transform([query]).toarray().astype('float32')
    q_vec = normalize(q_vec)

    # FAISS search: returns (distances, indices)
    distances, indices = index.search(q_vec, top_k)

    # Fetch matching rows
    display_cols = ['Brand', 'model', 'Year', 'FuelType',
                    'Transmission', 'Owner', 'kmDriven', 'AskPrice']
    results = df.iloc[indices[0]][display_cols].copy()
    results['similarity_score'] = distances[0].round(4)
    results = results.reset_index(drop=True)
    return results



# MAIN — Full pipeline

def build_pipeline(csv_path: str, artifact_dir: str = "artifacts"):
    """Run the full build pipeline: load → vectorize → index → save."""
    df         = load_data(csv_path)
    df         = build_descriptions(df)
    vectorizer, embeddings = vectorize(df, max_features=300)
    index      = build_faiss_index(embeddings)
    save_artifacts(index, vectorizer, df, embeddings, artifact_dir)
    return index, vectorizer, df


if __name__ == "__main__":
    # BUILD (run once) 
    CSV_PATH     = "used_cars_dataset_v2.csv"   # path to your dataset
    ARTIFACT_DIR = "artifacts"

    index, vectorizer, df = build_pipeline(CSV_PATH, ARTIFACT_DIR)

    #  DEMO SEARCHES 
    demo_queries = [
        "Toyota Innova Petrol Automatic first owner low mileage",
        "Maruti Swift Diesel Manual second owner budget car",
        "BMW Sedan Petrol Automatic luxury",
        "Hyundai Creta 2020 Diesel",
    ]

    print("\n" + "=" * 65)
    print("  VEHICLE SIMILARITY SEARCH DEMO")
    print("=" * 65)

    for query in demo_queries:
        print(f"Query: '{query}'")
        results = search_vehicles(query, index, vectorizer, df, top_k=3)
        print(results.to_string(index=False))
        print("-" * 65)