import pandas as pd

colonne_date = "date"  # Replace "date" with the actual column name if different
colonne_ville = "ville"  # Replace "ville" with the actual column name if different

# Example: create a DataFrame named 'chunk' (replace with your actual data loading code)
chunk = pd.DataFrame({
	colonne_date: ["2024-06-01", "2024-06-02", None],
	colonne_ville: [" Paris ", "LYON", "marseille "]
})

chunk[colonne_date] = pd.to_datetime(chunk[colonne_date], errors='coerce')
chunk[colonne_ville] = chunk[colonne_ville].str.strip().str.lower()

import pandas as pd
import numpy as np
import faiss
import time
from sentence_transformers import SentenceTransformer

# === 1. Charger le fichier CSV nettoyé ===
fichier = "evenements_recents_paris_lille.csv"
df = pd.read_csv(fichier, sep=";", encoding="utf-8")

# === 2. Garder les colonnes utiles ===
colonnes_utiles = [
    "Titre", "Description", "Description longue",
    "Première date - Début", "Ville", "Région", "Pays"
]
df = df[colonnes_utiles]

# === 3. Prendre un échantillon aléatoire de 2000 ===
df_sample = df.sample(n=2000, random_state=42).copy()

# === 4. Préparer les textes à vectoriser ===
def preparer_texte(row):
    return (
        f"Titre: {row.get('Titre', '')}. "
        f"Description: {row.get('Description', '')}. "
        f"Détails: {row.get('Description longue', '')}. "
        f"Date: {row.get('Première date - Début', '')}. "
        f"Lieu: {row.get('Ville', '')}, {row.get('Région', '')}, {row.get('Pays', '')}."
    )

df_sample["texte"] = df_sample.apply(preparer_texte, axis=1)

# === 5. Initialiser le modèle sentence-transformers local ===
model_name = "all-MiniLM-L6-v2"  # modèle léger, rapide, efficace
model = SentenceTransformer(model_name)

# === 6. Vectorisation locale par batchs ===
batch_size = 10
embeddings = []

for i in range(0, len(df_sample), batch_size):
    batch_textes = df_sample["texte"].iloc[i:i+batch_size].tolist()
    batch_embeddings = model.encode(batch_textes, show_progress_bar=False)
    embeddings.extend(batch_embeddings)
    print(f"[INFO] Batch {i//batch_size + 1} vectorisé.")
    time.sleep(0.5)  # pour ne pas saturer la machine

# === 7. Associer les embeddings aux lignes vectorisées ===
df_sample["embedding"] = embeddings

# === 8. Indexation dans FAISS ===
embedding_array = np.array(embeddings).astype("float32")
index = faiss.IndexFlatL2(embedding_array.shape[1])
index.add(embedding_array)

# === 9. Sauvegardes ===
faiss.write_index(index, "faiss_index.bin")
df_sample.to_csv("evenements_vectorises.csv", sep=";", index=False, encoding="utf-8")

print("✅ Vecteurs indexés dans Faiss et sauvegardés avec un modèle local sentence-transformers.")



# === 10. Tester la recherche sémantique ===
query = "concert gratuit à Lille"
query_embedding = model.encode([query]).astype("float32")

# Recherche dans l’index FAISS
k = 5  # nombre de résultats
_, indices = index.search(query_embedding, k)

# Affichage des résultats
print(f"\n🔍 Résultats pour la requête : '{query}'\n")
for i, idx in enumerate(indices[0]):
    evenement = df_sample.iloc[idx]
    print(f"🔹 Résultat {i+1}")
    print("Titre :", evenement['Titre'])
    print("Description :", evenement['Description'])
    print("Date :", evenement['Première date - Début'])
    print("Ville :", evenement['Ville'])
    print("-" * 40)
