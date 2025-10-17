def main_function():
    print("Bienvenue dans le système RAG de Puls-Events.")
    print("Ce script est prêt à intégrer dans pipeline LangChain + FAISS + Mistral.")
    import pandas as pd
    import numpy as np
    import ast
    from langchain_community.vectorstores import FAISS
    from langchain.schema import Document
    from mistralai.client import MistralClient
    from sentence_transformers import SentenceTransformer
    from langchain.embeddings.base import Embeddings

    # === 1. Charger les événements vectorisés ===
    df = pd.read_csv("evenements_vectorises.csv", sep=";", encoding="utf-8")

    # Convertir la colonne embedding de string vers liste de float
    if isinstance(df["embedding"].iloc[0], str):
        def parse_embedding(x):
            arr = np.fromstring(x.strip("[]"), sep=" ")
            if arr.size == 0:
                arr = np.array(ast.literal_eval(x))
            return arr
        df["embedding"] = df["embedding"].apply(parse_embedding)

    # === 2. Charger le modèle local pour la recherche (sentence-transformers) ===
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # === 3. Construire les documents avec texte + métadonnées ===
    documents = [
        Document(
            page_content=row["texte"],
            metadata={
                "ville": row["Ville"],
                "date": row["Première date - Début"],
            }
        )
        for _, row in df.iterrows()
    ]

    # === 4. Construire la base Faiss avec les embeddings ===
    class LocalEmbedding(Embeddings):
        def embed_documents(self, texts):
            return model.encode(texts).tolist()
        def embed_query(self, text):
            return model.encode([text])[0].tolist()

    vectordb = FAISS.from_documents(documents, embedding=LocalEmbedding())

    # === 5. Fonction pour interroger Mistral (API LLM) ===
    def interroger_mistral(api_key, question, context):
        client = MistralClient(api_key=api_key)
        message = f"Voici des événements proches :\n\n{context}\n\nRéponds à la question : {question}"
        response = client.chat(model="mistral-small", messages=[{"role": "user", "content": message}])
        return response.choices[0].message.content

    # === 6. Boucle de chatbot ===
    api_key = "VOTRE_CLE_API_MISTRAL"  # Remplacez par votre clé API

    print("\n🤖 Chatbot culturel (tape 'exit' pour quitter)\n")

    while True:
        question = input("💬 Toi : ")
        if question.lower() in ["exit", "quit"]:
            break

        # Étape 1 : recherche dans Faiss
        resultats = vectordb.similarity_search(question, k=2)
        contexte = "\n\n".join([doc.page_content for doc in resultats])

        # Étape 2 : génération de réponse avec Mistral
        reponse = interroger_mistral(api_key, question, contexte)
        print(f"\n🤖 Mistral : {reponse}\n")

# Pour exécuter la fonction :
if __name__ == "__main__":
    main_function()
