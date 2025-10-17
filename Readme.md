Un système intelligent de recommandation d'événements culturels utilisant la technologie RAG (Retrieval-Augmented Generation) avec vectorisation et recherche sémantique.

🎯 Objectifs du Projet
Découverte intelligente : Recommander des événements culturels pertinents basés sur les préférences utilisateur

Filtrage temporel : Se concentrer sur les événements récents (moins d'un an)

Recherche sémantique : Comprendre l'intention derrière les requêtes des utilisateurs

Génération contextuelle : Fournir des réponses naturelles et informatives

🏗️ Architecture Technique
Stack Technologique
Composant	Technologie	Rôle
Vectorisation	Mistral Embeddings + Sentence Transformers	Conversion texte → vecteurs
Base Vectorielle	FAISS	Recherche sémantique rapide
LLM	Mistral AI	Génération de réponses naturelles
Traitement	LangChain	Orchestration du pipeline RAG
Données	OpenAgenda CSV	Catalogue d'événements culturels
Environnement	Jupyter Notebook + Python 3.12	Développement et exécution
📊 Flux de Données
Collecte → Fichiers CSV OpenAgenda

Filtrage → Événements récents (<1 an) à Paris/Lille

Prétraitement → Nettoyage et préparation des textes

Vectorisation → Embeddings avec Mistral/Sentence Transformers

Indexation → Stockage FAISS pour recherche rapide

Recherche → Similarité sémantique avec requêtes utilisateur

Génération → Réponses contextuelles via Mistral

🚀 Installation et Démarrage
Prérequis
Python 3.8+

Jupyter Notebook

Clé API Mistral

Installation des Dépendances
bash
# Installer les packages requis
pip install pandas numpy faiss-cpu sentence-transformers
pip install mistralai==0.4.2
pip install langchain langchain-community

# Pour l'analyse de données
pip install chardet python-dateutil
Configuration
python
# Configuration Mistral API
API_KEY = "votre_cle_api_mistral"
📁 Structure du Projet
text
projet-rag-evenements/
├── 📊 Données/
│   ├── evenements-publics-openagenda.csv          # Source originale
│   ├── evenements_nettoyes.csv                    # Données nettoyées
│   ├── evenements_recents_paris_lille.csv         # Événements filtrés
│   └── evenements_vectorises.csv                  # Données vectorisées
├── 🔧 Traitement/
│   ├── filtrer_evenements_final.ipynb            # Notebook principal
│   ├── vectorisation.py                          # Script de vectorisation
│   ├── test.py                                   # Tests unitaires
│   └── preprocessing.py                          # Prétraitement
├── 💬 Interface/
│   ├── chat.py                                   # Chatbot interactif
│   └── main.py                                   # Point d'entrée
├── 🗄️ Modèles/
│   └── faiss_index.bin                           # Index vectoriel FAISS
└── 📄 Documentation/
    ├── README.md
    └── Rapport Technique - Copie.pdf
🛠️ Utilisation
1. Filtrage des Événements
python
# Exécuter le notebook de filtrage
jupyter notebook filtrer_evenements_final.ipynb

# Ou via le script
python preprocessing.py
2. Vectorisation des Données
python
# Vectoriser avec Mistral (cloud)
python vectorisation.py

# Ou vectoriser localement avec Sentence Transformers
python vectorisation_local.py
3. Lancer le Chatbot
python
# Démarrer l'interface de chat
python main.py

# Ou directement
python chat.py
🎮 Fonctionnalités
🔍 Recherche Sémantique
Recherche par intention : Comprend "spectacles amusants" vs "comedies"

Filtrage géographique : Paris et Lille

Frais de traitement : Événements récents uniquement

💬 Chatbot Intelligent
python
# Exemple d'interaction
Utilisateur: "Quels concerts gratuits à Lille ce weekend ?"

Bot: "🎵 Voici des concerts gratuits à Lille :
      • Concert Jazz - Place Rihour (Samedi)
      • DJ Set Gratuit - Bar Le Local
      • Groupe Local - Parc Urbain"
📈 Filtres Avancés
Temporel : Événements des 12 derniers mois

Géographique : Paris et Lille

Sémantique : Similarité de sens, pas juste mots-clés

⚙️ Configuration Technique
Modèles d'Embedding
Mistral Embed : 1024 dimensions (cloud)

all-MiniLM-L6-v2 : 384 dimensions (local)

Paramètres FAISS
Index : IndexFlatL2 (recherche exacte)

Métrique : Distance L2 (Euclidienne)

Capacité : Jusqu'à 10K événements

Paramètres Mistral
Modèle : mistral-small

Temperature : 0.7

Contexte : 8K tokens