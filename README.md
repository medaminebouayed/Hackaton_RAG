# 🥐 Assistant Expert Boulangerie/Pâtisserie (Système RAG)

Ce projet est une application web basée sur [Streamlit](https://streamlit.io/), implémentant un système RAG (Retrieval-Augmented Generation) conçu pour agir comme un assistant expert en boulangerie et pâtisserie. 

Il permet d'ingérer des documents PDF (recettes, fiches techniques, etc.), de les transformer en embeddings vectoriels, de les stocker dans une base de données PostgreSQL, puis d'interroger un chatbot intelligent alimenté par l'API Groq qui s'appuie sur ces connaissances.

## 🚀 Fonctionnalités

- **📥 Ingestion de PDFs** : Extrait le texte des documents PDF, le découpe en fragments (chunks) configurables, le convertit en vecteurs via `sentence-transformers/all-MiniLM-L6-v2` et le sauvegarde dans PostgreSQL.
- **💬 Chatbot RAG** : Interface de discussion où l'assistant répond à vos questions en se basant *uniquement* sur les documents ingérés, avec citation des sources et scores de pertinence.
- **🧠 Modèle IA (Groq)** : Utilise l'API ultra-rapide de Groq (modèle `llama-3.1-8b-instant` par défaut) pour une génération de réponse fluide et précise.

## 🛠️ Prérequis

- **Python 3.8+**
- **[PostgreSQL](https://www.postgresql.org/)** avec l'extension **[pgvector](https://github.com/pgvector/pgvector)** installée et activée.
- Une clé **[API Groq](https://console.groq.com/)**.

### Table PostgreSQL requise

Assurez-vous de créer la table suivante dans votre base de données avant de lancer l'application :
```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS embeddings (
    id SERIAL PRIMARY KEY,
    id_document INT,
    texte_fragment TEXT,
    vecteur vector(384) -- all-MiniLM-L6-v2 produit des vecteurs de dimension 384
);
```

## 📦 Installation

1. Clonez ce dépôt ou téléchargez les fichiers du projet.
2. Installez les dépendances requises via `pip`:
```bash
pip install streamlit psycopg2-binary python-dotenv pgvector pypdf sentence-transformers groq numpy
```

3. Créez un fichier `.env` à la racine du projet avec vos informations de connexion et votre clé API :
```env
# Configuration Base de données PostgreSQL
PGHOST=localhost
PGPORT=5432
PGDATABASE=recherche_semantique
PGUSER=postgres
PGPASSWORD=votre_mot_de_passe

# Configuration Groq
GROQ_API_KEY=votre_cle_api_groq
GROQ_MODEL=llama-3.1-8b-instant
```

## 🏃‍♂️ Utilisation

Démarrez l'application Streamlit avec la commande suivante :
```bash
streamlit run app.py
```

L'interface web s'ouvrira automatiquement dans votre navigateur par défaut. Vous pourrez naviguer via le menu latéral entre :
- **L'accueil** : Présentation globale du système RAG.
- **📥 Ingestion PDFs** : Placez vos PDFs dans le dossier de votre choix (par défaut `./enzymes`), ajustez la taille de découpage et le chevauchement (overlap), puis lancez l'ingestion depuis l'interface.
- **💬 Chatbot RAG** : Posez toutes vos questions techniques sur la boulangerie ou la pâtisserie. L'assistant cherchera les passages pertinents dans vos PDFs vectorisés et vous fournira une réponse précise et sourcée.
