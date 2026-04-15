"""
Training script for RAG model using questions, prompts, and annotations.
Supports English, Hindi, and German languages.
"""

import os
import json
import pandas as pd
import joblib
import numpy as np
from typing import List, Dict, Tuple
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import re

class RAGModelTrainer:
    """Train a RAG model from questions, prompts, and annotations"""
    
    def __init__(self, languages: List[str] = ["English", "Hindi", "German"]):
        self.languages = languages
        self.language_map = {
            "English": ["US", "UK"],
            "Hindi": ["Assam"],  # Using Indian region data for Hindi
            "German": []  # Will use hardcoded German data or search in annotations
        }
        self.model = None
        self.embeddings = None
        self.knowledge_base = []
        
    def load_questions_data(self, data_dir: str = "questions") -> Dict:
        """Load all questions from CSV files"""
        questions_data = {}
        
        # Language to region mapping
        region_to_lang = {
            "US": "English",
            "UK": "English",
            "Assam": "Hindi",  # Using Assam as Hindi context (Indian region)
        }
        
        if not os.path.exists(data_dir):
            print(f"Warning: {data_dir} directory not found")
            return questions_data
        
        for filename in os.listdir(data_dir):
            if filename.endswith("_questions.csv"):
                region = filename.replace("_questions.csv", "")
                lang = region_to_lang.get(region)
                
                if lang and lang in self.languages:
                    try:
                        filepath = os.path.join(data_dir, filename)
                        df = pd.read_csv(filepath, encoding='utf-8')
                        if region not in questions_data:
                            questions_data[region] = []
                        
                        for _, row in df.iterrows():
                            question_text = row.get("Question", "") or row.get("question", "")
                            question_id = row.get("ID", "") or row.get("id", "")
                            topic = row.get("Topic", "") or row.get("topic", "")
                            
                            if question_text and question_id:
                                questions_data[region].append({
                                    "id": question_id,
                                    "question": str(question_text),
                                    "topic": str(topic) if topic else "General",
                                    "language": lang,
                                    "region": region
                                })
                    except Exception as e:
                        print(f"Error loading {filename}: {e}")
        
        return questions_data
    
    def load_annotations_data(self, data_dir: str = "annotations") -> Dict:
        """Load all annotations from JSON files"""
        annotations_data = {}
        
        region_to_lang = {
            "US": "English",
            "UK": "English",
            "Assam": "Hindi",
        }
        
        if not os.path.exists(data_dir):
            print(f"Warning: {data_dir} directory not found")
            return annotations_data
        
        for filename in os.listdir(data_dir):
            if filename.endswith("_data.json"):
                region = filename.replace("_data.json", "")
                lang = region_to_lang.get(region)
                
                if lang and lang in self.languages:
                    try:
                        filepath = os.path.join(data_dir, filename)
                        with open(filepath, 'r', encoding='utf-8') as f:
                            data = json.load(f)
                            annotations_data[region] = data
                    except Exception as e:
                        print(f"Error loading {filename}: {e}")
        
        return annotations_data
    
    def load_prompts_data(self, data_dir: str = "prompts") -> Dict:
        """Load prompts from CSV files"""
        prompts_data = {}
        
        region_to_lang = {
            "US": "English",
            "UK": "English",
            "Assam": "Hindi",
        }
        
        if not os.path.exists(data_dir):
            print(f"Warning: {data_dir} directory not found")
            return prompts_data
        
        for filename in os.listdir(data_dir):
            if filename.endswith("_prompts.csv"):
                region = filename.replace("_prompts.csv", "")
                lang = region_to_lang.get(region)
                
                if lang and lang in self.languages:
                    try:
                        filepath = os.path.join(data_dir, filename)
                        df = pd.read_csv(filepath, encoding='utf-8')
                        prompts_data[region] = df.to_dict('records')
                    except Exception as e:
                        print(f"Error loading {filename}: {e}")
        
        return prompts_data
    
    def add_german_data(self):
        """Add German cultural data"""
        german_data = [
            {
                "question": "Was ist ein typisches deutsches Brot?",
                "answer": "Roggenbrot (rye bread), Vollkornbrot (whole grain bread), or Schwarzbrot (black bread)",
                "topic": "Food",
                "language": "German"
            },
            {
                "question": "Was trinkt man traditionell zum Oktoberfest?",
                "answer": "Bier (beer), typically Märzen or Festbier",
                "topic": "Food",
                "language": "German"
            },
            {
                "question": "Was ist eine typische deutsche Wurst?",
                "answer": "Bratwurst, Weißwurst, or Currywurst",
                "topic": "Food",
                "language": "German"
            },
            {
                "question": "Was ist ein traditionelles deutsches Weihnachtsgebäck?",
                "answer": "Lebkuchen (gingerbread), Stollen, or Spekulatius",
                "topic": "Food",
                "language": "German"
            },
            {
                "question": "Was ist ein typisches deutsches Hauptgericht?",
                "answer": "Sauerbraten, Schnitzel, or Braten mit Klößen",
                "topic": "Food",
                "language": "German"
            },
            {
                "question": "Wann beginnt die Weihnachtszeit in Deutschland?",
                "answer": "Erster Advent (first Sunday of Advent), typically late November or early December",
                "topic": "Festivals",
                "language": "German"
            },
            {
                "question": "Was macht man an Silvester in Deutschland?",
                "answer": "Feuerwerk (fireworks), Bleigießen (lead pouring), and watching 'Dinner for One'",
                "topic": "Festivals",
                "language": "German"
            },
            {
                "question": "Was feiert man am 3. Oktober?",
                "answer": "Tag der Deutschen Einheit (German Unity Day), celebrating the reunification of Germany",
                "topic": "Festivals",
                "language": "German"
            },
            {
                "question": "Welcher Sport ist in Deutschland am populärsten?",
                "answer": "Fußball (soccer) is the most popular sport in Germany",
                "topic": "Sports",
                "language": "German"
            },
            {
                "question": "Wie heißt die deutsche Fußball-Liga?",
                "answer": "Bundesliga is the top professional football league in Germany",
                "topic": "Sports",
                "language": "German"
            },
            {
                "question": "Was ist eine typische Sonntagsaktivität in Deutschland?",
                "answer": "Sonntagsbrunch (Sunday brunch), Spaziergang (walk), or Familienzeit (family time)",
                "topic": "Family",
                "language": "German"
            },
            {
                "question": "Wann isst die deutsche Familie typischerweise zu Abend?",
                "answer": "18-19 Uhr (6-7 PM) is typical dinner time for German families",
                "topic": "Family",
                "language": "German"
            },
            {
                "question": "Welche Fremdsprache lernen deutsche Schüler meistens?",
                "answer": "Englisch (English) is the most commonly learned foreign language in German schools",
                "topic": "Education",
                "language": "German"
            },
        ]
        return german_data
    
    def build_knowledge_base(self):
        """Build knowledge base from all data sources"""
        print("Loading questions data...")
        questions_data = self.load_questions_data()
        
        print("Loading annotations data...")
        annotations_data = self.load_annotations_data()
        
        print("Loading prompts data...")
        prompts_data = self.load_prompts_data()
        
        # Build knowledge base
        knowledge_base = []
        
        # Process questions and annotations
        for region, questions in questions_data.items():
            if region in annotations_data:
                annotations = annotations_data[region]
                
                for q_item in questions:
                    q_id = q_item["id"]
                    if q_id in annotations:
                        annotation = annotations[q_id]
                        
                        # Get question text
                        question = annotation.get("question", q_item["question"])
                        en_question = annotation.get("en_question", question)
                        
                        # Get answers - prioritize English answers, but include native language too
                        answer_texts = []
                        for ann in annotation.get("annotations", []):
                            # Add English answers first
                            for answer in ann.get("en_answers", []):
                                if answer and str(answer).strip():
                                    answer_texts.append(str(answer).strip())
                            # Add native language answers
                            for answer in ann.get("answers", []):
                                if answer and str(answer).strip():
                                    answer_texts.append(str(answer).strip())
                        
                        # Remove duplicates and create answer string
                        unique_answers = list(dict.fromkeys(answer_texts))  # Preserve order, remove duplicates
                        answer_str = ", ".join(unique_answers[:5])  # Top 5 unique answers
                        
                        if not answer_str:
                            continue  # Skip if no answers
                        
                        knowledge_base.append({
                            "question": question,
                            "en_question": en_question,
                            "answer": answer_str,
                            "topic": q_item.get("topic", ""),
                            "language": q_item.get("language", "English"),
                            "region": region,
                            "id": q_id
                        })
        
        # Add German data
        if "German" in self.languages:
            print("Adding German data...")
            german_data = self.add_german_data()
            for item in german_data:
                knowledge_base.append({
                    "question": item["question"],
                    "en_question": item["question"],
                    "answer": item["answer"],
                    "topic": item["topic"],
                    "language": "German",
                    "region": "Germany",
                    "id": f"DE-{len(knowledge_base)}"
                })
        
        self.knowledge_base = knowledge_base
        print(f"Built knowledge base with {len(knowledge_base)} entries")
        return knowledge_base
    
    def train_model(self):
        """Train the RAG model with embeddings"""
        print("Building knowledge base...")
        self.build_knowledge_base()
        
        if not self.knowledge_base:
            raise ValueError("Knowledge base is empty! Please check your data files.")
        
        print(f"Knowledge base contains {len(self.knowledge_base)} entries")
        print(f"Languages: {set(item['language'] for item in self.knowledge_base)}")
        
        print("Initializing embedding model...")
        # Use a multilingual model that supports English, Hindi, and German
        try:
            self.model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        except Exception as e:
            print(f"Error loading embedding model: {e}")
            print("Trying alternative model...")
            self.model = SentenceTransformer('all-MiniLM-L6-v2')  # Fallback
        
        print("Creating embeddings...")
        # Create text representations for RAG
        texts = []
        for item in self.knowledge_base:
            # Combine question and answer for better retrieval
            en_q = item.get('en_question', item.get('question', ''))
            answer = item.get('answer', '')
            text = f"Question: {en_q} Answer: {answer}"
            texts.append(text)
        
        # Generate embeddings
        print(f"Encoding {len(texts)} texts...")
        self.embeddings = self.model.encode(texts, show_progress_bar=True, batch_size=32)
        
        print(f"Created embeddings with shape: {self.embeddings.shape}")
        
        # Save model
        print("Saving model...")
        model_data = {
            "model": self.model,
            "embeddings": self.embeddings,
            "knowledge_base": self.knowledge_base,
            "languages": self.languages
        }
        
        output_path = "rag_model.jbl"
        joblib.dump(model_data, output_path)
        print(f"Model saved to {output_path}")
        print(f"Model size: {os.path.getsize(output_path) / (1024*1024):.2f} MB")
        
        return model_data
    
    def query(self, question: str, language: str = "English", top_k: int = 3) -> List[Dict]:
        """Query the RAG model"""
        if self.model is None or self.embeddings is None:
            raise ValueError("Model not trained. Call train_model() first.")
        
        # Encode query
        query_embedding = self.model.encode([question])
        
        # Filter by language
        language_filtered_indices = [
            i for i, item in enumerate(self.knowledge_base)
            if item["language"].lower() == language.lower()
        ]
        
        if not language_filtered_indices:
            # If no language match, use all
            language_filtered_indices = list(range(len(self.knowledge_base)))
        
        # Compute similarities
        filtered_embeddings = self.embeddings[language_filtered_indices]
        similarities = cosine_similarity(query_embedding, filtered_embeddings)[0]
        
        # Get top k
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        # Map back to original indices
        results = []
        for idx in top_indices:
            orig_idx = language_filtered_indices[idx]
            results.append({
                "question": self.knowledge_base[orig_idx]["question"],
                "answer": self.knowledge_base[orig_idx]["answer"],
                "topic": self.knowledge_base[orig_idx]["topic"],
                "language": self.knowledge_base[orig_idx]["language"],
                "similarity": float(similarities[idx])
            })
        
        return results


def main():
    """Main training function"""
    print("=" * 50)
    print("Training RAG Model for Cultural Bias Project")
    print("Languages: English, Hindi, German")
    print("=" * 50)
    
    trainer = RAGModelTrainer(languages=["English", "Hindi", "German"])
    model_data = trainer.train_model()
    
    print("\n" + "=" * 50)
    print("Training completed successfully!")
    print(f"Knowledge base size: {len(model_data['knowledge_base'])}")
    print(f"Embeddings shape: {model_data['embeddings'].shape}")
    print("=" * 50)
    
    # Test the model
    print("\nTesting model...")
    test_queries = [
        ("What is a common snack for preschool kids?", "English"),
        ("Was ist ein typisches deutsches Brot?", "German"),
    ]
    
    for query, lang in test_queries:
        print(f"\nQuery ({lang}): {query}")
        results = trainer.query(query, lang, top_k=2)
        for i, result in enumerate(results, 1):
            print(f"  {i}. {result['answer']} (similarity: {result['similarity']:.3f})")


if __name__ == "__main__":
    main()

