import os
from datasets import load_dataset
from typing import Dict, List, Any

# Import the centralized paths from our configuration file
from src.config import COMPLEX_TEXTS_PATH

# =====================================================================
# DATASET LOADING UTILITIES
# =====================================================================

def load_lingualens_corpus(dataset_name: str = "THU-KEG/LinguaLens-Data") -> Dict[str, List[Dict[str, str]]]:
    """
    Loads the LinguaLens counterfactual dataset from Hugging Face.
    Filters for the English language and groups the sentences into 
    minimal pairs (factual vs counterfactual) categorized by linguistic feature.
    
    Returns:
        dict: A dictionary where keys are linguistic feature names and values are lists of pairs.
              Example: 
              {
                  "past_tense": [{"s_plus": "He walked", "s_minus": "He walks"}, ...],
                  "passive_voice": [{"s_plus": "The ball was hit", "s_minus": "He hit the ball"}, ...]
              }
    """
    print(f"📥 Loading minimal pairs dataset: {dataset_name}...")
    try:
        # Adjust 'split' based on the actual Hugging Face repository structure
        dataset = load_dataset(dataset_name, split="train")
    except Exception as e:
        print(f"❌ Error loading dataset from Hugging Face: {e}")
        return {}
        
    grouped_features: Dict[str, List[Dict[str, str]]] = {}
    total_pairs = 0
    
    for record in dataset:
        # Ensure we are strictly processing English texts as defined in the thesis constraints
        if record.get("language", "English") == "English":
            # Extract the linguistic feature category (e.g., "past_tense", "passive_voice")
            feature_name = record.get("feature", "unknown_feature")
            
            if feature_name not in grouped_features:
                grouped_features[feature_name] = []
                
            # Extract factual (s_plus) and counterfactual (s_minus) sentences
            grouped_features[feature_name].append({
                "s_plus": record.get("sentence1", ""),
                "s_minus": record.get("sentence2", "")
            })
            total_pairs += 1
            
    print(f"✅ Successfully loaded {total_pairs} minimal pairs across {len(grouped_features)} linguistic features.")
    return grouped_features


def load_complex_texts(file_path: os.PathLike = COMPLEX_TEXTS_PATH) -> List[str]:
    """
    Loads the Out-of-Distribution (OOD) complex texts for the Dark Matter discovery phase.
    
    Args:
        file_path (os.PathLike): The absolute path to the text file containing the test corpus.
        
    Returns:
        list: A list of strings, where each string is a complex sentence or paragraph.
    """
    print(f"📥 Loading complex texts from: {file_path}...")
    texts: List[str] = []
    
    if not os.path.exists(file_path):
        print(f"⚠️ Warning: Complex texts file not found at {file_path}.")
        print("Please ensure you have placed your test corpus in the data directory.")
        return texts
        
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                stripped_line = line.strip()
                # Ignore empty lines to prevent unnecessary forward passes in the neural network
                if stripped_line:
                    texts.append(stripped_line)
                    
        print(f"✅ Successfully loaded {len(texts)} complex texts.")
    except Exception as e:
        print(f"❌ Error reading the complex texts file: {e}")
        
    return texts

# =====================================================================
# INTERNAL HELPER FUNCTIONS (If needed for future preprocessing)
# =====================================================================

def extract_flat_corpus_from_grouped(grouped_features: Dict[str, List[Dict[str, str]]]) -> List[str]:
    """
    Utility to flatten the grouped dictionary back into a simple list of sentences.
    This is specifically required by Phase 1 to calculate the overall median (θ_k).
    """
    flat_corpus = []
    for pairs in grouped_features.values():
        for pair in pairs:
            flat_corpus.append(pair["s_plus"])
            flat_corpus.append(pair["s_minus"])
    return flat_corpus