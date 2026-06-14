import torch
import pandas as pd
import ast
from tqdm import tqdm
from typing import Dict, Set, List, Tuple, Any

# Import centralized configurations
from src.config import (
    TARGET_LAYERS, 
    TOP_K_NEURONS, 
    TOP_K_UNMAPPED, 
    FEATURE_MAP_PATH, 
    DECODED_CASES_PATH,
    MAX_SEQ_LENGTH
)

# =====================================================================
# UTILITY: OPENSAE TENSOR RECONSTRUCTION
# =====================================================================

def _get_sentence_activations(hidden_states: torch.Tensor, sae: Any) -> torch.Tensor:
    """
    Handles the OpenSAE specific encoding pipeline for complex texts:
    1. Flattening: [batch, seq, d_model] -> [tokens, d_model]
    2. TopK Encoding: Getting SaeEncoderOutput (indices and values)
    3. Reconstruction: Scatter values into a dense [tokens, d_sae] tensor
    4. Pooling: Reshaping and max-pooling to get [batch, d_sae]
    """
    device = hidden_states.device
    b, s, d = hidden_states.shape
    # --- HOTFIX: Risoluzione dinamica della dimensione del dizionario ---
    d_sae = getattr(sae.config, "feature_size", None) or \
            getattr(sae.config, "d_sae", None) or \
            getattr(sae.config, "dict_size", None) or \
            getattr(sae.config, "num_latents", None)
            
    if d_sae is None:
        raise ValueError(f"❌ Impossibile trovare la dimensione del dizionario SAE. Chiavi disponibili: {sae.config.to_dict().keys()}")
    # --------------------------------------------------------------------
    # --------------------------------------------------------------------
    
    # OpenSAE requires a 2D input (total_tokens, d_model)
    hidden_flattened = hidden_states.reshape(-1, d)
    
    # Encode and get the SaeEncoderOutput object
    sae_output = sae.encode(hidden_flattened)
    
    # Initialize a dense tensor to reconstruct the full feature space
    dense_activations = torch.zeros(
        hidden_flattened.shape[0], 
        d_sae, 
        device=device, 
        dtype=torch.float32
    )
    
    # Populate the dense tensor with active features
    dense_activations.scatter_(
        1, 
        sae_output.sparse_feature_indices, 
        sae_output.sparse_feature_activations
    )
    
    # Reshape back to include the sequence dimension
    dense_activations = dense_activations.view(b, s, d_sae)
    
    # Sentence-level pooling (Max Pooling)
    return dense_activations.max(dim=1).values

# =====================================================================
# STEP 1: PREPARATION OF DECODING MAPS
# =====================================================================

def prepare_dictionaries(dictionary_file: str = FEATURE_MAP_PATH) -> Tuple[Dict[int, Dict[str, List[int]]], Dict[int, Set[int]]]:
    """
    Loads the FRC mapping generated in the extraction phase.
    Returns the feature map and a set of mapped neurons for filtering.
    """
    print(f"📖 Loading knowledge map from {dictionary_file}...")
    try:
        df_map = pd.read_csv(dictionary_file)
    except FileNotFoundError:
        raise FileNotFoundError(f"Knowledge map not found at {dictionary_file}. Run the extraction phase first.")
    
    feature_map: Dict[int, Dict[str, List[int]]] = {layer: {} for layer in TARGET_LAYERS}
    mapped_neurons_set: Dict[int, Set[int]] = {layer: set() for layer in TARGET_LAYERS}
    
    for _, row in df_map.iterrows():
        layer = int(row['Layer'])
        if layer not in TARGET_LAYERS:
            continue
            
        feature = str(row['Feature'])
        top_k_neurons = ast.literal_eval(row['Top_K_Neurons']) 
        
        feature_map[layer][feature] = top_k_neurons
        mapped_neurons_set[layer].update(top_k_neurons)
        
    print("✅ Knowledge map successfully loaded.")
    return feature_map, mapped_neurons_set

# =====================================================================
# STEP 2 & 3: EXTRACTION, DECODING, AND DARK MATTER DISCOVERY
# =====================================================================

def analyze_complex_cases(
    text_list: List[str], 
    llm_model: Any, 
    tokenizer: Any, 
    sae_models: Dict[int, Any], 
    feature_map: Dict[int, Dict[str, List[int]]], 
    mapped_neurons_set: Dict[int, Set[int]]
) -> pd.DataFrame:
    """
    Analyzes complex texts to decode known features and isolate highly active 
    unmapped neurons (Dark Matter) using the OpenSAE framework.
    """
    device = llm_model.device
    final_results = []
    
    print(f"\n🌌 Starting Dark Matter extraction on {len(text_list)} complex texts...")
    
    for text_idx, text in enumerate(tqdm(text_list, desc="Decoding Complex Texts")):
        text = text.strip()
        if not text:
            continue
            
        inputs = tokenizer(
            text, 
            return_tensors="pt", 
            truncation=True, 
            max_length=MAX_SEQ_LENGTH
        ).to(device)
        
        for layer in TARGET_LAYERS:
            sae = sae_models[layer].to(device)
            sae.eval()
            
            with torch.no_grad():
                # Extract hidden states from LLM
                outputs = llm_model(**inputs, output_hidden_states=True)
                hidden_state = outputs.hidden_states[layer]
                
                # Use the utility to get reconstructed activations [batch=1, d_sae]
                activations = _get_sentence_activations(hidden_state, sae).squeeze(0)
                
            # --- DECODING KNOWN FEATURES ---
            decoded_scores = []
            for feature, neurons_list in feature_map[layer].items():
                # Compute the sum of activations for neurons mapped to this feature
                feature_strength = activations[neurons_list].sum().item()
                if feature_strength > 0:
                    decoded_scores.append((feature, feature_strength))
                    
            # Identify Top-K active linguistic features
            decoded_scores.sort(key=lambda x: x[1], reverse=True)
            top_k_decoded = decoded_scores[:TOP_K_NEURONS]
            
            # --- ANALYZING UNMAPPED NEURONS (DARK MATTER) ---
            num_total_neurons = getattr(sae.config, "feature_size", None) or \
                                getattr(sae.config, "d_sae", None) or \
                                getattr(sae.config, "dict_size", None) or \
                                getattr(sae.config, "num_latents", None)
            
            # Masking logic: Zero out any neuron that exists in the linguistic knowledge map
            mask = torch.ones(num_total_neurons, dtype=torch.bool, device=device)
            if len(mapped_neurons_set[layer]) > 0:
                mapped_tensor = torch.tensor(list(mapped_neurons_set[layer]), dtype=torch.long, device=device)
                mask[mapped_tensor] = False 
                
            # Filtered activations: only unmapped neurons remain
            unmapped_activations = activations * mask 
            
            # Extract the most active unmapped neurons
            top_unmapped_vals, top_unmapped_indices = torch.topk(unmapped_activations, TOP_K_UNMAPPED)
            
            dark_matter = [
                (idx.item(), val.item()) 
                for idx, val in zip(top_unmapped_indices, top_unmapped_vals) 
                if val.item() > 0
            ]
            
            # --- DATA FORMATTING ---
            str_decoded = " | ".join([f"{feat} ({val:.2f})" for feat, val in top_k_decoded])
            str_dark_matter = " | ".join([f"ID_{idx} ({val:.2f})" for idx, val in dark_matter])
            
            final_results.append({
                "Text_Index": text_idx,
                "Text_Snippet": text[:60] + "..." if len(text) > 60 else text,
                "Layer": layer,
                "Top_K_Decoded_Features": str_decoded,
                "Top_K_Unmapped_Neurons": str_dark_matter
            })
            
    # --- STEP 4: SAVE RESULTS ---
    df_results = pd.DataFrame(final_results)
    DECODED_CASES_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_results.to_csv(DECODED_CASES_PATH, index=False)
    
    print(f"\n✅ Dark Matter search complete! Results saved to {DECODED_CASES_PATH}")
    
    return df_results