import torch
import pandas as pd
from tqdm import tqdm
from typing import Dict, List, Any

# Import centralized configurations
from src.config import (
    TARGET_LAYERS, 
    TOP_K_NEURONS, 
    BATCH_SIZE_SAE_EXTRACT, 
    FEATURE_MAP_PATH
)

# =====================================================================
# UTILITY: OPENSAE TENSOR SURGERY
# =====================================================================

def _get_sentence_activations(hidden_states: torch.Tensor, sae: Any) -> torch.Tensor:
    """
    Handles the OpenSAE specific encoding pipeline:
    1. Flattening: [batch, seq, d_model] -> [tokens, d_model]
    2. TopK Encoding: Getting SaeEncoderOutput
    3. Reconstruction: Scatter TopK values into a dense [tokens, d_sae] tensor
    4. Pooling: Reshaping and max-pooling to get [batch, d_sae]
    """
    device = hidden_states.device
    b, s, d = hidden_states.shape
    # --- HOTFIX: Risoluzione dinamica della dimensione del dizionario ---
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
    
    # SaeEncoderOutput contains sparse_feature_indices and sparse_feature_activations
    sae_output = sae.encode(hidden_flattened)
    
    # Reconstruct dense tensor from sparse TopK
    dense_activations = torch.zeros(
        hidden_flattened.shape[0], 
        d_sae, 
        device=device, 
        dtype=torch.float32
    )
    
    # scatter_(dimension, index, source)
    dense_activations.scatter_(
        1, 
        sae_output.sparse_feature_indices, 
        sae_output.sparse_feature_activations
    )
    
    # Reshape back to [batch, sequence_length, d_sae]
    dense_activations = dense_activations.view(b, s, d_sae)
    
    # Sentence-level representation via Max Pooling over the sequence dimension
    return dense_activations.max(dim=1).values

# =====================================================================
# PHASE 1: THRESHOLD (THETA) CALCULATION
# =====================================================================

def calculate_thresholds(
    flat_corpus: List[str], 
    llm_model: Any, 
    tokenizer: Any, 
    sae_models: Dict[int, Any]
) -> Dict[int, torch.Tensor]:
    """
    Passes the corpus through the LLM and OpenSAE to calculate the median 
    activation (θ_k) for each neuron in the target layers.
    """
    device = llm_model.device
    computed_thetas: Dict[int, torch.Tensor] = {}
    
    for layer in TARGET_LAYERS:
        print(f"\n--- Phase 1: Calculating Thresholds for Layer {layer} ---")
        sae = sae_models[layer].to(device)
        sae.eval()
        
        all_sentence_activations = []
        
        for i in tqdm(range(0, len(flat_corpus), BATCH_SIZE_SAE_EXTRACT), desc=f"Processing L{layer}"):
            batch_texts = flat_corpus[i : i + BATCH_SIZE_SAE_EXTRACT]
            inputs = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True).to(device)
            
            with torch.no_grad():
                outputs = llm_model(**inputs, output_hidden_states=True)
                hidden_states = outputs.hidden_states[layer] 
                
                # Apply the OpenSAE reconstruction and pooling logic
                pooled_acts = _get_sentence_activations(hidden_states, sae)
                
                # Move to CPU immediately to save VRAM on the RTX Ada
                all_sentence_activations.append(pooled_acts.cpu())
                
        # Concatenate and compute median
        layer_activations_matrix = torch.cat(all_sentence_activations, dim=0)
        print(f"Computing medians for {layer_activations_matrix.shape[1]} neurons...")
        theta_k = layer_activations_matrix.median(dim=0).values
        
        computed_thetas[layer] = theta_k
        
    return computed_thetas

# =====================================================================
# PHASE 2: CAUSAL MAPPING AND FRC CALCULATION
# =====================================================================

def map_features_and_calculate_frc(
    dataset_features: Dict[str, List[Dict[str, str]]], 
    llm_model: Any, 
    tokenizer: Any, 
    sae_models: Dict[int, Any], 
    theta_dict: Dict[int, torch.Tensor]
) -> pd.DataFrame:
    """
    Calculates PS, PN, and FRC using counterfactual pairs and OpenSAE activations.
    """
    device = llm_model.device
    final_results = []

    for layer in TARGET_LAYERS:
        print(f"\n--- Phase 2: Mapping Features for Layer {layer} ---")
        sae = sae_models[layer].to(device)
        sae.eval()
        
        theta_layer = theta_dict[layer].to(device) 
        
        # --- HOTFIX: Risoluzione dinamica coerente ---
        num_neurons = getattr(sae.config, "feature_size", None) or \
                      getattr(sae.config, "d_sae", None) or \
                      getattr(sae.config, "dict_size", None) or \
                      getattr(sae.config, "num_latents", None) 
        

        for feature_name, pairs in dataset_features.items():
            num_pairs = len(pairs)
            if num_pairs == 0: continue
                
            count_z0_off = torch.zeros(num_neurons, device=device)
            count_z1_on = torch.zeros(num_neurons, device=device)
            count_suff_nec = torch.zeros(num_neurons, device=device)
            sum_max_act = torch.zeros(num_neurons, device=device)

            for pair in tqdm(pairs, desc=f"Feature: {feature_name}", leave=False):
                # 1. Extraction for s+ and s-
                with torch.no_grad():
                    # Process s_plus
                    in_p = tokenizer(pair["s_plus"], return_tensors="pt", truncation=True).to(device)
                    hid_p = llm_model(**in_p, output_hidden_states=True).hidden_states[layer]
                    act_plus = _get_sentence_activations(hid_p, sae).squeeze(0)

                    # Process s_minus
                    in_m = tokenizer(pair["s_minus"], return_tensors="pt", truncation=True).to(device)
                    hid_m = llm_model(**in_m, output_hidden_states=True).hidden_states[layer]
                    act_minus = _get_sentence_activations(hid_m, sae).squeeze(0)

                # 2. Binarization and vectorized counters
                z1 = (act_plus >= theta_layer).int()
                z0 = (act_minus >= theta_layer).int()

                count_z0_off += (z0 == 0).int()
                count_z1_on += (z1 == 1).int()
                count_suff_nec += ((z0 == 0) & (z1 == 1)).int()
                sum_max_act += act_plus

            # 3. FRC Logic (Vectorized)
            ps = count_suff_nec / (count_z0_off + 1e-9)
            pn = count_suff_nec / (count_z1_on + 1e-9)
            
            frc = torch.zeros_like(ps)
            valid = (ps + pn) > 0
            frc[valid] = (2 * ps[valid] * pn[valid]) / (ps[valid] + pn[valid])

            # 4. Top-K extraction
            top_frc_values, top_indices = torch.topk(frc, TOP_K_NEURONS)

            final_results.append({
                "Feature": feature_name,
                "Layer": layer,
                "Top_K_Neurons": top_indices.cpu().numpy().tolist(),
                "FRC_Scores": [round(v, 4) for v in top_frc_values.cpu().numpy().tolist()],
                "Avg_Max_Activation": [round(v, 4) for v in (sum_max_act[top_indices]/num_pairs).cpu().numpy().tolist()]
            })

    df = pd.DataFrame(final_results)
    FEATURE_MAP_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(FEATURE_MAP_PATH, index=False)
    print(f"✅ FRC mapping saved to {FEATURE_MAP_PATH}")
    return df