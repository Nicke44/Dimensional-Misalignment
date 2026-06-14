import os
import sys
import gc
import torch
from pathlib import Path
from dotenv import load_dotenv
from huggingface_hub import login, snapshot_download, logging as hf_logging

# =====================================================================
# SYSTEM FIXES
# =====================================================================
os.environ["SETUPTOOLS_SCM_PRETEND_VERSION"] = "0.1.0"
hf_logging.set_verbosity_info()

# =====================================================================
# MODULE IMPORTS (Importiamo i moduli interi per poterli patchare a runtime)
# =====================================================================
import src.config
import src.sae_extraction
import src.dark_matter
from src.config import (
    LLM_MODEL_ID, LLM_DTYPE, DEVICE, TARGET_LAYERS,
    FEATURE_MAP_PATH, COMPLEX_TEXTS_PATH, DECODED_CASES_PATH
)
from src.data_utils import load_lingualens_corpus, extract_flat_corpus_from_grouped, load_complex_texts

# =====================================================================
# OPENSAE HOTFIX & IMPORT
# =====================================================================
try:
    from opensae import OpenSae
    if not hasattr(OpenSae, "all_tied_weights_keys"):
        OpenSae.all_tied_weights_keys = property(lambda self: {})
except Exception as e:
    print(f"❌ FAILED TO IMPORT OPENSAE: {str(e)}")
    sys.exit(1)

# =====================================================================
# SETUP & AUTHENTICATION
# =====================================================================
def setup_environment():
    load_dotenv()
    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        print("❌ CRITICAL ERROR: HF_TOKEN not found in .env file.")
        sys.exit(1)
    
    print("🔐 Authenticating with Hugging Face Hub...")
    login(token=hf_token)

# =====================================================================
# LLM LOADING
# =====================================================================
def load_llama_pipeline():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"\n🧠 Initializing {LLM_MODEL_ID} on {DEVICE} (bfloat16)...")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_ID)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            
        llm = AutoModelForCausalLM.from_pretrained(
            LLM_MODEL_ID,
            torch_dtype=LLM_DTYPE,
            device_map=DEVICE
        )
        llm.eval()
        print("✅ Generative model loaded.")
        return llm, tokenizer
    except Exception as e:
        print(f"❌ FAILED TO LOAD LLM: {str(e)}")
        sys.exit(1)

# =====================================================================
# SINGLE SAE LOADING (Direct to VRAM)
# =====================================================================
def load_single_sae(layer: int, device: str):
    """
    Scarica e carica un SINGOLO modello OpenSAE direttamente nella VRAM.
    """
    repo_id = f"THU-KEG/OpenSAE-LLaMA-3.1-Layer_{layer:02d}"
    local_ckpt_path = Path(f"models/sae_checkpoints/layer_{layer}")
    
    print(f"   -> Repository: {repo_id}")
    
    try:
        if not (local_ckpt_path.exists() and any(local_ckpt_path.iterdir())):
            print(f"   📥 Downloading checkpoint from HF...")
            snapshot_download(repo_id=repo_id, local_dir=str(local_ckpt_path), local_dir_use_symlinks=False)

        print(f"   🏗️ Building OpenSae architecture...")
        sae = OpenSae.from_pretrained(str(local_ckpt_path), torch_dtype=torch.bfloat16)
        
        # Carica direttamente in VRAM
        sae = sae.to(device)
        sae.eval()
        print(f"   ✅ Layer {layer} SAE loaded directly into VRAM.")
        return sae
        
    except Exception as e:
        print(f"   ❌ ERROR AT LAYER {layer}: {type(e).__name__}")
        print(f"      Details: {str(e)}")
        raise 

# =====================================================================
# MAIN EXECUTION FLOW (Sequential Processing)
# =====================================================================
def main():
    print("🚀 Initializing LinguaLens XAI Pipeline (Sequential Layer Mode)")
    setup_environment()
    
    llm, tokenizer = load_llama_pipeline()
    
    # Pre-caricamento dei dataset (lo facciamo una volta sola per efficienza)
    grouped_corpus = load_lingualens_corpus()
    flat_corpus = extract_flat_corpus_from_grouped(grouped_corpus)
    complex_texts = load_complex_texts(COMPLEX_TEXTS_PATH)
    
    print(f"\n📊 Corpus Size: {len(flat_corpus)} sentences.")
    if not complex_texts:
        print("⚠️ WARNING: No texts found in complex_texts.txt. Phase 3 will be skipped.")

    # =================================================================
    # THE SEQUENTIAL ORCHESTRATOR
    # =================================================================
    for layer in TARGET_LAYERS:
        print("\n" + "━"*60)
        print(f"🎯 STARTING END-TO-END PROCESSING FOR LAYER {layer}")
        print("━"*60)
        
        # 1. Isolamento Architetturale: Forziamo i moduli a vedere solo il layer corrente
        src.sae_extraction.TARGET_LAYERS = [layer]
        src.dark_matter.TARGET_LAYERS = [layer]
        
        # 2. Generazione percorsi di output specifici per il layer
        layer_feature_map_path = FEATURE_MAP_PATH.parent / f"{FEATURE_MAP_PATH.stem}_L{layer}{FEATURE_MAP_PATH.suffix}"
        layer_decoded_cases_path = DECODED_CASES_PATH.parent / f"{DECODED_CASES_PATH.stem}_L{layer}{DECODED_CASES_PATH.suffix}"
        
        # Iniezione dei path specifici nei sottomoduli
        src.sae_extraction.FEATURE_MAP_PATH = layer_feature_map_path
        src.dark_matter.FEATURE_MAP_PATH = layer_feature_map_path
        src.dark_matter.DECODED_CASES_PATH = layer_decoded_cases_path
        
        # 3. Caricamento del singolo SAE in VRAM
        sae = load_single_sae(layer, DEVICE)
        sae_dict = {layer: sae} # Struttura a dizionario per mantenere la compatibilità con le tue funzioni

        # --- PHASE 1 & 2: Causal Mapping ---
        if not layer_feature_map_path.exists():
            print(f"\n🔍 PHASE 1 & 2: Linguistic Map Extraction (Layer {layer})")
            theta_dict = src.sae_extraction.calculate_thresholds(flat_corpus, llm, tokenizer, sae_dict)
            src.sae_extraction.map_features_and_calculate_frc(grouped_corpus, llm, tokenizer, sae_dict, theta_dict)
        else:
            print(f"\n⏭️ Map Cache found for Layer {layer}: {layer_feature_map_path.name}")

        # --- PHASE 3: Dark Matter Discovery ---
        if complex_texts and layer_feature_map_path.exists():
            print(f"\n🌌 PHASE 3: Dark Matter Search (Layer {layer})")
            feature_map, mapped_neurons_set = src.dark_matter.prepare_dictionaries(layer_feature_map_path)
            src.dark_matter.analyze_complex_cases(complex_texts, llm, tokenizer, sae_dict, feature_map, mapped_neurons_set)

        # --- 4. THE PURGE (VRAM Cleanup) ---
        print(f"\n🧹 Purging Layer {layer} from VRAM...")
        # Rimuovi i riferimenti espliciti
        del sae
        del sae_dict
        if 'theta_dict' in locals():
            del theta_dict
            
        # Forza la garbage collection di Python per eliminare i riferimenti orfani
        gc.collect()
        
        # Svuota il blocco "reserved but unallocated" di PyTorch
        torch.cuda.empty_cache()
        
        if torch.cuda.is_available():
            mem_free = torch.cuda.mem_get_info()[0] / 1024**3
            print(f"   ✅ VRAM Recovered. Currently Free: {mem_free:.2f} GB")

    print("\n🎉 Pipeline execution completed successfully for all layers.")

if __name__ == "__main__":
    main()