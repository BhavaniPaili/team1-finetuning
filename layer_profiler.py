import os
import json
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

# ==============================================================================
# CONFIGURATION
# ==============================================================================
MODEL_ID = "google/gemma-4-12B-it"
MAX_SAMPLES = 180

DATA_FILE = Path(__file__).parent / "data" / "custom_profiler.json"
OUTPUT_FILE = Path(__file__).parent / "profiler_results.json"

def load_data(file_path, num_samples):
    samples = []
    if not os.path.exists(file_path):
        print(f"Dataset not found at {file_path}. Please create it first.")
        return samples
        
    with open(file_path, 'r', encoding='utf-8') as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError:
            f.seek(0)
            data = []
            for line in f:
                line = line.strip()
                if line:
                    if line.endswith(','): line = line[:-1]
                    try:
                        data.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        
    # Limit to num_samples
    samples = data[:num_samples]
    return samples

def profile_layers():
    print(f"Loading Model: {MODEL_ID}")
    
    # Check if GPU is available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load Tokenizer and Model
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    # We must load the model normally (not quantized) to compute gradients accurately
    if device == "cuda":
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, 
            device_map="auto",
            torch_dtype=torch.bfloat16
        )
        # CRITICAL FIX for VRAM: Enable Gradient Checkpointing!
        # This prevents the backward pass from exploding memory by recomputing activations
        model.gradient_checkpointing_enable()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, 
            torch_dtype=torch.float32
        )
    
    # Dictionary to store layer metrics
    layer_metrics = {}
    
    # --------------------------------------------------------------------------
    # 1. SETUP HOOKS TO CAPTURE ACTIVATIONS
    # --------------------------------------------------------------------------
    activations = {}
    
    def get_activation_hook(name):
        def hook(module, input, output):
            hidden_states = output[0] if isinstance(output, tuple) else output
            
            # Verify tensor shape (batch_size, sequence_length, hidden_size)
            if len(hidden_states.shape) != 3:
                return
                
            variance = hidden_states.float().var().item()
            
            if name not in activations:
                activations[name] = []
            activations[name].append(variance)
        return hook

    # Find the layers
    layers = None
    if hasattr(model, 'language_model') and hasattr(model.language_model, 'layers'):
        layers = model.language_model.layers
    elif hasattr(model, 'model') and hasattr(model.model, 'layers'):
        layers = model.model.layers
    elif hasattr(model, 'transformer') and hasattr(model.transformer, 'h'):
        layers = model.transformer.h
    else:
        # Generic fallback: find the largest ModuleList
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.ModuleList) and len(module) > 10:
                layers = module
                print(f"Auto-detected layers at: {name}")
                break
                
    if layers is None:
        print("Could not automatically find the transformer layers. Profiler needs adjustment for this specific architecture.")
        return

    num_layers = len(layers)
    print(f"Detected {num_layers} layers in the model architecture.")

    # Attach forward hooks to all decoder layers for Pass 1
    hooks = []
    for i, layer in enumerate(layers):
        layer_name = f"layer_{i}"
        hooks.append(layer.register_forward_hook(get_activation_hook(layer_name)))
        
        layer_metrics[layer_name] = {
            "layer_index": i,
            "avg_activation_variance": 0.0,
            "avg_gradient_norm": 0.0,
            "combined_score": 0.0
        }

    # --------------------------------------------------------------------------
    # 2. PASS 1: ACTIVATION VARIANCE (No Gradients)
    # --------------------------------------------------------------------------
    samples = load_data(DATA_FILE, MAX_SAMPLES)
    if not samples:
        return
        
    print(f"Pass 1: Profiling Activations on {len(samples)} reasoning samples...")
    model.eval()
    
    with torch.no_grad():
        for sample in tqdm(samples):
            prompt = f"Question: {sample['question']}\nReasoning:"
            target = f"{sample['reasoning']}\nAnswer: {sample['final_answer']}"
            full_text = prompt + " " + target
            
            inputs = tokenizer(full_text, return_tensors="pt", truncation=True, max_length=512).to(device)
            outputs = model(**inputs)

    # Clean up hooks so they don't run during Pass 2
    for h in hooks:
        h.remove()

    # Calculate average variance
    for i in range(num_layers):
        layer_name = f"layer_{i}"
        if layer_name in activations and activations[layer_name]:
            layer_metrics[layer_name]["avg_activation_variance"] = sum(activations[layer_name]) / len(activations[layer_name])
            
    # Flush GPU memory before starting Pass 2
    if device == "cuda":
        torch.cuda.empty_cache()

    # --------------------------------------------------------------------------
    # --------------------------------------------------------------------------
    # 3. PASS 2: GRADIENT NORM (Chunked for Memory Safety)
    # --------------------------------------------------------------------------
    print(f"Pass 2: Profiling Gradients on {len(samples)} reasoning samples...")
    model.train()
    
    # Freeze the entire model first to save memory
    for param in model.parameters():
        param.requires_grad = False
        
    # We will chunk the layers into groups of 12 (4 passes total)
    # This prevents PyTorch from allocating 24GB of gradients simultaneously
    chunk_size = 12
    for chunk_start in range(0, num_layers, chunk_size):
        chunk_end = min(chunk_start + chunk_size, num_layers)
        print(f"\n---> Profiling Gradients for Layers {chunk_start} to {chunk_end-1}...")
        
        # Unfreeze ONLY this chunk
        for i in range(chunk_start, chunk_end):
            for param in layers[i].parameters():
                param.requires_grad = True
                
        for sample in tqdm(samples):
            prompt = f"Question: {sample['question']}\nReasoning:"
            target = f"{sample['reasoning']}\nAnswer: {sample['final_answer']}"
            full_text = prompt + " " + target
            
            inputs = tokenizer(full_text, return_tensors="pt", truncation=True, max_length=512).to(device)
            inputs["labels"] = inputs["input_ids"].clone()
            
            model.zero_grad()
            outputs = model(**inputs)
            loss = outputs.loss
            loss.backward()
            
            # Record Gradient Norms ONLY for this chunk
            for i in range(chunk_start, chunk_end):
                layer_name = f"layer_{i}"
                grad_norm = 0.0
                for param in layers[i].parameters():
                    if param.grad is not None:
                        grad_norm += param.grad.data.norm(2).item() ** 2
                grad_norm = grad_norm ** 0.5
                layer_metrics[layer_name]["avg_gradient_norm"] += grad_norm
                
        # Re-freeze this chunk and destroy the gradients to free VRAM for the next chunk!
        for i in range(chunk_start, chunk_end):
            for param in layers[i].parameters():
                param.requires_grad = False
                param.grad = None
        
        if device == "cuda":
            torch.cuda.empty_cache()

    for i in range(num_layers):
        layer_name = f"layer_{i}"
        layer_metrics[layer_name]["avg_gradient_norm"] /= len(samples)

    # --------------------------------------------------------------------------
    # 4. NORMALIZE & COMBINE
    # --------------------------------------------------------------------------
    max_act = max(m["avg_activation_variance"] for m in layer_metrics.values())
    max_grad = max(m["avg_gradient_norm"] for m in layer_metrics.values())
    
    for m in layer_metrics.values():
        norm_act = m["avg_activation_variance"] / max_act if max_act > 0 else 0
        norm_grad = m["avg_gradient_norm"] / max_grad if max_grad > 0 else 0
        m["combined_score"] = norm_act + norm_grad

    # Sort ALL 48 layers by Combined Score (Most important on the left, least on the right)
    sorted_by_combined = sorted(layer_metrics.values(), key=lambda x: x['combined_score'], reverse=True)
    all_48_layers_by_importance = [x['layer_index'] for x in sorted_by_combined]
    
    # Select exactly the first 4 layers from the left
    top_4_layers = all_48_layers_by_importance[:4]
    
    # We must sort these numerically so PEFT doesn't crash during training
    recommended_layers = sorted(top_4_layers)

    print("\n" + "="*80)
    print("📊 PROFILER RESULTS: ALL 48 LAYERS RANKED BY IMPORTANCE (Left to Right) 📊")
    print("="*80)
    print(f"[{', '.join(map(str, all_48_layers_by_importance))}]")
    print("="*80)
    print(f"🔥 EXACT TOP 4 LAYERS SELECTED FOR FINE-TUNING: {recommended_layers} 🔥")
    print("="*80)
    
    # Save results
    final_output = {
        "model_id": MODEL_ID,
        "total_layers": num_layers,
        "recommended_layers": recommended_layers,
        "top_activation_layers": [],
        "top_gradient_layers": [],
        "raw_metrics": layer_metrics
    }
    
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(final_output, f, indent=4)
        
    print(f"\n✅ Detailed metrics saved to {OUTPUT_FILE}")
    
    print("🧹 Cleaning up GPU memory after profiling...")
    del model
    del tokenizer
    import gc
    gc.collect()
    torch.cuda.empty_cache()

if __name__ == "__main__":
    profile_layers()
