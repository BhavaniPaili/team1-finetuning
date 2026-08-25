import json
import os
import subprocess
from pathlib import Path
from create_dummy_data import prepare_datasets

PROFILER_OUTPUT = Path(__file__).parent / "profiler_results.json"

def run_subprocess(command):
    """Runs a shell command and streams the output."""
    process = subprocess.Popen(command, shell=True)
    process.communicate()
    if process.returncode != 0:
        print(f"❌ Command failed: {command}")
        return False
    return True

def main():
    print("🚀 Starting Gemma RunPod Finetuning & Research Pipeline 🚀")
    
    # 1. Setup Data
    print("\n[STEP 1] Preparing Dataset from final_dataset.json...")
    prepare_datasets()
    
    # 2. Run Profiler (or skip if already done)
    if os.path.exists(PROFILER_OUTPUT):
        print(f"\n[STEP 2] Profiler results found at {PROFILER_OUTPUT}! Skipping profiling to save time...")
    else:
        print("\n[STEP 2] Running Layer Profiler (Two-Pass: Activations & Gradients)...")
        if not run_subprocess(f'python "{Path(__file__).parent / "layer_profiler.py"}"'): return
    
    # Read Profiler Results to get the targeted layers
    if not os.path.exists(PROFILER_OUTPUT):
        print("❌ Profiler failed to generate results. Exiting.")
        return
        
    with open(PROFILER_OUTPUT, 'r') as f:
        profiler_data = json.load(f)
        
    profiled_layers = profiler_data.get("recommended_layers", [])
    
    # Fail if profiler returned nothing OR if it didn't return exactly 4 layers
    if not profiled_layers or len(profiled_layers) != 4:
        print(f"❌ Error: The profiler did not select exactly 4 layers! It found {len(profiled_layers)} layers instead. Exiting pipeline to prevent secret layer training.")
        return
        
    print(f"🎯 Profiler Selected Layers: {profiled_layers}")
    
    # 3. Fine-Tuning
    exp_name = "exp10_4layers_512"
    exp_path = str(Path(__file__).parent / "models" / exp_name)
    
    if os.path.exists(exp_path) and os.path.exists(os.path.join(exp_path, "model.safetensors")):
        print(f"\n[STEP 3] Fine-Tuned model already exists at {exp_path}! Skipping training...")
        active_model_path = exp_path
    else:
        print("\n[STEP 3] Process Supervised FT on Profiled Layers")
        layers_str = " ".join(map(str, profiled_layers))
        ft_script = str(Path(__file__).parent / "finetune_partial.py")
        if not run_subprocess(f'python "{ft_script}" --layers {layers_str} --name {exp_name}'): return
        active_model_path = exp_path
        print(f"\n✅ TRAINING COMPLETE. Model saved to {active_model_path}")
    
    # -------------------------------------------------------------------------
    # 4. EVALUATION PHASE (Load, Test, Destroy pattern via subprocesses)
    # -------------------------------------------------------------------------
    print("\n[STEP 4] Beginning Evaluation Phase (Strict Memory Management)")
    
    eval_script = str(Path(__file__).parent / "evaluate_model.py")
    results_dir = Path(__file__).parent / "results"
    
    # Evaluate Base Model (SKIPPED)
    print(f"\n---> Skipping Base Model evaluation from now onwards to save time and API credits...")
    # base_model = "google/gemma-4-12B-it"
    # base_summary_path = results_dir / "base_model_summary.json"
    # if base_summary_path.exists():
    #     print(f"\n---> Base Model evaluation already completed! Skipping to next...")
    # else:
    #     print(f"\n---> Evaluating Base Model ({base_model})...")
    #     base_cmd = f"python \"{eval_script}\" --model_path \"{base_model}\" --output_prefix \"base_model\""
    #     if not run_subprocess(base_cmd): return
    
    # Evaluate Fine-Tuned Model
    ft_summary_path = results_dir / "finetuned_summary.json"
    
    if ft_summary_path.exists():
        print(f"\n---> Fine-Tuned Model evaluation already completed (found {ft_summary_path})! Skipping...")
    else:
        print(f"\n---> Evaluating Fine-Tuned Model ({active_model_path})...")
        ft_cmd = f"python \"{eval_script}\" --model_path \"{active_model_path}\" --output_prefix \"finetuned\""
        if not run_subprocess(ft_cmd): return
    
    print("\n🎉 ENTIRE PIPELINE COMPLETED SUCCESSFULLY 🎉")

if __name__ == "__main__":
    main()
