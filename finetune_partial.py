import os
import json
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, EarlyStoppingCallback
from datasets import Dataset

MODEL_ID = "google/gemma-4-12B-it"
DATA_FILE = Path(__file__).parent / "data" / "train_dataset.jsonl"
VAL_DATA_FILE = Path(__file__).parent / "data" / "val_dataset.jsonl"

def load_datasets():
    """Loads train and val datasets and formats them for Process Supervised Fine-Tuning."""
    if not os.path.exists(DATA_FILE) or not os.path.exists(VAL_DATA_FILE):
        raise FileNotFoundError(f"Missing train or val dataset files. Run create_dummy_data.py first.")
        
    def process_file(file_path):
        texts = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                sample = json.loads(line)
                # PSFT Format: Force model to learn the step-by-step <think> process
                text = f"Question: {sample['question']}\nReasoning: {sample['reasoning']}\nAnswer: {sample['final_answer']}"
                texts.append({"text": text})
        return Dataset.from_list(texts)
            
    return process_file(DATA_FILE), process_file(VAL_DATA_FILE)

def finetune_model(target_layers, experiment_name):
    """
    Performs Partial Layer SFT. 
    Freezes 100% of the model EXCEPT the specifically targeted layers.
    """
    output_dir = Path(__file__).parent / "models" / experiment_name
    print(f"\n🚀 Starting Experiment: {experiment_name}")
    print(f"🎯 Target Layers to Unfreeze: {target_layers}")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print("Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="auto",
        torch_dtype=torch.bfloat16
    )
    
    # Enable gradient checkpointing for large models to save VRAM
    model.gradient_checkpointing_enable()
    # 2. PARTIAL LAYER FREEZING (The Optimization Strategy)
    # Step A: Freeze everything first
    for param in model.parameters():
        param.requires_grad = False
        
    # Step B: Unfreeze only the targeted layers
    unfrozen_count = 0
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
                print(f"Auto-detected layers for unfreezing at: {name}")
                break
                
    if layers is not None:
        for idx in target_layers:
            if idx < len(layers):
                for param in layers[idx].parameters():
                    param.requires_grad = True
                unfrozen_count += 1
    
    # We do NOT unfreeze the LM head. It contains 1 Billion parameters (vocab 256k) 
    # and unfreezing it causes instant OOM errors. It is not needed for reasoning logic anyway!
    print(f"🔓 Successfully unfroze {unfrozen_count} specified layers.")

    # 3. Tokenize Dataset
    train_dataset, val_dataset = load_datasets()
    
    # Filter out truncated examples based on token length analysis
    analysis_file = Path(__file__).parent / "token_length_analysis.json"
    if analysis_file.exists():
        with open(analysis_file, "r") as f:
            analysis_data = json.load(f)
        bad_indices = set([ex["index"] for ex in analysis_data.get("truncated_examples", [])])
        if bad_indices:
            print(f"🗑️ Filtering out {len(bad_indices)} truncated examples to prevent hallucination loops...")
            train_dataset = train_dataset.filter(lambda x, idx: idx not in bad_indices, with_indices=True)
            print(f"✅ Training dataset size reduced to {len(train_dataset)} perfectly formatted examples.")

    def tokenize_function(examples):
        tokens = tokenizer(examples["text"], padding="max_length", truncation=True, max_length=512)
        # Ensure padding tokens are ignored during loss calculation (-100)
        labels = []
        for label in tokens["input_ids"]:
            labels.append([l if l != tokenizer.pad_token_id else -100 for l in label])
        tokens["labels"] = labels
        return tokens
        
    tokenized_train = train_dataset.map(tokenize_function, batched=True)
    tokenized_val = val_dataset.map(tokenize_function, batched=True)

    # 4. Configure Trainer (Low LR, Few Epochs to prevent Catastrophic Forgetting)
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=4,              
        per_device_train_batch_size=1,   # LOWER BATCH SIZE to 1 for memory
        gradient_accumulation_steps=2,   # Accumulate to simulate batch size 2
        learning_rate=2e-5,              
        logging_steps=10,
        eval_strategy="epoch",           # Evaluates once per epoch instead of every 10 steps!
        save_strategy="epoch",           # Saves once per epoch
        save_total_limit=1,              # CRITICAL FIX: Only keep the 1 best checkpoint to save 100GB+ disk space!
        load_best_model_at_end=True,     # Early stopping requirement
        metric_for_best_model="eval_loss", # Guarantee it uses Validation Loss!
        report_to="none",                # CRITICAL FIX: Disable TensorBoard to prevent RunPod network drive crashes!
        optim="paged_adamw_8bit",        # CRITICAL FIX: 8-bit optimizer reduces memory by 75%
        bf16=True if device == "cuda" else False # Use bf16 to match model dtype and prevent GradScaler crashes
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)] # Stops if val loss doesn't improve for 2 checks
    )
    
    # 5. Train
    print("⏳ Beginning Partial Layer Fine-Tuning...")
    trainer.train()
    
    # 6. Save final model
    print(f"✅ Saving fine-tuned model to {output_dir}")
    model.save_pretrained(output_dir, safe_serialization=False)
    tokenizer.save_pretrained(output_dir)
    
    # Save configurations
    config_data = {
        "experiment_name": experiment_name,
        "target_layers": target_layers,
        "base_model": MODEL_ID
    }
    with open(output_dir / "experiment_config.json", "w") as f:
        json.dump(config_data, f, indent=4)
        
    with open(output_dir / "training_args.json", "w") as f:
        json.dump(training_args.to_dict(), f, indent=4)
        
    print("🧹 Cleaning up GPU memory...")
    del model
    del trainer
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    
    return str(output_dir)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, nargs="+", required=True, help="Please specify which layers to train. NO DEFAULTS ALLOWED.")
    parser.add_argument("--name", type=str, default="exp9_8layers_1250", help="Please specify an experiment name.")
    args = parser.parse_args()
    
    finetune_model(target_layers=args.layers, experiment_name=args.name)
