import json
import os
import random
from pathlib import Path

def prepare_datasets():
    """
    Extracts samples from your real final_dataset.json,
    splits them into Train and Test datasets, and saves them for the pipeline.
    """
    # 1. Define paths
    base_dir = Path(__file__).parent
    data_dir = base_dir / "data"
    data_dir.mkdir(exist_ok=True)
    
    # In the RunPod environment, we expect the user to upload final_dataset.json directly into the data folder
    real_dataset_path = data_dir / "final_dataset.json"
    train_file = data_dir / "train_dataset.jsonl"
    test_file = data_dir / "test_dataset.jsonl"
    
    # 2. Check if the real dataset exists
    if not os.path.exists(real_dataset_path):
        print(f"❌ Could not find {real_dataset_path}")
        print("Please upload your final_dataset.json (all 1650 samples) into the 'data' folder before running on RunPod!")
        return
        
    # 3. Load the real dataset
    print(f"Loading real dataset from: {real_dataset_path}")
    with open(real_dataset_path, 'r', encoding='utf-8') as f:
        real_data = json.load(f)
        
    print(f"Loaded {len(real_data)} real samples.")
    
    # 4. Use Custom Profiler Dataset
    print("Loading custom profiler samples...")
    custom_profiler_path = data_dir / "custom_profiler.json"
    
    if not os.path.exists(custom_profiler_path):
        print(f"❌ Could not find {custom_profiler_path}")
        print("Please add your 150 profiler samples into this file!")
        return
        
    profiler_samples = []
    with open(custom_profiler_path, 'r', encoding='utf-8') as f:
        try:
            profiler_samples = json.load(f)
        except json.JSONDecodeError:
            # Fallback for manual copy-paste (JSONL format)
            f.seek(0)
            for line in f:
                line = line.strip()
                if line:
                    if line.endswith(','): line = line[:-1]
                    try:
                        profiler_samples.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        
    if len(profiler_samples) == 0:
        print(f"⚠️ Warning: {custom_profiler_path} is currently empty. Please paste your profiler samples into it.")
        return
        
    # Extract unique questions from the profiler dataset to filter them out of the main dataset
    profiler_questions = set(p["question"] for p in profiler_samples)
    
    remaining_samples = []
    for sample in real_data:
        if sample["question"] not in profiler_questions:
            remaining_samples.append(sample)
            
    print(f"Filtered out {len(profiler_samples)} profiler samples.")
    print(f"Remaining {len(remaining_samples)} samples will be split into Train, Val, and Test.")

    
    # 5. Train / Val / Test Split
    print(f"Shuffling and splitting remaining {len(remaining_samples)} samples...")
    random.seed(42) # FIX: Set seed to guarantee the exact same split every single time!
    random.shuffle(remaining_samples)
    
    VAL_SIZE = 150
    TEST_SIZE = 150
    TRAIN_SIZE = len(remaining_samples) - VAL_SIZE - TEST_SIZE
    
    val_samples = remaining_samples[:VAL_SIZE]
    test_samples = remaining_samples[VAL_SIZE:VAL_SIZE+TEST_SIZE]
    
    # Add the profiler samples back into the training pool (100% safe from leaking into Val/Test!)
    train_samples = remaining_samples[VAL_SIZE+TEST_SIZE:] + profiler_samples
    
    # 6. Save to JSONL format expected by training script
    val_file = data_dir / "val_dataset.jsonl"
    
    def save_jsonl(samples, path):
        with open(path, 'w', encoding='utf-8') as f:
            for item in samples:
                f.write(json.dumps(item) + '\n')
                
    save_jsonl(train_samples, train_file)
    save_jsonl(val_samples, val_file)
    save_jsonl(test_samples, test_file)
    
    print("\n✅ Dataset Preparation Complete!")
    print(f"Saved {len(train_samples)} Training samples to {train_file}")
    print(f"Saved {len(val_samples)} Validation samples to {val_file}")
    print(f"Saved {len(test_samples)} Testing samples to {test_file}")
    print("When you move to RunPod, change the SMOKE_TEST variables to take 80% for train and 20% for test!")

if __name__ == "__main__":
    prepare_datasets()
