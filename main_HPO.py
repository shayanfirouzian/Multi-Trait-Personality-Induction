"""## Paths"""
working_folder = "./optuna_8B/"
STORAGE = 'sqlite:///' + working_folder + 'HPO.db'
STUDY_NAME = "8B (main)"
OUT_DIR = working_folder + "suggestions"
folder_path = working_folder + "suggestions"

"""## Load dataset"""
from unsloth import FastLanguageModel
import torch
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "SocialReasoning",
    max_seq_length = 2048,
    dtype = None,
    load_in_8bit = False,
    load_in_4bit = False
)

model = FastLanguageModel.get_peft_model(
    model,
    r = 64,
    lora_alpha = 128,
    lora_dropout = 0,
    bias = "none",
    use_gradient_checkpointing = "unsloth",
    random_state = 3407,
    use_rslora = False,
    loftq_config = None,
)
#____________________________________________________________________________
alpaca_prompt = """Below is an instruction that describes the context of a conversation where input is a third person's statement and the output is how the model's answer.

### Instruction:
{}

### Input:
{}

### Response:
{}"""
#____________________________________________________________________________
from datasets import load_from_disk, DatasetDict, load_dataset
# dataset=load_dataset("shayanfirouzian/LLLLL") # Colab
dataset=load_from_disk("datasets/personalities/LLLLL") # Local
#____________________________________________________________________________
EOS_TOKEN = tokenizer.eos_token
def formatting_prompts_func(examples):
    instructions = examples["instruction"]
    inputs       = examples["train_input"]
    outputs      = examples["train_output"]
    texts = []
    for instruction, input, output in zip(instructions, inputs, outputs):
        text = alpaca_prompt.format(instruction, input, output) + EOS_TOKEN
        texts.append(text)
    return { "text" : texts, }
pass
#____________________________________________________________________________
raw_dataset = dataset.map(formatting_prompts_func, batched = True)
# split_datasets = raw_dataset['train'].train_test_split(test_size=0.2, seed=42) # Colab
split_datasets = raw_dataset.train_test_split(test_size=0.1, seed=42) # Local
raw_dataset = DatasetDict({"train": split_datasets["train"], "validation": split_datasets["test"]})
#____________________________________________________________________________
training_dataset = raw_dataset["train"]
validation_dataset = raw_dataset["validation"]
#____________________________________________________________________________
train_dataset = training_dataset
validation_dataset = validation_dataset

"""## Loop"""
from transformers import TrainingArguments, EarlyStoppingCallback
import torch
from trl import SFTTrainer, SFTConfig
import optuna
import json
import os
import glob
import re

for ind in range(8):
    os.makedirs(OUT_DIR, exist_ok=True)

    # connect (create if does not exist)
    try:
        study = optuna.load_study(pruner=optuna.pruners.SuccessiveHalvingPruner(), study_name=STUDY_NAME, storage=STORAGE)
        print(f"Loaded study '{STUDY_NAME}'.")
    except Exception:
        study = optuna.create_study(direction="minimize", pruner=optuna.pruners.SuccessiveHalvingPruner(), study_name=STUDY_NAME, storage=STORAGE)
        print(f"Created study '{STUDY_NAME}'.")

    # Ask for a new trial (reserves it in storage with RUNNING state)
    trial = study.ask()
    # 1. Define your complex configurations as before
    ebs_4_4 = {"batch_size": 4, "grad_accum": 4}
    # ebs_2_8 = {"batch_size": 2, "grad_accum": 8}
    ebs_8_2 = {"batch_size": 8, "grad_accum": 2}
    ebs_4_8 = {"batch_size": 4, "grad_accum": 8}
    # ebs_2_16 = {"batch_size": 2, "grad_accum": 16}
    ebs_8_4 = {"batch_size": 8, "grad_accum": 4}
    ebs_4_16 = {"batch_size": 4, "grad_accum": 16}
    # ebs_2_32 = {"batch_size": 2, "grad_accum": 32}
    ebs_8_8 = {"batch_size": 8, "grad_accum": 8}
    ebs_4_32 = {"batch_size": 4, "grad_accum": 32}
    # ebs_2_64 = {"batch_size": 2, "grad_accum": 64}
    ebs_8_16 = {"batch_size": 8, "grad_accum": 16}

# ... rest of your training arguments
    # Define the search space using the trial object (ask-and-tell style)
    params = {}
    params["batch_config"] = trial.suggest_categorical("batch_config", ("ebs_4_4", "ebs_4_16", "ebs_4_8", "ebs_4_32",
                                                                        # "ebs_2_8", "ebs_2_16", "ebs_2_32", "ebs_2_64",
                                                                        "ebs_8_2","ebs_8_4", "ebs_8_8", "ebs_8_16"))
    params["learning_rate"] = trial.suggest_float("learning_rate", 0.00007, 0.00029, log=True)
    params["weight_decay"] = trial.suggest_float("weight_decay", 0.001, 0.006, log=False)

    # Persist suggestion to disk for the external training environment
    suggestion = {
        "trial_number": trial.number,
        "params": params
    }
    out_path = os.path.join(OUT_DIR, f"trial_{trial.number}.json")
    with open(out_path, "w") as f:
        json.dump(suggestion, f, indent=2)

    print(f"Saved suggestion for trial {trial.number} -> {out_path}")
    print(json.dumps(suggestion, indent=2))

    """## Find and set hyperparameters' values"""
    # Pattern to match all trial_*.json files
    json_files = glob.glob(os.path.join(folder_path, "trial_*.json"))

    # Extract indices using regex
    pattern = re.compile(r"trial_(\d+)\.json")

    indexed_files = []
    for f in json_files:
        match = pattern.search(os.path.basename(f))
        if match:
            index = int(match.group(1))
            indexed_files.append((index, f))

    # Check if any valid files found
    if not indexed_files:
        raise FileNotFoundError("No files matching 'trial_*.json' found in the folder.")

    # Find the file with the largest index
    max_index, latest_file = max(indexed_files, key=lambda x: x[0])

    # Load the JSON content
    with open(latest_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Loaded trial_{max_index}.json successfully.")
    # You can now work with the data variable
    if params["batch_config"] == "ebs_4_4":
        data['params']['batch_config'] = ebs_4_4

    elif params["batch_config"] == "ebs_8_2":
        data['params']['batch_config'] = ebs_8_2

    elif params["batch_config"] == "ebs_4_8":
        data['params']['batch_config'] = ebs_4_8

    elif params["batch_config"] == "ebs_8_4":
        data['params']['batch_config'] = ebs_8_4

    elif params["batch_config"] == "ebs_4_16":
        data['params']['batch_config'] = ebs_4_16

    elif params["batch_config"] == "ebs_8_8":
        data['params']['batch_config'] = ebs_8_8

    elif params["batch_config"] == "ebs_4_32":
        data['params']['batch_config'] = ebs_4_32

    elif params["batch_config"] == "ebs_8_16":
        data['params']['batch_config'] = ebs_8_16


    per_device_train_batch_size = data['params']['batch_config']['batch_size']
    gradient_accumulation_steps = data['params']['batch_config']['grad_accum']
    learning_rate = data['params']['learning_rate']
    weight_decay = data['params']['weight_decay']

    """## Train with config"""
    import math
    evaluation_steps = max(1, math.floor(((len(train_dataset)/(per_device_train_batch_size*gradient_accumulation_steps))*4)/10))
    saving_steps= evaluation_steps

    training_args = SFTConfig(
      output_dir=f"{working_folder}optuna_checkpoints/trial_{max_index}",
      per_device_train_batch_size=per_device_train_batch_size,
      gradient_accumulation_steps=gradient_accumulation_steps,
      learning_rate=learning_rate,
      weight_decay=weight_decay,
      #_________________________________________
      warmup_ratio=0.15,
      num_train_epochs=4,
      # max_steps=1000,
      metric_for_best_model="eval_loss",
      lr_scheduler_type="cosine",
      seed=3407,
      #_________________________________________
      fp16=not torch.cuda.is_bf16_supported(),
      bf16=torch.cuda.is_bf16_supported(),
      logging_steps=evaluation_steps,
      optim="adamw_torch_fused",
      eval_strategy="steps",
      eval_steps=evaluation_steps,
      #packing=True,
      eval_packing=False,
      save_strategy="steps",
      save_steps=saving_steps,
      save_total_limit=1,
      load_best_model_at_end=True,
      greater_is_better=False,
      report_to="none")

    # -- SFT Trainer --
    trainer = SFTTrainer(
      model=model,
      tokenizer=tokenizer,
      train_dataset = train_dataset,
      eval_dataset = validation_dataset,
      args=training_args,
      callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
    )


    # try:
    print("_____________________")
    print("per_device_train_batch_size = ", per_device_train_batch_size)
    print("gradient_accumulation_steps = ", gradient_accumulation_steps)
    print(f"Learning Rate: {learning_rate:.5f}\nWeight Decay: {weight_decay:.3f}\n_____________________\n")
    try:
        trainer.train()
        final_eval_result = trainer.evaluate()
        eval_loss = final_eval_result["eval_loss"]
        #___________________________________
        # --- Save Trial Results to JSON ---
        trial_data = {
            f"trial_{max_index}": {
                "eval_loss": eval_loss,
                "log_history": trainer.state.log_history # Save training logs
            }
        }
    
        output_file = f"{working_folder}log {max_index}.json"
        if os.path.exists(output_file):
            with open(output_file, 'r') as f:
                existing_data = json.load(f)
            existing_data.update(trial_data)
            with open(output_file, 'w') as f:
                json.dump(existing_data, f, indent=4)
        else:
            with open(output_file, 'w') as f:
                json.dump(trial_data, f, indent=4)
    
        """## Add reslut to the study"""
        TRIAL_NUMBER = max_index
        FINAL_VALUE = eval_loss
        RESULT_FILE = f"{working_folder}suggestions/trial_{TRIAL_NUMBER}_result.json"
    
        # load study
        study = optuna.load_study(study_name=STUDY_NAME, storage=STORAGE)
    
        # Report the result of the trial
        try:
          study.tell(TRIAL_NUMBER, FINAL_VALUE)
          print(f"Marked trial {TRIAL_NUMBER} COMPLETE with value {FINAL_VALUE}")
        except Exception as e:
          print(f"An error occurred: {e}")
          pass # Continue execution if any error occurs
    
        # optionally save metrics copy
        if RESULT_FILE and os.path.exists(RESULT_FILE):
            dst = os.path.join(os.path.dirname(RESULT_FILE), f"trial_{TRIAL_NUMBER}_reported.json")
            with open(RESULT_FILE, "r") as fin, open(dst, "w") as fout:
                fout.write(fin.read())
            print("Saved copy of metrics to", dst)
    except torch.cuda.OutOfMemoryError:
        print(f"Trial {trial.number + 1} failed with CUDA OOM error. Pruning.")
        raise optuna.exceptions.TrialPruned()
    """## Ready/refresh model"""
    if ind != 9:
      model, tokenizer = FastLanguageModel.from_pretrained(
          model_name = "SocialReasoning",
          max_seq_length = 2048,
          dtype = None,
          load_in_8bit = False,
          load_in_4bit = False
      )

      model = FastLanguageModel.get_peft_model(
          model,
          r = 64,
          lora_alpha = 128,
          lora_dropout = 0,
          bias = "none",
          use_gradient_checkpointing = "unsloth",
          random_state = 3407,
          use_rslora = False,
          loftq_config = None,
      )
    else:
      pass