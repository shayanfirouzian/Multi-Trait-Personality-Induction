from transformers import AutoModelForCausalLM, AutoTokenizer
model = AutoModelForCausalLM.from_pretrained("llama-3.2-1B-4bit", load_in_4bit=True)
tokenizer = AutoTokenizer.from_pretrained("llama-3.2-1B-4bit")

from peft import LoraConfig
from peft import get_peft_model

peft_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0, bias="none", use_rslora = False)
model = get_peft_model(model, peft_config).to("cuda")

# 2. --- DATASET PREPARATION ---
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
split_datasets = raw_dataset.train_test_split(test_size=0.2, seed=42) # Local
raw_dataset = DatasetDict({"train": split_datasets["train"], "validation": split_datasets["test"]})
#____________________________________________________________________________
training_dataset = raw_dataset["train"]
validation_dataset = raw_dataset["validation"]
#____________________________________________________________________________
train_dataset = training_dataset.select(range(4096))
validation_dataset = validation_dataset.select(range(4096, 5096))

from transformers import TrainingArguments
import torch
from trl import SFTTrainer, SFTConfig
import copy
import gc
#____________________________________________________________________________
device = torch.device("cuda")
#____________________________________________________________________________
original_model = model
original_model.to("cpu")
original_tokenizer = tokenizer
torch.cuda.empty_cache()

import json
import os
import optuna
from transformers import TrainingArguments, TrainerCallback, TrainerState, TrainerControl, EarlyStoppingCallback
import numpy as np
import math
def objective(trial: optuna.Trial):
    model = copy.deepcopy(original_model)
    model.to(device)
    tokenizer = copy.deepcopy(original_tokenizer)

    # -- Hyperparameters to Tune --
    per_device_train_batch_size = trial.suggest_categorical("per_device_train_batch_size", [2, 4, 8, 16, 32])
    gradient_accumulation_steps = trial.suggest_categorical("gradient_accumulation_steps", [2, 4, 8, 16, 32])
    learning_rate = trial.suggest_float("learning_rate", 1e-5, 5e-4, log=True)
    weight_decay = trial.suggest_float("weight_decay", 0.001, 0.1, log=True)
    warmup_ratio = trial.suggest_float("warmup_ratio", 0, 0.2)
  #___________________________________________________________________________
    evaluation_steps = max(1, math.floor((len(train_dataset)/(per_device_train_batch_size*gradient_accumulation_steps))/10))
    saving_steps= 2 * evaluation_steps

    # -- Training Arguments --
    training_args = SFTConfig(
      output_dir=f"/content/drive/MyDrive/optuna_checkpoints/trial_{trial.number + 1}",
      per_device_train_batch_size=per_device_train_batch_size,
      gradient_accumulation_steps=gradient_accumulation_steps,
      learning_rate=learning_rate,
      weight_decay=weight_decay,
      num_train_epochs=1,
      warmup_ratio=warmup_ratio,
      max_steps=-1,
      metric_for_best_model="eval_loss",
      lr_scheduler_type="cosine",
      seed=3407,
      #_________________________________________
      fp16=not torch.cuda.is_bf16_supported(),
      bf16=torch.cuda.is_bf16_supported(),
      logging_steps=int(evaluation_steps),
      optim="adamw_8bit",
      eval_strategy="steps",
      eval_steps=int(evaluation_steps),
      #packing=True,
      eval_packing=False,
      save_strategy="steps",
      save_steps=int(saving_steps),
      save_total_limit=1,
      load_best_model_at_end=True,
      # metric_for_best_model="loss",
      greater_is_better=False,
      report_to="none")

    # -- SFT Trainer --
    trainer = SFTTrainer(
      model=model,
      train_dataset = train_dataset,
      eval_dataset = validation_dataset,
      args=training_args,
      callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )
    try:
      #___________________________________
      trainer.train()
      #___________________________________
      print('_____________________')
      print("per_device_train_batch_size = ", per_device_train_batch_size)
      print("gradient_accumulation_steps = ", gradient_accumulation_steps)
      print(f"_____________________\nLearning Rate: {learning_rate:.5f}\nWeight Decay: {weight_decay:.2f}\nWarmup Ratio: {warmup_ratio:.2f}\n_____________________\n")
      final_eval_result = trainer.evaluate()
      eval_loss = final_eval_result["eval_loss"]
      #___________________________________
      # --- Save Trial Results to JSON ---
      trial_data = {
          f"trial_{trial.number + 1}": {
              "params": trial.params,
              "eval_loss": eval_loss,
              # Add other metrics or information you want to save
              "evaluation_steps": int(evaluation_steps),
              "saving_steps": int(saving_steps),
              "training_args": training_args.to_dict(), # Save training arguments as a dictionary
              "log_history": trainer.state.log_history # Save training logs
          }
      }

      output_file = f"./optuna_checkpoints/trial_{trial.number + 1}/log.json"
      if os.path.exists(output_file):
          with open(output_file, 'r') as f:
              existing_data = json.load(f)
          existing_data.update(trial_data)
          with open(output_file, 'w') as f:
              json.dump(existing_data, f, indent=4)
      else:
          with open(output_file, 'w') as f:
              json.dump(trial_data, f, indent=4)
    #____________________________________________________________________________
    except torch.cuda.OutOfMemoryError:
      print(f"Trial {trial.number + 1} failed with CUDA OOM error. Pruning.")
      raise optuna.exceptions.TrialPruned()

    try:
      del model
    except:
      pass

    try:
      del trainer
    except:
      pass

    try:
      del tokenizer
    except:
      pass

    gc.collect()
    torch.cuda.empty_cache()

    return eval_loss

import os
if not os.path.exists('./optuna_checkpoints/HPO.db'):
  os.mkdir('./optuna_checkpoints/HPO.db')
  print("Directory created successfully")
else:
  print("Directory already exists")

# Create a study object and specify the direction is to minimize the objective.
study = optuna.create_study(direction="minimize", pruner=optuna.pruners.SuccessiveHalvingPruner(), study_name="sft_llama_optimization", storage='sqlite:////content/drive/MyDrive/optuna_checkpoints/HPO.db', load_if_exists=True)
# Start the optimization process.
study.optimize(objective, n_trials=15)

# --- Print Results ---
print("\n" + "="*50)
print("         Optuna Study Finished         ")
print("="*50)
print("Best trial:")
best_trial = study.best_trial

print(f"  Value (Eval Loss): {best_trial.value:.4f}")
print("  Params: ")
for key, value in best_trial.params.items():
    print(f"    {key}: {value}")
print("="*50)

import plotly
from optuna.visualization import (
    plot_optimization_history,
    plot_param_importances,
    plot_parallel_coordinate
)

# Create visualization plots
fig1 = plot_optimization_history(study)
fig1.write_image("optimization_history.png")

fig2 = plot_param_importances(study)
fig2.write_image("param_importances.png")

fig3 = plot_parallel_coordinate(study)
fig3.write_image("parallel_coordinate.png")

print("Plots saved as optimization_history.png, param_importances.png, and parallel_coordinate.png")

# import plotly
# from optuna.visualization import (
#     plot_optimization_history,
#     plot_param_importances,
#     plot_parallel_coordinate
# )

# # Create visualization plots
# fig1 = plot_optimization_history(study)
# fig1.show()

# fig2 = plot_param_importances(study)
# fig2.show()

# fig3 = plot_parallel_coordinate(study)
# fig3.show()