import os
import re
import math
import torch
from unsloth import FastVisionModel
from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer

HF_TOKEN = "placeholder"

# Load Model
max_seq_length = 16384
lora_rank = 16

model, tokenizer = FastVisionModel.from_pretrained(
    model_name = "unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit",
    max_seq_length = max_seq_length,
    load_in_4bit = True,
    fast_inference = False,
)

model = FastVisionModel.get_peft_model(
    model,
    finetune_vision_layers     = False,
    finetune_language_layers   = True,
    finetune_attention_modules = True,
    finetune_mlp_modules       = True,

    r = 16,
    lora_alpha = 16,
    lora_dropout = 0,
    bias = "none",
    random_state = 3407,
    use_rslora = False,
    loftq_config = None,
    use_gradient_checkpointing = "unsloth",
    # target_modules = "all-linear",
)

# Data Prep
train_dataset = load_dataset("wyzxxywl/ad-agent-train", token=HF_TOKEN, split="train")
train_dataset = train_dataset.map(
    lambda example: {
        "prompt": tokenizer.apply_chat_template(
            example["prompt"],
            tokenize = False,
            add_generation_prompt = True, # Must add assistant
        )
    }
)

# Reward functions
scoring_list = []

def word_count_func(prompts, completions, critical_objects, image, **kwargs):
  scores = []
  beta = 0.1
  resoning_pattern = f'<REASONING>(.*?)</REASONING>'

  for i in range(len(completions)):
    critical_object = critical_objects[i]
    completion = completions[i]
    completion = completion.replace("\n", "")
    try:
      reasoning = re.search(resoning_pattern, completion).group().replace("<REASONING>", "").replace("</REASONING>", "").strip()
      reasoning_count = len(reasoning.split())
    except:
      # TODO: better handle if answer malformatsp
      reasoning_count = len(completion.split()) - 2
    
    # Handle critical_object string representation if loaded from CSV/string
    if isinstance(critical_object, str):
         # simple parsing if it looks like a set string
         clean_obj = critical_object.replace("{", "").replace("}", "").replace("'", "")
         if not clean_obj:
             min_count = 0
         else:
             min_count = len(clean_obj.split(","))
    else:
        min_count = len(critical_object)
        
    difference = max(0, reasoning_count - min_count)
    score = 100 * difference * math.exp(-beta * difference)
    scores.append(score)
    global scoring_list
    scoring_list.append({"Completion": completion, "Critical Objects": critical_object, "Word Count Score": score})
  print('-'*50, f"\nPrompt:{prompts}", f"\nImage:{image}")
  print('-'*50, f"\nCritical Objects:\n{critical_objects}", f"\nResponse:{completions}", f"Word Count Scores: \n{scores}")
  return scores


def formatting_reward_func(completions,**kwargs):
    answer_pattern = f'<ANSWER>(.*?)</ANSWER>'
    resoning_pattern = f'<REASONING>(.*?)</REASONING>'

    scores = []
    for completion in completions:
        score = 0
        thinking_matches = re.findall(resoning_pattern, completion, re.DOTALL)
        answer_matches = re.findall(answer_pattern, completion, re.DOTALL)
        if len(thinking_matches) == 1:
            score += 1.0
        if len(answer_matches) == 1:
            score += 1.0

        if len(completion) != 0:
            removal = completion.replace("addCriterion", "").replace("\n", "")
            if (len(completion)-len(removal))/len(completion) >= 0.5:
                score -= 2.0
        score = 0.4 * score
        scores.append(score)
        global scoring_list
        scoring_list.append({"Formatting Score": score})
    print('-'*50, f"\nFormatting Scores:\n{scores}")
    return scores


def object_detection_func(completions, critical_objects, **kwargs) -> list[float]:
    scores = []
    for i in range(len(completions)):
      # Handle critical_object string representation
      if isinstance(critical_objects[i], str):
          clean_obj = critical_objects[i].replace("{", "").replace("}", "").replace("'", "")
          objects = clean_obj.split(",")
      else:
          objects = critical_objects[i]
          
      objects = [x.strip() for x in objects]
      completion = completions[i]
      score = 0
      for obj in objects:
        if obj in completion:
          score += 1.0
      score = 0.5 * score
      scores.append(score)
      global scoring_list
      scoring_list.append({"Object Detection Score": score})
    print('-'*50, f"\nObject Detection Scores:\n{scores}")
    return scores


def action_matching_func(completions, actions, **kwargs) -> list[float]:
    scores = []
    answer_pattern = r'<ANSWER>(.*?)</ANSWER>'

    for i in range(len(completions)):
        completion = completions[i]
        gt_action = actions[i]

        try:
            match = re.search(answer_pattern, completion, re.DOTALL)
            if match:
                pred_text = match.group(1).strip().upper()
                pred_text = pred_text.replace(".", "") # handle "STRAIGHT."

                # split into components: [Speed, Direction]. Give partial credit if partial aligns
                pred_parts = [p.strip() for p in pred_text.split(',')]
                gt_parts = [p.strip() for p in gt_action.split(',')]
                matches = 0

                for j in range(min(len(pred_parts), len(gt_parts))):
                    if pred_parts[j] == gt_parts[j]:
                        matches += 1
                score = 2 * (matches / max(len(gt_parts), 1))
            else:
                score = 0.0
        except Exception:
            score = 0.0

        scores.append(score)

    print('-'*50, f"\nAction Matching Scores:\n{scores}")

    return scores

# Train the model
training_args = GRPOConfig(
    learning_rate = 5e-6,
    adam_beta1 = 0.9,
    adam_beta2 = 0.99,
    weight_decay = 0.1,
    warmup_ratio = 0.1,
    lr_scheduler_type = "cosine",
    optim = "adamw_8bit",
    logging_steps = 1,
    log_completions = False,
    per_device_train_batch_size = 4,
    gradient_accumulation_steps = 4, 
    num_generations = 4,
    max_prompt_length = 1024,
    max_completion_length = 1024,
    num_train_epochs = 1,
    # max_steps = 1,
    save_steps = 100,
    max_grad_norm = 0.1,
    report_to = "wandb",
    # reward_weights = [0.4, 300.0, 0.9],
    importance_sampling_level = "sequence",
    mask_truncated_completions = False,
    loss_type = "dr_grpo",
)

trainer = GRPOTrainer(
    model = model,
    args = training_args,
    processing_class = tokenizer,
    reward_funcs = [
        formatting_reward_func,
        word_count_func,
        object_detection_func,
        action_matching_func
    ],
    train_dataset = train_dataset,
)

trainer.train()

model.save_pretrained('./output_model')