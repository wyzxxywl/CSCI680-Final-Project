import pandas as pd
import re
import statistics
import torch
import matplotlib.pyplot as plt
from datasets import load_dataset
from unsloth import FastVisionModel
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

HF_TOKEN = "placeholder"
MODEL_PATH = './output_model'
TEST_CSV_PATH = "./Processed Data/test_reasoning_prediction_one_sentence.csv"

test_dataset = load_dataset("your_repo_id", token=HF_TOKEN, split="train")

model, tokenizer = FastVisionModel.from_pretrained(
    model_name = MODEL_PATH,
    max_seq_length = 16384,
    load_in_4bit = True,
    fast_inference = False,
)
FastVisionModel.for_inference(model)

test_dataset = test_dataset.map(
    lambda example: {
        "prompt": tokenizer.apply_chat_template(
            example["prompt"],
            tokenize = False,
            add_generation_prompt = True, # Must add assistant
        )
    }
)

dataset_test = pd.read_csv(TEST_CSV_PATH)

counter = 0

def inference(row):

  global counter
  print(f"Processing row {counter}")
  counter += 1

  image = row["image"]
  prompt = row["prompt"]

  inputs = tokenizer(
    image,
    prompt,
    add_special_tokens = False,
    return_tensors = "pt",
  ).to("cuda")

  generated_ids = model.generate(**inputs, max_new_tokens = 1024)
  generated_ids_trimmed = [
    out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
  ]
  output_text = tokenizer.batch_decode(
      generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
  )


  return output_text[0]

answer_list = []
for row in test_dataset:
  answer = inference(row)
  answer_list.append(answer)

dataset_test["trained_predicted_reasoning"] = answer_list
dataset_test.to_csv(f"{MODEL_PATH}/final.csv")

reasoning_answers = []
reasoning_length = []

def extract_answer_reasoning(x, col):
  answer_pattern = f'<ANSWER>(.*?)</ANSWER>'
  resoning_pattern = f'<REASONING>(.*?)</REASONING>'
  string = str(x[col]).replace("\n", "")
  try:
    reasoning_answers.append(re.search(answer_pattern, string).group().replace("<ANSWER>", "").replace("</ANSWER>", "").strip())
    length = len(re.search(resoning_pattern, string).group().replace("<REASONING>", "").replace("</REASONING>", "").strip().split())
    reasoning_length.append(length)
  except:
    # reasoning_answers.append("KEEP, STRAIGHT")
    # reasoning_length.append(75)
    print(x[col])

dataset_test.apply(lambda x : extract_answer_reasoning(x, "trained_predicted_reasoning"), axis=1)

def score(y_true, y_pred):
  accuracy = accuracy_score(y_true, y_pred)
  # Precision
  precision = precision_score(y_true, y_pred, average="macro")
  # Recall
  recall = recall_score(y_true, y_pred, average="macro")
  # F1-Score
  f1 = f1_score(y_true, y_pred, average="macro")
  print(f"Accuracy:, {accuracy}")
  print(f"Precision:, {precision}")
  print(f"Recall:, {recall}")
  print(f"F1-Score:, {f1}")

score(dataset_test["action"].tolist(), reasoning_answers)

plt.hist(reasoning_length)
plt.show()

mean_value = statistics.mean(reasoning_length)
stdev_value = statistics.stdev(reasoning_length)
print(f"Stats: {mean_value} ({stdev_value})")