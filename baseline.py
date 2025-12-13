import base64
import pandas as pd
from io import BytesIO
from openai import OpenAI
import re
import statistics
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

API_KEY = "placeholder"
TEST_DATA_PATH = "./Processed Data/test.csv"

client = OpenAI(
  base_url="https://openrouter.ai/api/v1",
  api_key=API_KEY,
)

dataset_test = pd.read_csv(TEST_DATA_PATH)

instruction_base = ("You are an expert driving assistant. Your current speed is {}m/s, "
                    "based on the understanding of the driving scene and speed, "
                    "what is your driving plan for the next one second? "
                    "Output the final planning answer in <ANSWER> </ANSWER> tags. "
                    "Planning answer consists of SPEED plan and PATH plan, SPEED includes KEEP, ACCELERATE, DECELERATE. "
                    "PATH includes STRAIGHT, TURN RIGHT, TURN LEFT. "
                    "For example, a correct answer format is like <ANSWER> KEEP, TURN LEFT </ANSWER>")
instruction_reasoning = ("You are an expert driving assistant. Your current speed is {}m/s, "
                         "based on the understanding of the driving scene and speed, "
                         "what is your driving plan for the next one second? "
                         "Output the planning reasoning process in <REASONING> </REASONING> and final planning answer in <ANSWER> </ANSWER> tags, respectively. "
                         "Planning answer consists of SPEED plan and PATH plan, SPEED includes KEEP, ACCELERATE, DECELERATE. "
                         "PATH includes STRAIGHT, TURN RIGHT, TURN LEFT. "
                         "For example, a correct answer format is like '<REASONING> planning reasoning process here </REASONING> <ANSWER> KEEP, TURN LEFT </ANSWER>")
instruction_reasoning_short = ("You are an expert driving assistant. Your current speed is {}m/s, "
                         "based on the understanding of the driving scene and speed, "
                         "what is your driving plan for the next one second? "
                         "Output the a one sentence planning reasoning process in <REASONING> </REASONING> and final planning answer in <ANSWER> </ANSWER> tags, respectively. "
                         "Planning answer consists of SPEED plan and PATH plan, SPEED includes KEEP, ACCELERATE, DECELERATE. "
                         "PATH includes STRAIGHT, TURN RIGHT, TURN LEFT. "
                         "For example, a correct answer format is like '<REASONING> one sentence planning reasoning process here </REASONING> <ANSWER> KEEP, TURN LEFT </ANSWER>")

counter = 0

def encode_image_to_base64(image_path):
    with open(image_path, "rb") as image_file:
        encoded =  base64.b64encode(image_file.read()).decode('utf-8')
        return f"data:image/jpeg;base64,{encoded}"

def api_call(row, instruction):

  global counter
  print(f"Processing row {counter}")
  counter += 1

  img_str = encode_image_to_base64(row["image"])
  prompt = instruction.format(row["speed"])

  completion = client.chat.completions.create(
    model="qwen/qwen3-vl-8b-instruct",
    messages=[
                {
                  "role": "user",
                  "content": [
                    {
                      "type": "text",
                      "text": prompt
                    },
                    {
                      "type": "image_url",
                      "image_url": {
                        "url": f"{img_str}"
                      }
                    }
                  ]
                }
              ]
  )
  return completion.choices[0].message.content# .replace("<ANSWER>", "").replace("</ANSWER>", "").strip()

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

# Base Prediction
dataset_test["predicted_base"] = dataset_test.apply(lambda x : api_call(x, instruction_base), axis=1)
dataset_test.to_csv("./Processed Data/test_base_prediction.csv")

# base no reasoning
dataset_test["predicted_base"] = dataset_test["predicted_base"].map(lambda x : x.replace("<ANSWER>", "").replace("</ANSWER>", "").strip())
score(dataset_test["action"].tolist(), dataset_test["predicted_base"].tolist())

# Reasoning Prediction
dataset_test["predicted_reasoning"] = dataset_test.apply(lambda x : api_call(x, instruction_reasoning), axis=1)
dataset_test.to_csv("./Processed Data/test_reasoning_prediction.csv")

# with reasoning
reasoning_answers = []
reasoning_length = []
dataset_test.apply(lambda x : extract_answer_reasoning(x, "predicted_reasoning"), axis=1)
score(dataset_test["action"].tolist(), reasoning_answers)

plt.hist(reasoning_length)
plt.show()

mean_value = statistics.mean(reasoning_length)
stdev_value = statistics.stdev(reasoning_length)
print(f"Stats: {mean_value} ({stdev_value})")

# Short Reasoning Prediction
dataset_test["predicted_reasoning_short"] = dataset_test.apply(lambda x : api_call(x, instruction_reasoning_short), axis=1)
dataset_test.to_csv("./Processed Data/test_reasoning_prediction_one_sentence.csv")

# Short reasoning
reasoning_answers = []
reasoning_length = []
dataset_test.apply(lambda x : extract_answer_reasoning(x, "predicted_reasoning_short"), axis=1)
score(dataset_test["action"].tolist(), reasoning_answers)

plt.hist(reasoning_length)
plt.show()

mean_value = statistics.mean(reasoning_length)
stdev_value = statistics.stdev(reasoning_length)
print(f"Stats: {mean_value} ({stdev_value})")