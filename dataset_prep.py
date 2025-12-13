import json
import random
import os
import pandas as pd
import numpy as np
from datasets import Dataset, Image, load_dataset
from sklearn.model_selection import train_test_split

# Configurable paths
LABEL_PATH = 'path/to/bdd100k_labels_images_val.json'
IMAGE_FOLDER = "path/to/bdd100k/val/"
INFO_FOLDER = "path/to/bdd100k/val_info/"
HF_TOKEN = "placeholder"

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

with open(LABEL_PATH, 'r') as f:
  data = json.load(f)

sampled_data = random.sample(data, 3000)

# Determine critical objects
# car, traffic light (include if green or red), truck, person, bus, bike, truck, motor, train, rider
# lanes category and continuity (Double Yellow, Double White, Single White, Single Yellow) X (Full, Dashed)

# TODO: More nuanced way to process data
# TODO: add attributes including timeofday, scene, weather,
def extract_critical_objects(x):
  object_set = set()
  for obj in x:
    if obj["category"] == "traffic light":
      if obj["attributes"]["trafficLightColor"] != "none":
        object_set.add(obj["attributes"]["trafficLightColor"] + " light")
      continue
    if obj["category"] == "traffic sign":
      object_set.add("sign")
      continue
    if obj["category"] == "lane":
      if obj["attributes"]["laneType"] not in ["road curb", "crosswalk"]:
        object_set.add(obj["attributes"]["laneStyle"] + " " + obj["attributes"]["laneType"])
      else:
        object_set.add(obj["attributes"]["laneType"])
      continue
    if obj["category"] == "drivable area":
      continue
    object_set.add(obj["category"])
  return object_set

# infer action based on GPS/accelerometer data
# speed labels: KEEP, ACCELERATE, DECELERATE
# action labels: STRAIGHT, TURN RIGHT, TURN LEFT
def extract_driving_actions(json_path, current_time=10.0, lookahead=1.0):
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
    except Exception:
        return None

    # setup time reference
    video_start_ms = data['startTime']
    locs = data['locations']

    if not locs:
        return None

    # extract raw lists
    timestamps = []
    speeds = []
    courses = []

    for p in locs:
        # convert to relative seconds
        t_rel = (p['timestamp'] - video_start_ms) / 1000.0
        timestamps.append(t_rel)
        speeds.append(p['speed'])
        courses.append(p['course'])

    timestamps = np.array(timestamps)
    speeds = np.array(speeds)
    courses = np.array(courses)

    # define query points
    t_now = current_time
    t_future = current_time + lookahead

    # check if data exists for this window
    if t_now < timestamps[0] or t_future > timestamps[-1]:
        return None

    # interpolate speed
    speed_now = np.interp(t_now, timestamps, speeds)
    speed_future = np.interp(t_future, timestamps, speeds)

    # interpolate angle
    course_rads = np.radians(courses)
    course_x = np.cos(course_rads)
    course_y = np.sin(course_rads)

    now_x = np.interp(t_now, timestamps, course_x)
    now_y = np.interp(t_now, timestamps, course_y)
    future_x = np.interp(t_future, timestamps, course_x)
    future_y = np.interp(t_future, timestamps, course_y)

    angle_now = np.degrees(np.arctan2(now_y, now_x)) % 360
    angle_future = np.degrees(np.arctan2(future_y, future_x)) % 360

    # calculate deltas
    accel = (speed_future - speed_now)

    delta_angle = angle_future - angle_now
    turn_rate = (delta_angle + 180) % 360 - 180

    # speed label
    if accel > 1.5:
        long_act = "ACCELERATE"
    elif accel < -1.5:
        long_act = "DECELERATE"
    else:
        long_act = "KEEP"

    # direction label
    if turn_rate > 5.0:
        lat_act = "TURN RIGHT"
    elif turn_rate < -5.0:
        lat_act = "TURN LEFT"
    else:
        lat_act = "STRAIGHT"

    return f"{long_act}, {lat_act}"

# Gather data from different files
new_data_list = []
for dp in sampled_data:
  image_file_name = IMAGE_FOLDER + dp['name']
  info_file_name = INFO_FOLDER + dp['name'].replace("jpg", "json")
  if not os.path.exists(info_file_name): continue
  with open(info_file_name, 'r') as f:
    info = json.load(f)
  if "locations" in info:
    try:
      speed = info["locations"][10]["speed"]
    except:
      continue
  else:
    speed = 0
  labels = extract_critical_objects(dp["labels"])
  actions = extract_driving_actions(info_file_name)
  # attributes = dp["attributes"]
  if actions:
      new_data_point = {"image": image_file_name, "speed": speed, "critical objects": labels, "action": actions}
      new_data_list.append(new_data_point)

# Convert to df
df = pd.DataFrame(new_data_list)

# Sample data so that the class distribution becomes more balanced
df_other_lables = df[df["action"] != "KEEP, STRAIGHT"]
df_ks = df[df["action"] == "KEEP, STRAIGHT"].sample(200)
df = pd.concat([df_other_lables, df_ks])
print(df["action"].value_counts())

df = df.dropna()
rows_with_nan = df[df.isnull().any(axis=1)]
print(rows_with_nan)

train, test = train_test_split(df, test_size=0.1)

os.makedirs("./Processed Data", exist_ok=True)
train.to_csv("./Processed Data/train.csv")
test.to_csv("./Processed Data/test.csv")

train_list = []
test_list = []

def make_conversation(example, instruction_base, instruction_reasoning, train):
    text_content_base = instruction_base.format(example["speed"])
    text_content_reasoning = instruction_reasoning.format(example["speed"])

    # Construct the prompt in the desired multi-modal format
    prompt_base = [
        {
            "role": "user",
            "content": [
                {"type": "image"},  # Placeholder for the image
                {"type": "text", "text": text_content_base},
            ],
        },
    ]

    prompt_reasoning = [
        {
            "role": "user",
            "content": [
                {"type": "image"},  # Placeholder for the image
                {"type": "text", "text": text_content_reasoning},
            ],
        },
    ]
    # The actual image data is kept separate for the processor
    if train:
      train_list.append({"prompt": prompt_reasoning, "prompt_base": prompt_base, "image": example["image"], "critical_objects": example["critical objects"], "actions": example["action"]})
    else:
      test_list.append({"prompt": prompt_reasoning, "prompt_base": prompt_base, "image": example["image"], "critical_objects": example["critical objects"], "actions": example["action"]})

train.apply(lambda x : make_conversation(x, instruction_base, instruction_reasoning, True), axis=1)
test.apply(lambda x : make_conversation(x, instruction_base, instruction_reasoning, False), axis=1)

dataset_train = Dataset.from_list(train_list).cast_column("image", Image())
dataset_test = Dataset.from_list(test_list).cast_column("image", Image())

# Resize to (512, 512)
def resize_images(example):
    image = example["image"]
    image = image.resize((512, 512))
    example["image"] = image
    return example
dataset_train = dataset_train.map(resize_images)
dataset_test = dataset_test.map(resize_images)

# Then convert to RGB
def convert_to_rgb(example):
    image = example["image"]
    if image.mode != "RGB":
        image = image.convert("RGB")
    example["image"] = image
    return example
dataset_train = dataset_train.map(convert_to_rgb)
dataset_test = dataset_test.map(convert_to_rgb)

dataset_train.push_to_hub("your_repo_id", token=HF_TOKEN)
dataset_test.push_to_hub("your_repo_id", token=HF_TOKEN)