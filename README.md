# Training Autonomous Driving Agents with Vision Reinforcement Learning and Verifiable Rewards

This repository contains scripts to prepare data, run baselines, train, and evaluate a Vision-Language Model (Qwen3-VL) for autonomous driving tasks using Group Relative Policy Optimization (GRPO).

## Files Description

1.  **`dataset_prep.py`**:
    * Loads BDD100K data (images and labels). 
    * Extracts critical objects and infers driving actions (speed/direction) from GPS telemetry.
    * Formats data into prompts.
    * Pushes the processed train/test datasets to the Hugging Face Hub.

2.  **`baseline.py`**:
    * Runs inference using an external API (e.g., OpenRouter/Qwen) to establish baseline performance.
    * Calculates accuracy, precision, recall, F1, and generation length statistics without training.

3.  **`training.py`**:
    * Loads the base model using `unsloth`.
    * Configures LoRA adapters.
    * Defines the verifiable reward functions (Formatting, Efficieny, Visual Grounding, Action Correctness).
    * Runs the `GRPOTrainer`.
    * Saves the fine-tuned model.

4.  **`inference.py`**:
    * Loads the fine-tuned model.
    * Runs inference on the test dataset.
    * Parses the output and calculates final performance metrics.

## Usage

0.  **Hardware Requirements**: The original training was run on an A100 GPU. You can also run the script on T4/A10 but likely need to decrease the effective batch size.
1.  **Install Requirements**: Please have `unsloth`, `trl`, `transformers`, and other dependencies installed. A requirements.txt is provided.
2.  **Prepare Data**: Update paths in `dataset_prep.py` to point to your local BDD100K dataset and run it (`python dataset_prep.py`). Please download their dataset here: http://bdd-data.berkeley.edu/.
3.  **Run Baseline**: Update API keys in `baseline.py` and run `python baseline.py`.
4.  **Train**: Run `python training.py`.
5.  **Evaluate**: Run `python inference.py`.