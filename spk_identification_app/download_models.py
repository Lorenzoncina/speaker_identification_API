"""
This script is runned I build the image to download all the necessary models and save them in the image.

The image will contain both code and models.
Author: Lorenzo Concina
Date: 10/12/2025
"""
import os
from nemo.collections.asr.models import EncDecSpeakerLabelModel
from transformers import WhisperProcessor, WhisperForConditionalGeneration

# Define paths matching your endpoints.py configuration
TITANET_MODEL_DIR = "/app/embedding_model"
TITANET_MODEL_NAME = "titanet_large"
WHISPER_MODEL_DIR = "/app/whisper_model"
WHISPER_MODEL_NAME = "openai/whisper-tiny"

def download_and_save():
    print("--- Starting Model Download for Docker Image ---")

    # 1. Download & Save Titanet
    print(f"Downloading {TITANET_MODEL_NAME}...")
    os.makedirs(TITANET_MODEL_DIR, exist_ok=True)
    titanet_path = os.path.join(TITANET_MODEL_DIR, TITANET_MODEL_NAME + ".nemo")
    
    # Download from cloud
    model = EncDecSpeakerLabelModel.from_pretrained(model_name=TITANET_MODEL_NAME)
    # Save to local folder so endpoints.py finds it offline
    model.save_to(titanet_path)
    print(f" Titanet saved to {titanet_path}")

    # 2. Download & Save Whisper
    print(f"Downloading {WHISPER_MODEL_NAME}...")
    os.makedirs(WHISPER_MODEL_DIR, exist_ok=True)
    
    processor = WhisperProcessor.from_pretrained(WHISPER_MODEL_NAME)
    model = WhisperForConditionalGeneration.from_pretrained(WHISPER_MODEL_NAME)
    
    processor.save_pretrained(WHISPER_MODEL_DIR)
    model.save_pretrained(WHISPER_MODEL_DIR)
    print(f"Whisper saved to {WHISPER_MODEL_DIR}")

if __name__ == "__main__":
    download_and_save()