"""
Script Name: endpoints.py

Description:

Key Components:

Usage:

Author: Lorenzo Concina
Date: 21/07/2025
"""

from fastapi import FastAPI, UploadFile, File, Form, Request
from fastapi.responses import JSONResponse
from typing import List, Dict
import os
import uuid
import shutil
import tempfile
import base64

from nemo.collections.asr.models import EncDecSpeakerLabelModel
from identification_service import Identification_Service

app = FastAPI()

# Load the model and initialize the service singleton
MODEL_NAME = "titanet_large"
CHROMA_COLLECTION = "./fastapi/enrolled_data/chroma"
DEVICE = "cuda"

try:
    model = EncDecSpeakerLabelModel.from_pretrained(model_name=MODEL_NAME)
    model.freeze()
    service = Identification_Service(model, DEVICE, CHROMA_COLLECTION)
except:
    print("An error occurred while loading the model or instantiating the Identification Service. Please check the model name and ensure it is available.")

#Test connection endpoint
@app.get("/speaker-ID/")
def read_root():
    return {"message": "Speaker Diarization Service is up and running"}

#Enroll users into the Chroma Collection
@app.post("/speaker-ID/enroll")
async def enroll_users_json(request: Request):
    """
    Enroll users using a JSON body where audio content is base64-encoded.
    Example payload:
    {
      "user_123": [
        {"filename": "audio1.wav", "content": "<base64>"},
        {"filename": "audio2.wav", "content": "<base64>"}
      ],
      "user_456": []
    }
    """
    if service is None:
        return JSONResponse(status_code=500, content={"error": "Service not initialized."})

    try:
        #input json coming from the
        user_audio_map_json = await request.json()
        #set passed to the diarization service
        user_audio_path_map = {}

        with tempfile.TemporaryDirectory() as tmpdir:
            for user_id, audio_entries in user_audio_map_json.items():
                user_audio_path_map[user_id] = []

                for entry in audio_entries:
                    filename = entry.get("filename")
                    content_b64 = entry.get("content")

                    if not filename or not content_b64:
                        raise ValueError(f"Invalid audio entry for user {user_id}.")

                    audio_bytes = base64.b64decode(content_b64)
                    temp_filename = f"{uuid.uuid4()}_{filename}"
                    temp_path = os.path.join(tmpdir, temp_filename)

                    with open(temp_path, "wb") as f:
                        f.write(audio_bytes)

                    user_audio_path_map[user_id].append(temp_path)

            # Enroll users
            service.enroll(user_audio_path_map)

        return {"status": "success", "enrolled_users": list(user_audio_path_map.keys())}

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": f"Enrollment failed: {str(e)}"}
        )

# Identify speakers based on uploaded audio files
@app.post("/speaker-ID/identify")
async def identify_speakers(request: Request):
    """
    Identify speakers in uploaded base64-encoded audio using embeddings
    previously stored via enrollment.
    
    Accepts a JSON body similar to:
    {
      "some_user_placeholder": [
        {"filename": "audio1.wav", "content": "<base64>"},
        {"filename": "audio2.wav", "content": "<base64>"}
      ]
    }

    Returns:
    {
      "audio1.wav": ["user_123", "user_456", ...],
      "audio2.wav": ["user_789", ...]
    }
    """
    if service is None:
        return JSONResponse(status_code=500, content={"error": "Service not initialized."})

    try:
        user_query_map = await request.json()

        audio_file_paths = []
        audio_filenames = []

        with tempfile.TemporaryDirectory() as tmpdir:
            for placeholder_user, audio_list in user_query_map.items():
                for entry in audio_list:
                    filename = entry.get("filename")
                    content_b64 = entry.get("content")

                    if not filename or not content_b64:
                        raise ValueError(f"Invalid entry under {placeholder_user}: missing filename or content.")

                    audio_bytes = base64.b64decode(content_b64)
                    temp_path = os.path.join(tmpdir, f"{uuid.uuid4()}_{filename}")
                    with open(temp_path, "wb") as f:
                        f.write(audio_bytes)

                    audio_file_paths.append(temp_path)
                    audio_filenames.append(filename)

            # Call identify on all query files
            top_k = 5
            match_lists = service.identify(audio_file_paths, top_k=top_k)

            # Format response: {filename: [matched_user_ids]}
            response = {
                filename: matches for filename, matches in zip(audio_filenames, match_lists)
            }

            return response

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": f"Identification failed: {str(e)}"}
        )


