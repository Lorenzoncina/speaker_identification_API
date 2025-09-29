"""
Script Name: endpoints.py

Description:

Key Components:

Usage:

Author: Lorenzo Concina
Date: 21/07/2025
"""
import os
import uuid
import shutil
import base64
import tempfile
import torch
from typing import List, Dict
from fastapi import FastAPI, UploadFile, File, Form, Request
from fastapi.responses import JSONResponse

from nemo.collections.asr.models import EncDecSpeakerLabelModel
from .identification_service import Identification_Service


app = FastAPI()

# Load the model and initialize the service singleton
MODEL_DIR = "./embedding_model" 
MODEL_NAME = "titanet_large" 
CHROMA_CLIENT = "./enrolled_data/chroma"
COLLECTION_NAME = "speaker_embeddings" #default collection name for the first one created
DEVICE = "cuda"

# Device selection: GPU if available, otherwise CPU. Allow env override.
DEVICE = os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# --- Load Model ---
try:
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, MODEL_NAME + ".nemo")
    model = EncDecSpeakerLabelModel.restore_from(model_path, map_location=DEVICE)
except FileNotFoundError:
    print(f"Model file not found at {model_path}. Downloading from NGC...")
    model = EncDecSpeakerLabelModel.from_pretrained(model_name=MODEL_NAME)
    model.save_to(model_path)

model.to(DEVICE)
model.freeze()

#instantiate the Identification Service
try:
    service = Identification_Service(model, DEVICE, CHROMA_CLIENT, COLLECTION_NAME)
except:
    print("An error occurred while instantiating the Identification Service")

#Test connection endpoint
@app.get("/speaker-ID/")
def read_root():
    return {"message": "Speaker Diarization Service is up and running"}

@app.post("/speaker-ID/collection/create")
async def create_collection(request: Request):
    """
    Create a new Chroma collection.
    Expected payload:
    {
        "name": "collection_name"
    }
    """
    try:
        body = await request.json()
        name = body.get("name")
        if not name:
            return JSONResponse(status_code=400, content={"error": "Missing 'name' in request body."})
        service._chroma_client.get_or_create_collection(name=name)
        return {"status": "success", "message": f"Collection '{name}' created or already exists."}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

# Delete a Chroma Collection by name
@app.delete("/speaker-ID/collection/delete")
async def delete_collection(request: Request):
    """
    Delete a collection by name.
    Expected payload:
    {
        "name": "collection_name"
    }
    """
    try:
        body = await request.json()
        name = body.get("name")
        if not name:
            return JSONResponse(status_code=400, content={"error": "Missing 'name' in request body."})
        service._chroma_client.delete_collection(name=name)
        return {"status": "success", "message": f"Collection '{name}' deleted."}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/speaker-ID/collection/switch")
async def switch_collection(request: Request):
    """
    Switch to a different Chroma collection.
    Expected payload:
    {
        "name": "collection_name"
    }
    """
    try:
        body = await request.json()
        name = body.get("name")
        if not name:
            return JSONResponse(status_code=400, content={"error": "Missing 'name' in request body."})
        service._collection = service._chroma_client.get_or_create_collection(name=name)
        return {"status": "success", "message": f"Switched to collection '{name}'."}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.get("/speaker-ID/collection/current")
def current_collection():
    """
    Get the current active Chroma Collection name to check wich one is currently being used.
    """
    return {"active_collection": service.get_active_collection_name()}

@app.get("/speaker-ID/collection/list")
async def list_collections():
    """
    List all available Chroma collections.
    """
    try:
        collections = service._chroma_client.list_collections()
        return {"collections": [col.name for col in collections]}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.get("/speaker-ID/users")
async def list_users():
    """
    List all unique user IDs in the current collection.
    """
    try:
        results = service._collection.get(include=["metadatas"])
        user_ids = set(meta["user_id"] for meta in results["metadatas"])
        return {"users": list(user_ids)}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.delete("/speaker-ID/user/delete")
async def delete_user_embeddings(request: Request):
    """
    Delete all embeddings associated with a specific user ID.
    """
    try:
        body = await request.json()
        userid = body.get("user_id")
        if not userid:
            return JSONResponse(status_code=400, content={"error": "Missing 'name' in request body."})
        
        ids_to_delete = []
        results = service._collection.get(include=["metadatas"])
        for idx, meta in enumerate(results["metadatas"]):
            if meta["user_id"] == userid:
                ids_to_delete.append(results["ids"][idx])
        service._collection.delete(ids=ids_to_delete)
        return {"status": "success", "deleted_embeddings": len(ids_to_delete)}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


#Enroll users into the Chroma Collection
@app.post("/speaker-ID/extract_attributes")
async def extract_attributes_users_json(request: Request):
    """
    Enroll users using a JSON body where audio content is base64-encoded.
    This also extracts and returns additional audio attributes.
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
        user_audio_map_json = await request.json()
        user_audio_path_map = {}
        # This mapping is needed to return original filenames to the client
        temp_path_to_original_filename = {}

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
                    temp_path_to_original_filename[temp_path] = filename

            # Enroll users and capture the returned attributes
            enrollment_results = service.extract_attributes(user_audio_path_map)

            # Re-map temporary file paths back to original filenames for the response
            final_attributes = {}
            for user_id, results_list in enrollment_results.items():
                final_attributes[user_id] = []
                for result in results_list:
                    temp_path = result.get("filepath")
                    original_filename = temp_path_to_original_filename.get(temp_path, "unknown_file")
                    final_attributes[user_id].append({
                        "filename": original_filename,
                        "attributes": result.get("attributes")
                    })

            # Return a more detailed success response
            return {
                "status": "success",
                "enrolled_users": list(user_audio_map_json.keys()),
                "extracted_attributes": final_attributes
            }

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


