"""
Script Name: endpoints.py

Description:

Key Components:

Usage:

Author: Lorenzo Concina
Date: 30/09/2025
"""
import os
import uuid
import base64
import tempfile
import torch
from typing import List, Dict
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from nemo.collections.asr.models import EncDecSpeakerLabelModel
from transformers import WhisperProcessor, WhisperForConditionalGeneration
#from identification_service import Identification_Service #for Docker
from .identification_service import Identification_Service #for local test with uvicorn

# ===================================================================
# Pydantic Models for API Request/Response Validation & Documentation
# ===================================================================

class UserIdPayload(BaseModel):
    """Payload for endpoints that operate on a user by ID."""
    user_id: str

class AudioContent(BaseModel):
    """Defines the structure for a single audio file payload."""
    filename: str
    content: str  # Base64 encoded audio content

class AttributeDetails(BaseModel):
    """Defines the structure of the extracted attributes."""
    gender: str
    language: str
    age: str

class FileAttributes(BaseModel):
    """Defines the structure for a filename and its attributes."""
    filename: str
    attributes: AttributeDetails

class ExtractionResponse(BaseModel):
    """Defines the structure of the successful response from the attribute extraction endpoint."""
    status: str
    enrolled_users: List[str]
    extracted_attributes: Dict[str, List[FileAttributes]]

# ===================================================================
# FastAPI Application Setup
# ===================================================================

app = FastAPI(
    title="Speaker Identification API",
    description="An API for enrolling and identifying speakers from audio.",
    version="1.0.0"
)

# --- Load the model and initialize the service singleton ---
TITANET_MODEL_DIR = "./embedding_model"
TITANET_MODEL_NAME = "titanet_large"
WHISPER_MODEL_DIR = "./whisper_model"  # <-- ADDED
WHISPER_MODEL_NAME = "openai/whisper-tiny"
CHROMA_CLIENT_PATH = "./enrolled_data/chroma"
COLLECTION_NAME = "speaker_embeddings" #default collection name

# Device selection: GPU if available, otherwise CPU. Allow env override.
DEVICE = os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# --- 1. Load Titanet Speaker Embedding Model ---
print("Loading Speaker Embedding model (Titanet)...")
try:
    os.makedirs(TITANET_MODEL_DIR, exist_ok=True)
    model_path = os.path.join(TITANET_MODEL_DIR, TITANET_MODEL_NAME + ".nemo")
    titanet_model = EncDecSpeakerLabelModel.restore_from(model_path, map_location=DEVICE)
except FileNotFoundError:
    print(f"Model file not found at {model_path}. Downloading...")
    titanet_model = EncDecSpeakerLabelModel.from_pretrained(model_name=TITANET_MODEL_NAME)
    titanet_model.save_to(model_path)
titanet_model.to(DEVICE)
titanet_model.freeze()
print("Titanet model loaded successfully.")

# --- 2. Load Whisper Language ID Model ---
print("Loading Language ID model (Whisper Tiny)...")
try:
    os.makedirs(WHISPER_MODEL_DIR, exist_ok=True)
    whisper_processor = WhisperProcessor.from_pretrained(WHISPER_MODEL_DIR)
    whisper_model = WhisperForConditionalGeneration.from_pretrained(WHISPER_MODEL_DIR).to(DEVICE)
except OSError: # OSError is raised if the directory doesn't contain the model files
    print(f"Whisper model not found in {WHISPER_MODEL_DIR}. Downloading...")
    whisper_processor = WhisperProcessor.from_pretrained(WHISPER_MODEL_NAME)
    whisper_model = WhisperForConditionalGeneration.from_pretrained(WHISPER_MODEL_NAME)
    
    # Save the model and processor to the local directory for next time
    whisper_processor.save_pretrained(WHISPER_MODEL_DIR)
    whisper_model.save_pretrained(WHISPER_MODEL_DIR)
    
    whisper_model.to(DEVICE)
whisper_model.eval()
print("Whisper model loaded successfully.")


# --- 3. Instantiate the Identification Service ---
try:
    service = Identification_Service(
        embedding_model=titanet_model,
        language_processor=whisper_processor,
        language_model=whisper_model,
        device=DEVICE,
        chroma_client=CHROMA_CLIENT_PATH,
        collection_name=COLLECTION_NAME
    )
except Exception as e:
    print(f"An error occurred while instantiating the Identification Service: {e}")
    service = None


# ===================================================================
# API Endpoints
# ===================================================================

@app.get("/speaker-ID/", tags=["General"])
def read_root():
    """Check if the service is up and running."""
    return {"message": "Speaker Identification Service is up and running"}

# --- User & Enrollment Management Endpoints ---

@app.get("/speaker-ID/users", tags=["User Management"])
async def list_users():
    """List all unique user IDs in the current active collection."""
    try:
        results = service._collection.get(include=["metadatas"])
        user_ids = sorted(list(set(meta["user_id"] for meta in results["metadatas"])))
        return {"users": user_ids}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.delete("/speaker-ID/user/delete", tags=["User Management"])
async def delete_user_embeddings(payload: UserIdPayload):
    """Delete all embeddings associated with a specific user ID from the active collection."""
    try:
        ids_to_delete = []
        # Note: Chroma's `where` filter is more efficient for this
        service._collection.delete(where={"user_id": payload.user_id})
        return {"status": "success", "message": f"All embeddings for user '{payload.user_id}' have been deleted."}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

# --- Core Functionality Endpoints ---

@app.post("/speaker-ID/extract_attributes", response_model=ExtractionResponse, tags=["Core Functionality"])
async def extract_attributes_users_json(payload: Dict[str, List[AudioContent]]):
    """
    Extracts speaker attributes (e.g., gender, language) from audio files.
    This endpoint does NOT enroll the speakers or store any embeddings.
    """
    if service is None:
        return JSONResponse(status_code=500, content={"error": "Service not initialized."})
    try:
        user_audio_path_map = {}
        temp_path_to_original_filename = {}
        with tempfile.TemporaryDirectory() as tmpdir:
            for user_id, audio_entries in payload.items():
                user_audio_path_map[user_id] = []
                for entry in audio_entries:
                    audio_bytes = base64.b64decode(entry.content)
                    temp_path = os.path.join(tmpdir, f"{uuid.uuid4()}_{entry.filename}")
                    with open(temp_path, "wb") as f:
                        f.write(audio_bytes)
                    user_audio_path_map[user_id].append(temp_path)
                    temp_path_to_original_filename[temp_path] = entry.filename
            
            extraction_results = service.extract_attributes(user_audio_path_map)
            
            final_attributes = {}
            for user_id, results_list in extraction_results.items():
                final_attributes[user_id] = []
                for result in results_list:
                    temp_path = result.get("filepath")
                    original_filename = temp_path_to_original_filename.get(temp_path, "unknown_file")
                    final_attributes[user_id].append({
                        "filename": original_filename,
                        "attributes": result.get("attributes")
                    })
            return {
                "status": "success",
                "enrolled_users": list(payload.keys()),
                "extracted_attributes": final_attributes
            }
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": f"Attribute extraction failed: {str(e)}"})


@app.post("/speaker-ID/identify", response_model=Dict[str, List[str]], tags=["Core Functionality"])
async def identify_speakers(payload: Dict[str, List[AudioContent]]):
    """
    Identify speakers from one or more audio files against the enrolled user database.
    """
    if service is None:
        return JSONResponse(status_code=500, content={"error": "Service not initialized."})
    try:
        audio_file_paths = []
        audio_filenames = []
        with tempfile.TemporaryDirectory() as tmpdir:
            # The user_id in the payload is just a placeholder to structure the request
            for _, audio_list in payload.items():
                for entry in audio_list:
                    audio_bytes = base64.b64decode(entry.content)
                    temp_path = os.path.join(tmpdir, f"{uuid.uuid4()}_{entry.filename}")
                    with open(temp_path, "wb") as f:
                        f.write(audio_bytes)
                    audio_file_paths.append(temp_path)
                    audio_filenames.append(entry.filename)
            
            top_k = 5
            match_lists = service.identify(audio_file_paths, top_k=top_k)
            
            response = {
                filename: matches for filename, matches in zip(audio_filenames, match_lists)
            }
            return response
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": f"Identification failed: {str(e)}"})