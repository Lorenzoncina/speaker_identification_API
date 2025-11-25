"""
Script Name: endpoints.py

Description: FastAPI endpoints for Speaker Identification.

Author: Lorenzo Concina
Date: 25/11/2025
"""
import os
import uuid
import base64
import tempfile
import torch
from typing import List, Dict
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from nemo.collections.asr.models import EncDecSpeakerLabelModel
from transformers import WhisperProcessor, WhisperForConditionalGeneration
# from identification_service import Identification_Service #for Docker
from .identification_service import Identification_Service #for local test

# ===================================================================
# Pydantic Models
# ===================================================================

class AudioContent(BaseModel):
    filename: str
    content: str  # Base64 encoded audio

class AttributeDetails(BaseModel):
    gender: str
    language: str
    age: str

class FileAttributes(BaseModel):
    """
    Now includes the 'id' field, which is the unique key in ChromaDB.
    """
    id: str
    filename: str
    attributes: AttributeDetails

# --- /extract_attributes Models ---

class ExtractionResponse(BaseModel):
    status: str
    enrolled_users: List[str]
    # Returns map of User ID -> List of their files (with generated IDs and attributes)
    extracted_attributes: Dict[str, List[FileAttributes]]

# --- /identify Models ---

class IdentifyPayload(BaseModel):
    """
    Now takes IDs of previously enrolled files, not raw embeddings.
    """
    query_ids: List[str] = Field(..., example=["550e8400-e29b-41d4-a716-446655440000"])
    top_k: int = Field(default=5, ge=1)

class IdentificationResult(BaseModel):
    query_id: str
    matches: List[str] # List of user_ids found

class IdentifyResponse(BaseModel):
    status: str
    results: List[IdentificationResult]

class UserIdPayload(BaseModel):
    user_id: str

# ===================================================================
# FastAPI App & Model Loading
# ===================================================================

app = FastAPI(
    title="Speaker Identification API",
    description="API for enrolling files and identifying speakers via ID.",
    version="2.0.0"
)

TITANET_MODEL_DIR = "./embedding_model"
TITANET_MODEL_NAME = "titanet_large"
WHISPER_MODEL_DIR = "./whisper_model"
WHISPER_MODEL_NAME = "openai/whisper-tiny"
CHROMA_CLIENT_PATH = "./enrolled_data/chroma"
COLLECTION_NAME = "speaker_embeddings"

DEVICE = os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# 1. Load Titanet
print("Loading Titanet...")
try:
    os.makedirs(TITANET_MODEL_DIR, exist_ok=True)
    model_path = os.path.join(TITANET_MODEL_DIR, TITANET_MODEL_NAME + ".nemo")
    titanet_model = EncDecSpeakerLabelModel.restore_from(model_path, map_location=DEVICE)
except FileNotFoundError:
    titanet_model = EncDecSpeakerLabelModel.from_pretrained(model_name=TITANET_MODEL_NAME)
    titanet_model.save_to(model_path)
titanet_model.to(DEVICE)
titanet_model.freeze()

# 2. Load Whisper
print("Loading Whisper...")
try:
    os.makedirs(WHISPER_MODEL_DIR, exist_ok=True)
    whisper_processor = WhisperProcessor.from_pretrained(WHISPER_MODEL_DIR)
    whisper_model = WhisperForConditionalGeneration.from_pretrained(WHISPER_MODEL_DIR).to(DEVICE)
except OSError:
    whisper_processor = WhisperProcessor.from_pretrained(WHISPER_MODEL_NAME)
    whisper_model = WhisperForConditionalGeneration.from_pretrained(WHISPER_MODEL_NAME)
    whisper_processor.save_pretrained(WHISPER_MODEL_DIR)
    whisper_model.save_pretrained(WHISPER_MODEL_DIR)
    whisper_model.to(DEVICE)
whisper_model.eval()

# 3. Instantiate Service
service = Identification_Service(
    embedding_model=titanet_model,
    language_processor=whisper_processor,
    language_model=whisper_model,
    device=DEVICE,
    chroma_client=CHROMA_CLIENT_PATH,
    collection_name=COLLECTION_NAME
)

# ===================================================================
# API Endpoints
# ===================================================================

@app.get("/speaker-ID/", tags=["General"])
def read_root():
    return {"message": "Service is running"}

@app.get("/speaker-ID/users", tags=["User Management"])
async def list_users():
    try:
        results = service._collection.get(include=["metadatas"])
        user_ids = sorted(list(set(meta["user_id"] for meta in results["metadatas"])))
        return {"users": user_ids}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.delete("/speaker-ID/user/delete", tags=["User Management"])
async def delete_user_embeddings(payload: UserIdPayload):
    try:
        service._collection.delete(where={"user_id": payload.user_id})
        return {"status": "success", "message": f"Deleted user {payload.user_id}"}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

# --- Core Endpoints ---

@app.post("/speaker-ID/extract_attributes", response_model=ExtractionResponse, tags=["Core Functionality"])
async def extract_attributes(payload: Dict[str, List[AudioContent]]):
    """
    Uploads audio files, computes embeddings, and saves them to ChromaDB.
    Returns the extracted attributes AND the new 'id' for each file.
    """
    if not service:
        return JSONResponse(status_code=500, content={"error": "Service not initialized."})
    
    try:
        user_audio_path_map = {}
        temp_path_to_filename = {}
        
        with tempfile.TemporaryDirectory() as tmpdir:
            # Save Base64 to temp files
            for user_id, audio_entries in payload.items():
                user_audio_path_map[user_id] = []
                for entry in audio_entries:
                    audio_bytes = base64.b64decode(entry.content)
                    # Create unique temp file
                    temp_path = os.path.join(tmpdir, f"{uuid.uuid4()}_{entry.filename}")
                    with open(temp_path, "wb") as f:
                        f.write(audio_bytes)
                    user_audio_path_map[user_id].append(temp_path)
                    temp_path_to_filename[temp_path] = entry.filename
            
            # Process via Service
            extraction_results = service.extract_attributes(user_audio_path_map)
            
            # Map results to response model
            final_attributes = {}
            for user_id, results_list in extraction_results.items():
                final_attributes[user_id] = []
                for result in results_list:
                    temp_path = result.get("filepath")
                    orig_name = temp_path_to_filename.get(temp_path, "unknown")
                    
                    final_attributes[user_id].append({
                        "id": result.get("id"), # Return the ID generated by service
                        "filename": orig_name,
                        "attributes": result.get("attributes")
                    })

            return ExtractionResponse(
                status="success",
                enrolled_users=list(payload.keys()),
                extracted_attributes=final_attributes
            )
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": f"Extraction failed: {str(e)}"})

@app.post("/speaker-ID/identify", response_model=IdentifyResponse, tags=["Core Functionality"])
async def identify_speakers(payload: IdentifyPayload):
    """
    Identify speakers by passing the ID of an already enrolled/uploaded file.
    The service retrieves the embedding for that ID and queries the database.
    """
    if not service:
        return JSONResponse(status_code=500, content={"error": "Service not initialized."})
    
    try:
        # Call service with list of IDs
        match_results = service.identify_by_id(
            query_ids=payload.query_ids,
            top_k=payload.top_k
        )
        
        return IdentifyResponse(
            status="success",
            results=match_results
        )
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": f"Identification failed: {str(e)}"})