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
from pydantic import BaseModel, Field

from nemo.collections.asr.models import EncDecSpeakerLabelModel
from transformers import WhisperProcessor, WhisperForConditionalGeneration
#from identification_service import Identification_Service #for Docker
from .identification_service import Identification_Service #for local test with uvicorn

# ===================================================================
# Pydantic Models for API Request/Response Validation & Documentation
# ===================================================================

# --- Common Models ---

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

# --- /extract_attributes Models (Enrollment) ---

# This model is for the response of the enrollment endpoint
class ExtractionResponse(BaseModel):
    """Defines the structure of the successful response from the /extract_attributes endpoint."""
    status: str
    enrolled_users: List[str]
    # Provides feedback on what was processed for each user
    extracted_attributes: Dict[str, List[FileAttributes]]

# --- /extract_query_attributes Models ---

class QueryAudioPayload(BaseModel):
    """Payload for the /extract_query_attributes endpoint."""
    audio_files: List[AudioContent] = Field(..., example=[{"filename": "query.wav", "content": "base64str..."}])

class QueryAttributes(BaseModel):
    """Holds the computed attributes and embedding for a single query file."""
    filename: str
    attributes: AttributeDetails
    embedding: List[float] # The computed embedding vector

class QueryAttributesResponse(BaseModel):
    """Defines the structure of the response from /extract_query_attributes."""
    status: str
    results: List[QueryAttributes]

# --- /identify Models ---

class IdentifyPayload(BaseModel):
    """Payload for the /identify endpoint. Takes pre-computed embeddings."""
    query_embeddings: List[List[float]] = Field(..., example=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    top_k: int = Field(default=5, ge=1)

class IdentifyResponse(BaseModel):
    """Response from the /identify endpoint."""
    status: str
    matches: List[List[str]] # A list of match-lists, one for each input embedding


# --- User Management Models ---

class UserIdPayload(BaseModel):
    """Payload for endpoints that operate on a user by ID."""
    user_id: str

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
    Extracts speaker attributes (e.g., gender, language) from audio files and save the speaker embedding in the chroma collection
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
            return ExtractionResponse(
                status="success",
                enrolled_users=list(payload.keys()),
                extracted_attributes=final_attributes
            )
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": f"Attribute extraction failed: {str(e)}"})


@app.post("/speaker-ID/extract_query_attributes", response_model=QueryAttributesResponse, tags=["Core Functionality"])
async def extract_query_attributes(payload: QueryAudioPayload):
    """
    Computes speaker embeddings and attributes for one or more *query* audio files.
    *** DOES NOT save to the Chroma collection. ***
    Returns the computed embeddings and attributes to the client.
    """
    if service is None:
        return JSONResponse(status_code=500, content={"error": "Service not initialized."})

    try:
        audio_file_paths = []
        original_filenames = []
        
        with tempfile.TemporaryDirectory() as tmpdir:
            for entry in payload.audio_files:
                audio_bytes = base64.b64decode(entry.content)
                temp_path = os.path.join(tmpdir, f"{uuid.uuid4()}_{entry.filename}")
                with open(temp_path, "wb") as f:
                    f.write(audio_bytes)
                audio_file_paths.append(temp_path)
                original_filenames.append(entry.filename)
            
            # Call the new service method
            extraction_results = service.compute_query_attributes(audio_file_paths)

            # Combine results with original filenames
            final_results = []
            for i, result in enumerate(extraction_results):
                final_results.append({
                    "filename": original_filenames[i],
                    "attributes": result.get("attributes"),
                    "embedding": result.get("embedding")
                })

            return QueryAttributesResponse(
                status="success",
                results=final_results
            )
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": f"Query attribute extraction failed: {str(e)}"})


@app.post("/speaker-ID/identify", response_model=IdentifyResponse, tags=["Core Functionality"])
async def identify_speakers_by_embedding(payload: IdentifyPayload):
    """
    Identify speakers by comparing pre-computed query embeddings
    against the enrolled user database.
    """
    if service is None:
        return JSONResponse(status_code=500, content={"error": "Service not initialized."})
    
    try:
        # Call the new service method that only takes embeddings
        match_lists = service.identify_by_embedding(
            query_embeddings=payload.query_embeddings,
            top_k=payload.top_k
        )
        
        return IdentifyResponse(
            status="success",
            matches=match_lists
        )
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": f"Identification failed: {str(e)}"})