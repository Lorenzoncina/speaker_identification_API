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
import json
import shutil
from datetime import datetime
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, Request, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from nemo.collections.asr.models import EncDecSpeakerLabelModel
from transformers import WhisperProcessor, WhisperForConditionalGeneration
# from identification_service import Identification_Service #for Docker
from .identification_service import Identification_Service #for local test

# ===================================================================
# Pydantic Models
# ===================================================================

class AttributeType(BaseModel):
    name: str
    entry_type: str = "natural_person"
    data_type: str = "string"

class IamiAttribute(BaseModel):
    type: AttributeType
    values: List[Any]
    confidences: List[float] = [1.0]
    source: Dict = {}
    notes: str = ""

class Relationship(BaseModel):
    source_entry_id: str
    target_entry_id: str
    relationship_type: str
    metadata: Dict = {}

class Entry(BaseModel):
    id: str
    collection: str = "natural_person"
    attributes: List[IamiAttribute]
    relationships: List[Relationship] = []
    collection_db_entry_id: Optional[str] = None # The ChromaDB ID
    enrollment_timestamp: str
    enrollment_operator: str = "system"
    session_id: Optional[str] = None
    case_id: Optional[str] = None
    group_id: Optional[str] = None

class IamiExtractionResponse(BaseModel):
    entries: List[Entry]
    debug_info: Dict = {}
    case_id: Optional[str] = None
    session_id: Optional[str] = None
    request_id: Optional[str] = None
    timestamp: str
    success: bool
    message: str

# Model for parsing the 'request_data' JSON string
class AudioRequestData(BaseModel):
    case_id: Optional[str] = None
    session_id: Optional[str] = None
    request_id: Optional[str] = None
    timestamp: Optional[str] = None
    metadata: Optional[Dict] = None
    return_debug_info: bool = False
    # We ignore 'audios' list inside here for logic, as we process the actual file uploads

# ===================================================================
# Identify & User Management Models
# ===================================================================

class IdentifyPayload(BaseModel):
    query_ids: List[str]
    top_k: int = 5

class IdentificationResult(BaseModel):
    query_id: str
    matches: List[str]

class IdentifyResponse(BaseModel):
    status: str
    results: List[Dict[str, Any]] # Using Dict to allow flexibility from service return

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
# Helper Functions
# ===================================================================

def map_attributes_to_iami_format(internal_attributes: Dict) -> List[IamiAttribute]:
    """
    Converts the flat dictionary from identification_service 
    (e.g., {'language': 'en', 'gender': 'unavailable'})
    into the verbose IAMI list format.
    #TODo for each attribute, we should also provude the confidence score. For now they are hardcoded fixed values just to test the integration.
    """
    iami_attributes = []
    
    # Map Language
    if "language" in internal_attributes:
        iami_attributes.append(IamiAttribute(
            type=AttributeType(name="language", data_type="string"),
            values=[internal_attributes["language"]],
            confidences=[0.9] # Placeholder confidence
        ))
        
    # Map Gender
    if "gender" in internal_attributes:
        iami_attributes.append(IamiAttribute(
            type=AttributeType(name="gender", data_type="string"),
            values=[internal_attributes["gender"]],
            confidences=[0] # Placeholder confidence
        ))
    
    # Map Age
    if "age" in internal_attributes:
        iami_attributes.append(IamiAttribute(
            type=AttributeType(name="age", data_type="string"),
            values=[internal_attributes["age"]],
            confidences=[0] # Placeholder confidence
        ))
        
    return iami_attributes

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

@app.post("/speaker-ID/extract_attributes", response_model=IamiExtractionResponse, tags=["Core Functionality"])
async def extract_attributes(
    audios: List[UploadFile] = File(...),
    request_data: str = Form(...)
):
    """
    IAMI Compliant Endpoint.
    Accepts multipart/form-data with binary files and a JSON string.
    """
    if not service:
        return JSONResponse(status_code=500, content={"error": "Service not initialized."})
    
    # 1. Parse the request_data JSON string
    try:
        req_data_dict = json.loads(request_data)
        req_model = AudioRequestData(**req_data_dict)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Invalid JSON in request_data: {str(e)}")

    # Use case_id as the grouping key for the speaker (User ID)
    # If case_id is missing, we generate a random session ID to group these files
    user_id_key = req_model.case_id if req_model.case_id else f"session_{uuid.uuid4()}"

    entries_output = []
    
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            user_audio_path_map = {user_id_key: []}
            
            # 2. Save UploadFiles to disk
            for audio_file in audios:
                # Sanitize filename
                safe_filename = os.path.basename(audio_file.filename)
                temp_path = os.path.join(tmpdir, safe_filename)
                
                with open(temp_path, "wb") as buffer:
                    shutil.copyfileobj(audio_file.file, buffer)
                
                user_audio_path_map[user_id_key].append(temp_path)
            
            # 3. Call the Logic Service
            # Returns: Dict[user_id, List[{id, filepath, attributes}]]
            extraction_results = service.extract_attributes(user_audio_path_map)
            
            # 4. Map Service Results to IAMI Response Structure
            current_time_str = datetime.utcnow().isoformat()
            
            if user_id_key in extraction_results:
                for result_item in extraction_results[user_id_key]:
                    
                    # Convert internal flat attributes to IAMI complex attributes
                    converted_attrs = map_attributes_to_iami_format(result_item["attributes"])
                    
                    # Create the Entry object
                    entry = Entry(
                        id=str(uuid.uuid4()), # ID of this response object
                        collection="natural_person",
                        attributes=converted_attrs,
                        relationships=[], # No relationships logic defined yet
                        collection_db_entry_id=result_item["id"], # The ChromaDB UUID
                        enrollment_timestamp=current_time_str,
                        session_id=req_model.session_id,
                        case_id=req_model.case_id,
                        group_id=user_id_key # Maps to the user grouping
                    )
                    entries_output.append(entry)

        # 5. Construct Final Response
        return IamiExtractionResponse(
            entries=entries_output,
            debug_info={"processed_files": len(audios)},
            case_id=req_model.case_id,
            session_id=req_model.session_id,
            request_id=req_model.request_id,
            timestamp=datetime.utcnow().isoformat(),
            success=True,
            message="Audio attributes extracted and speaker enrolled successfully."
        )

    except Exception as e:
        # Return a valid response structure even on failure, with success=False
        return IamiExtractionResponse(
            entries=[],
            timestamp=datetime.utcnow().isoformat(),
            success=False,
            message=f"Processing failed: {str(e)}",
            request_id=req_model.request_id
        )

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