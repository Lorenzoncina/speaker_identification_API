"""
Script Name: endpoints.py
Description: FastAPI endpoints for Speaker Identification (IAMI Compliant with Enroll/Probe logic).
Author: Lorenzo Concina
Date: 10/12/2025
"""
import os
import re
import uuid
import json
import time
import shutil
import asyncio
import tempfile
import threading
import torch
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime
from typing import List, Dict, Any, Optional, Annotated
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from nemo.collections.asr.models import EncDecSpeakerLabelModel
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2FeatureExtractor
from identification_service import Identification_Service, AgeProbe, generate_entry_id #for Docker
#from .identification_service import Identification_Service, AgeProbe, generate_entry_id #for local test

# ===================================================================
# IAMI Attribute Extraction endpoints Models  
# ===================================================================

class AttributeType(BaseModel):
    name: str
    entry_type: str = "voice_recording"
    data_type: str = "string"

class TimeInterval(BaseModel):
    start_frame: int = 0
    end_frame: int = -1          # -1 = to end of file
    start: Optional[str] = None
    end: Optional[str] = None

class AudioSource(BaseModel):
    media_id: str
    media_type: str = "audio"
    time_interval: TimeInterval = Field(default_factory=TimeInterval)

class IamiAttribute(BaseModel):
    type: AttributeType
    values: List[Any]
    confidences: List[float] = [1.0]
    source: Optional[AudioSource] = None
    notes: str = ""

class Relationship(BaseModel):
    source_entry_id: str
    target_entry_id: str
    relationship_type: str
    metadata: Dict = {}

class Entry(BaseModel):
    id: str
    # These entries describe an audio recording, so the IAMI collection is voice_recording:
    # language / gender / age are attributes of the recording, not of a natural_person
    collection: str = "voice_recording"
    attributes: List[IamiAttribute]
    relationships: List[Relationship] = []
    collection_db_entry_id: Optional[str] = None
    enrollment_timestamp: str
    enrollment_operator: str = "system"
    session_id: Optional[str] = None
    case_id: Optional[str] = None
    group_id: Optional[str] = None

class AudioRequestData(BaseModel):
    case_id: Optional[str] = None
    session_id: Optional[str] = None
    request_id: Optional[str] = None
    timestamp: Optional[str] = None
    metadata: Optional[Dict] = None
    return_debug_info: bool = False

class IamiExtractionResponse(BaseModel):
    entries: List[Entry]
    debug_info: Dict = {}
    status: str = "complete"                 # "processing" | "complete" | "failed"
    error: Optional[str] = None              # populated only when status == "failed"
    progress: Optional[Dict] = None          # { processed_files, total_files, percent } while processing
    case_id: Optional[str] = None
    session_id: Optional[str] = None
    request_id: Optional[str] = None
    timestamp: str
    success: bool
    message: str

# ===================================================================
# IAMI Identify Endpoint Models
# ===================================================================

class ProbeEntity(BaseModel):
    id: str                                      # the IAMI entry id: what identification resolves
    collection_db_entry_id: Optional[str] = None # source attribution; accepted as a fallback id
    collection: Optional[str] = None
    attributes: Optional[List[Any]] = None
    
class ProbeSubgraph(BaseModel):
    anchor_entry_id: str
    entities: List[ProbeEntity]

class IdentifyRequest(BaseModel):
    case_id: Optional[str] = None
    session_id: Optional[str] = None
    request_id: Optional[str] = None
    timestamp: Optional[str] = None
    metadata: Optional[Dict] = None
    probe: ProbeSubgraph
    max_results: int = 5
    threshold: Optional[float] = None
    comparison_algorithms: Optional[Dict] = None

class MatchResult(BaseModel):
    final_score: float
    candidate_entry: Entry
    reasoning: List[str] = []

class IdentifyResponse(BaseModel):
    matches: List[MatchResult]
    debug_info: Dict = {}
    case_id: Optional[str] = None
    session_id: Optional[str] = None
    request_id: Optional[str] = None
    timestamp: str
    success: bool
    message: str

# ===================================================================
# IAMI Promotion Endpoint Models
# ===================================================================

class PromoteRequest(BaseModel):
    ids: List[str]                          # entry ids ("id") or ChromaDB ids ("collection_db_entry_id")
    case_id: Optional[str] = None
    session_id: Optional[str] = None
    request_id: Optional[str] = None
    timestamp: Optional[str] = None
    metadata: Optional[Dict] = None

class PromoteResponse(BaseModel):
    promoted: List[str] = []
    already_enrolled: List[str] = []
    not_found: List[str] = []
    case_id: Optional[str] = None
    session_id: Optional[str] = None
    request_id: Optional[str] = None
    timestamp: str
    success: bool
    message: str

# ===================================================================
# User Management Endpoint Models
# ===================================================================

class StoredEntry(BaseModel):
    user_id: Optional[str] = None       # internal speaker label, what /user/delete removes
    media_id: Optional[str] = None      # the audio file the entry was extracted from
    data_type: str = "probe"            # "probe" or "enroll"

class UsersResponse(BaseModel):
    users: List[StoredEntry] = []

class DeleteRequest(BaseModel):
    """Exactly one of these identifies what to delete."""
    user_id: Optional[str] = None       # every entry carrying this internal speaker label
    ids: Optional[List[str]] = None     # entry ids ("id") or ChromaDB ids ("collection_db_entry_id")
    request_id: Optional[str] = None    # every entry produced by one extraction call

class DeleteResponse(BaseModel):
    deleted: List[str] = []             # ChromaDB ids actually removed
    not_found: List[str] = []           # ids that matched nothing
    status: str
    message: str


# ===================================================================
# CONSTANTS & DEFAULTS
# ===================================================================

# This string will appear in the Swagger UI text box by default
DEFAULT_AUDIO_REQUEST_JSON = json.dumps({
    "case_id": "string",
    "session_id": "string",
    "request_id": "string",
    "timestamp": "2025-01-01T12:00:00Z",
    "metadata": {},
    "return_debug_info": False
}, indent=2)

# Uploads for a running extraction job are staged in a temp directory with this prefix
EXTRACTION_WORKDIR_PREFIX = "extraction_"

# ===================================================================
# FastAPI App & Model Loading
# ===================================================================

def clear_orphaned_workdirs() -> None:
    """
    Removes extraction workdirs left behind by a previous process.

    Jobs live in this process's memory, so any workdir present at startup belongs to a job that was
    interrupted by a restart or a crash and can never be resumed. Audio uploads can be hundreds of MB,
    so they would otherwise pile up. Safe because gunicorn_conf.py runs a single worker.
    """
    temp_root = tempfile.gettempdir()
    for name in os.listdir(temp_root):
        if name.startswith(EXTRACTION_WORKDIR_PREFIX):
            shutil.rmtree(os.path.join(temp_root, name), ignore_errors=True)
            print(f"Removed orphaned extraction workdir: {name}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    clear_orphaned_workdirs()
    yield


app = FastAPI(title="Speaker Identification API", version="2.2.0", lifespan=lifespan)

TITANET_MODEL_DIR = "./embedding_model"
TITANET_MODEL_NAME = "titanet_large"
WHISPER_MODEL_DIR = "./whisper_model"
WHISPER_MODEL_NAME = "openai/whisper-tiny"
GENDER_MODEL_DIR = "./gender_model"
GENDER_MODEL_NAME = "prithivMLmods/Common-Voice-Gender-Detection"
AGE_MODEL_DIR = "./age_model"
AGE_MODEL_NAME = "age_probe.pt"

CHROMA_CLIENT_PATH = "./enrolled_data/chroma"
COLLECTION_NAME = "speaker_embeddings"

DEVICE = os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# 1. Load Titanet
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

# 3. Load Gender Model
try:
    os.makedirs(GENDER_MODEL_DIR, exist_ok=True)
    gender_processor = Wav2Vec2FeatureExtractor.from_pretrained(GENDER_MODEL_DIR)
    gender_model = Wav2Vec2ForSequenceClassification.from_pretrained(GENDER_MODEL_DIR).to(DEVICE)
except OSError:
    gender_processor = Wav2Vec2FeatureExtractor.from_pretrained(GENDER_MODEL_NAME)
    gender_model = Wav2Vec2ForSequenceClassification.from_pretrained(GENDER_MODEL_NAME)
    gender_processor.save_pretrained(GENDER_MODEL_DIR)
    gender_model.save_pretrained(GENDER_MODEL_DIR)
    gender_model.to(DEVICE)
gender_model.eval()

# 4. Load Age extimation Model
try:
    # input_dim=384 for Whisper-Tiny, num_classes=4 for the 4 age bins
    age_model = AgeProbe(input_dim=384, num_classes=4) 
    age_weights_path = os.path.join(AGE_MODEL_DIR, AGE_MODEL_NAME)
    age_model.load_state_dict(torch.load(age_weights_path, map_location=DEVICE))
    age_model.to(DEVICE).eval()
    print(f"Age model loaded successfully from {age_weights_path}")
except Exception as e:
    print(f"Failed to load Age model: {e}")
    age_model = None

# 5. Instantiate Service
service = Identification_Service(
    embedding_model=titanet_model,
    language_processor=whisper_processor,
    language_model=whisper_model,
    gender_processor=gender_processor,
    gender_model=gender_model,
    age_model=age_model,
    device=DEVICE,
    chroma_client=CHROMA_CLIENT_PATH,
    collection_name=COLLECTION_NAME
)

# ===================================================================
# Extraction Jobs (async processing + polling)
# ===================================================================

# How long POST /extract_attributes waits for a job before answering 202 and letting the client poll
EXTRACTION_WAIT_SECONDS = float(os.environ.get("EXTRACTION_WAIT_SECONDS", "10"))

# Finished jobs are kept in memory so they can still be polled, then removed
JOB_RETENTION_SECONDS = float(os.environ.get("JOB_RETENTION_SECONDS", "3600"))
MAX_FINISHED_JOBS = 500

# Jobs live in this process only, which is safe because gunicorn_conf.py runs a single worker.
# With more than one worker a POST and its polls could land on different processes: keep workers = 1.
_jobs: Dict[str, Dict[str, Any]] = {}
_jobs_lock = threading.Lock()

# one extraction at a time: the models sit on a singledevice, parallel inference would only contend
_extraction_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="extraction")


def _evict_old_jobs() -> None:
    """Drops finished jobs that are too old or too many. Caller must hold _jobs_lock."""
    now = time.time()
    finished = [(rid, job) for rid, job in _jobs.items() if job["status"] != "processing"]

    for request_id, job in finished:
        if now - job["finished_at"] > JOB_RETENTION_SECONDS:
            del _jobs[request_id]

    still_finished = sorted(
        ((rid, job) for rid, job in _jobs.items() if job["status"] != "processing"),
        key=lambda item: item[1]["finished_at"]
    )
    for request_id, _ in still_finished[:max(0, len(still_finished) - MAX_FINISHED_JOBS)]:
        del _jobs[request_id]


def _register_job(request_id: str, case_id: str = None, session_id: str = None,
                  total_files: int = 0) -> None:
    """
    Reserves request_id for a new job. Raises HTTPException(409) if it is already taken, either by a
    job in this process or by entries a previous run already stored in ChromaDB.

    case_id/session_id are kept so that polling can echo them back, and progress starts at zero out of
    total_files so a client polling a single long file still sees the denominator instead of null.
    """
    if service and service.get_entries_by_request_id(request_id):
        raise HTTPException(
            status_code=409,
            detail=f"request_id '{request_id}' has already been used. Send a new one."
        )

    with _jobs_lock:
        _evict_old_jobs()
        if request_id in _jobs:
            raise HTTPException(
                status_code=409,
                detail=f"request_id '{request_id}' has already been used. Send a new one."
            )
        _jobs[request_id] = {
            "status": "processing",
            "result": None,
            "error": None,
            "progress": {"processed_files": 0, "total_files": total_files, "percent": 0.0},
            "case_id": case_id,
            "session_id": session_id,
            "created_at": time.time(),
            "finished_at": None
        }


def _update_job(request_id: str, **changes) -> None:
    with _jobs_lock:
        job = _jobs.get(request_id)
        if job:
            job.update(changes)


def _get_job(request_id: str) -> Optional[Dict[str, Any]]:
    with _jobs_lock:
        job = _jobs.get(request_id)
        return dict(job) if job else None


# ===================================================================
# Helper Functions
# ===================================================================

def seconds_to_timecode(total_seconds: float) -> str:
    """
    Formats a number of seconds as HH:MM:SS, the format the IAMI clients expect in time_interval.
    Truncated to whole seconds, so a 12.5s file ends at "00:00:12".
    """
    whole_seconds = int(total_seconds)
    hours, remainder = divmod(whole_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def build_audio_source(media_id: str, duration_seconds: Optional[float]) -> AudioSource:
    """
    Builds the source of an attribute: which media it came from, and which part of it.
    The whole file is analysed, so the interval spans 00:00:00 -> duration. When the duration is
    unknown (an audio file that could not be read, or an entry stored before it was recorded),
    start and end are left null rather than invented.
    """
    time_interval = TimeInterval()
    if duration_seconds:
        time_interval = TimeInterval(
            start=seconds_to_timecode(0),
            end=seconds_to_timecode(duration_seconds)
        )

    return AudioSource(media_id=media_id, time_interval=time_interval)


# Age is reported as an IAMI "interval" attribute, whose values are closed "lower-upper" ranges.
# Bins stored before that was the case are mapped onto one; anything else is not an interval at all.
LEGACY_AGE_INTERVALS = {"60+": "60-99"}
AGE_INTERVAL_PATTERN = re.compile(r"^\d+-\d+$")


def age_as_interval(value: Any) -> Optional[str]:
    """
    Normalises a stored age label to the IAMI interval format "lower-upper".

    Returns None when the value cannot be expressed as an interval, which happens when the estimate
    failed ("unavailable"). The caller then leaves the attribute out entirely, rather than declaring
    data_type 'interval' and sending something that is not one.
    """
    normalised = LEGACY_AGE_INTERVALS.get(str(value), str(value))
    return normalised if AGE_INTERVAL_PATTERN.match(normalised) else None


def media_id_from_metadata(metadata: Dict) -> Optional[str]:
    """
    Returns the name of the audio file an entry was extracted from, as stored in the Chroma metadata.
    Falls back to the temp path basename for records written before original_filename was persisted.
    """
    original_filename = metadata.get("original_filename")
    if original_filename:
        return original_filename

    audio_file = metadata.get("audio_file")
    return os.path.basename(audio_file) if audio_file else None


def map_attributes_to_iami_format(internal_attributes: Dict, media_id: Optional[str] = None) -> List[IamiAttribute]:
    """
    Converts flat dictionary (from Chroma metadata) to IAMI format.

    Parameters:
    - media_id: Name of the audio file the attributes come from. Attached to every attribute as its
                source. Left out (source stays None) when the media is unknown.
    """
    # The whole file is analysed, so every attribute shares the same source and time interval
    source = build_audio_source(media_id, internal_attributes.get("duration_seconds")) if media_id else None

    iami_attributes = []
    
    if "language" in internal_attributes:
        iami_attributes.append(IamiAttribute(
            type=AttributeType(name="language", data_type="string"),
            values=[internal_attributes["language"]],
            confidences=[internal_attributes.get("language_confidence", 1.0)],
            source=source
        ))
    if "gender" in internal_attributes:
        iami_attributes.append(IamiAttribute(
            type=AttributeType(name="gender", data_type="string"),
            values=[str(internal_attributes["gender"]).capitalize()],
            confidences=[internal_attributes.get("gender_confidence", 1.0)],
            source=source
        ))
    age_interval = age_as_interval(internal_attributes.get("age")) if "age" in internal_attributes else None
    if age_interval:
        iami_attributes.append(IamiAttribute(
            type=AttributeType(name="age", data_type="interval"),
            values=[age_interval],
            confidences=[internal_attributes.get("age_confidence", 1.0)],
            source=source
        ))
    return iami_attributes


def build_entry_from_metadata(chroma_id: str, metadata: Dict) -> Entry:
    """
    Rebuilds an IAMI Entry from a record previously stored in the Chroma collection.
    entry_id and enrollment_timestamp are read back from the metadata, so the Entry is identical to
    the one returned when the audio was first processed (older records without them get fresh values).
    """
    return Entry(
        id=metadata.get("entry_id") or generate_entry_id(),
        collection="voice_recording",
        attributes=map_attributes_to_iami_format(metadata, media_id=media_id_from_metadata(metadata)),
        collection_db_entry_id=chroma_id,           # The ChromaDB Vector ID
        enrollment_timestamp=metadata.get("enrollment_timestamp") or datetime.utcnow().isoformat(),
        session_id=metadata.get("session_id") or None,
        case_id=metadata.get("case_id") or None,
        group_id=media_id_from_metadata(metadata)      
    )


def _run_extraction(req_model: AudioRequestData, audio_paths: Dict[str, List[str]],
                    original_filenames: Dict[str, str], data_type: str,
                    progress_callback=None) -> IamiExtractionResponse:
    """
    Does the actual extraction. Blocking (librosa + torch), so it must never run on the event loop:
    it is called from the extraction worker thread.
    """
    entries_output = []

    # --- CALL SERVICE WITH data_type, session_id AND request_id ---
    # request_id is stored in the Chroma metadata so these entries can be retrieved later
    # by GET /speaker-ID/extract_attributes/{request_id}
    extraction_results = service.extract_attributes(
        user_audios_map=audio_paths,
        data_type=data_type,
        session_id=req_model.session_id,
        case_id=req_model.case_id,
        request_id=req_model.request_id,
        original_filenames=original_filenames,
        progress_callback=progress_callback
    )

    for assigned_user_id, results_list in extraction_results.items():
        for result_item in results_list:
            converted_attrs = map_attributes_to_iami_format(
                result_item["attributes"],
                media_id=result_item["original_filename"]
            )

            entry = Entry(
                id=result_item["entry_id"],   # Also saved in Chroma, so retrieval returns the same id
                collection="voice_recording",
                attributes=converted_attrs,
                collection_db_entry_id=result_item["id"], # The ChromaDB Vector ID
                enrollment_timestamp=result_item["enrollment_timestamp"],
                session_id=req_model.session_id,
                case_id=req_model.case_id,
                group_id=result_item["original_filename"]   # the source audio file
            )
            entries_output.append(entry)

    return IamiExtractionResponse(
        entries=entries_output,
        debug_info={"processed_files": len(original_filenames), "type": data_type},
        status="complete",
        case_id=req_model.case_id,
        session_id=req_model.session_id,
        request_id=req_model.request_id,
        timestamp=datetime.utcnow().isoformat(),
        success=True,
        message=f"Audio attributes extracted ({data_type}) successfully."
    )


def _extraction_worker(req_model: AudioRequestData, audio_paths: Dict[str, List[str]],
                       original_filenames: Dict[str, str], data_type: str, workdir: str) -> None:
    """
    Runs one extraction job in the background thread and records its outcome in the job registry.
    Never raises: a failure is stored as status='failed' so the client can read it when polling.
    """
    request_id = req_model.request_id

    def report_progress(processed_files: int, total_files: int) -> None:
        _update_job(request_id, progress={
            "processed_files": processed_files,
            "total_files": total_files,
            "percent": round(100.0 * processed_files / total_files, 1) if total_files else 0.0
        })

    try:
        result = _run_extraction(req_model, audio_paths, original_filenames, data_type, report_progress)
        outcome = {"status": "complete", "result": result, "progress": None}
    except Exception as e:
        outcome = {"status": "failed", "error": str(e), "progress": None}
        print(f"Extraction job {request_id} failed: {e}")

    # The uploads outlive the HTTP request, so they are cleaned up here. This happens before the job is
    # marked finished, so a client that sees 'complete' knows the temporary files are already gone.
    shutil.rmtree(workdir, ignore_errors=True)

    _update_job(request_id, finished_at=time.time(), **outcome)


def _processing_response(req_model: AudioRequestData, job: Optional[Dict[str, Any]] = None) -> IamiExtractionResponse:
    """Body returned with HTTP 202 while a job is still running."""
    return IamiExtractionResponse(
        entries=[],
        debug_info={},
        status="processing",
        progress=(job or {}).get("progress"),
        case_id=req_model.case_id,
        session_id=req_model.session_id,
        request_id=req_model.request_id,
        timestamp=datetime.utcnow().isoformat(),
        success=False,
        message=f"Extraction still processing. Poll GET /speaker-ID/extract_attributes/{req_model.request_id}."
    )


def _failed_response(request_id: str, error: str, case_id: str = None,
                     session_id: str = None) -> IamiExtractionResponse:
    """Body returned with HTTP 200 for a job that finished in error."""
    return IamiExtractionResponse(
        entries=[],
        debug_info={},
        status="failed",
        error=error,
        case_id=case_id,
        session_id=session_id,
        request_id=request_id,
        timestamp=datetime.utcnow().isoformat(),
        success=False,
        message=f"Extraction failed: {error}"
    )


async def _process_audio_extraction(audios: List[UploadFile], request_data: str, data_type: str) -> JSONResponse:
    """
    Accepts the upload, starts the extraction in the background and waits up to EXTRACTION_WAIT_SECONDS.

    HTTP 200 if the job finished inside that window (full result),
    HTTP 202 if it is still running (status='processing'), to be polled via
    GET /speaker-ID/extract_attributes/{request_id}.
    """
    if not service:
        return JSONResponse(status_code=500, content={"error": "Service not initialized."})
    
    try:
        req_data_dict = json.loads(request_data)
        req_model = AudioRequestData(**req_data_dict)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Invalid JSON in request_data: {str(e)}")

    # request_id is the job handle the client polls with, so it is mandatory and single use
    if not req_model.request_id or not req_model.request_id.strip():
        raise HTTPException(
            status_code=422,
            detail="request_id is required: it identifies the job to poll with "
                   "GET /speaker-ID/extract_attributes/{request_id}."
        )
    req_model.request_id = req_model.request_id.strip()
    # raises 409 if the id was already used
    _register_job(req_model.request_id, req_model.case_id, req_model.session_id, len(audios))

    # Copy the uploads somewhere that outlives this request: the worker reads them after we answer,
    # and UploadFile is closed as soon as the response is sent
    workdir = tempfile.mkdtemp(prefix=EXTRACTION_WORKDIR_PREFIX)
    audio_paths = {}
    original_filenames = {}   # { saved path -> uploaded filename }

    try:
        for audio_file in audios:
            #1. Generate a unique "Speaker ID" for this specific file
            unique_speaker_id = str(uuid.uuid4())

            # 2. Save file to the job directory
            safe_filename = os.path.basename(audio_file.filename)
            saved_path = os.path.join(workdir, f"{unique_speaker_id}_{safe_filename}")
            with open(saved_path, "wb") as buffer:
                buffer.write(await audio_file.read())

            # 3. Create the mapping: { UniqueID -> [File Path] }
            audio_paths[unique_speaker_id] = [saved_path]
            original_filenames[saved_path] = safe_filename
    except Exception as e:
        shutil.rmtree(workdir, ignore_errors=True)
        _update_job(req_model.request_id, status="failed", error=str(e), finished_at=time.time())
        failed = _failed_response(req_model.request_id, f"Could not read the uploaded audio: {e}",
                                  req_model.case_id, req_model.session_id)
        return JSONResponse(status_code=200, content=failed.model_dump())

    # 4. Hand the blocking work to the extraction thread and wait only for a while
    future = _extraction_executor.submit(
        _extraction_worker, req_model, audio_paths, original_filenames, data_type, workdir
    )
    # asyncio.wait leaves the job running on timeout (unlike wait_for, which would cancel a queued one)
    await asyncio.wait([asyncio.wrap_future(future)], timeout=EXTRACTION_WAIT_SECONDS)

    job = _get_job(req_model.request_id)
    if job and job["status"] == "complete":
        return JSONResponse(status_code=200, content=job["result"].model_dump())
    if job and job["status"] == "failed":
        failed = _failed_response(req_model.request_id, job["error"], req_model.case_id, req_model.session_id)
        return JSONResponse(status_code=200, content=failed.model_dump())

    return JSONResponse(status_code=202, content=_processing_response(req_model, job).model_dump())


async def _process_identification_request(payload: IdentifyRequest, probe_only: bool) -> IdentifyResponse:
    """
    Internal helper to handle both Identification (Enroll+Probe) and Resolution (Probe only).
    """
    if not service:
        return JSONResponse(status_code=500, content={"error": "Service not initialized."})
    
    try:
        # 1. Find the anchor entity inside the probe subgraph
        anchor_id = payload.probe.anchor_entry_id
        anchor_entity = next((e for e in payload.probe.entities if e.id == anchor_id), None)

        if not anchor_entity:
            return IdentifyResponse(
                matches=[], timestamp=datetime.utcnow().isoformat(),
                success=False, message="Anchor entity ID not found in entities list.",
                case_id=payload.case_id, session_id=payload.session_id, request_id=payload.request_id
            )

        # The IAMI entry id is the identifier the graph owns, so it is resolved first. The ChromaDB id
        # is only kept as a fallback for callers that still send it.
        candidate_ids = [i for i in (anchor_entity.id, anchor_entity.collection_db_entry_id) if i]
        resolved = service.resolve_entries(candidate_ids)
        target_chroma_id = next(
            (resolved[i]["chroma_id"] for i in candidate_ids if i in resolved), None
        )

        if not target_chroma_id:
            return IdentifyResponse(
                matches=[], timestamp=datetime.utcnow().isoformat(),
                success=False,
                message=f"Anchor entity '{anchor_id}' does not match any stored entry.",
                case_id=payload.case_id, session_id=payload.session_id, request_id=payload.request_id
            )

        # 2. Call Service with the probe_only flag
        raw_results = service.identify_by_id(
            query_ids=[target_chroma_id],
            top_k=payload.max_results,
            session_id=payload.session_id,
            probe_only=probe_only 
        )
        
        # 3. Format Results to IAMI standard
        iami_matches = []
        current_time_str = datetime.utcnow().isoformat()

        if raw_results and len(raw_results) > 0:
            matches_data = raw_results[0]["matches"]
            
            for match in matches_data:
                chroma_meta = match.get("metadata", {})
                converted_attrs = map_attributes_to_iami_format(
                    chroma_meta,
                    media_id=media_id_from_metadata(chroma_meta)
                )
                
                candidate = Entry(
                    id=chroma_meta.get("entry_id"),
                    collection="voice_recording",
                    attributes=converted_attrs,
                    relationships=[],
                    collection_db_entry_id=match["chroma_id"],
                    enrollment_timestamp=current_time_str,
                    session_id=payload.session_id,
                    case_id=payload.case_id,
                    group_id=media_id_from_metadata(chroma_meta)  
                )
                
                match_type = chroma_meta.get("data_type", "unknown")
                match_user = chroma_meta.get("user_id", "unknown")
                
                # Custom reasoning text based on mode
                mode_text = "Resolution" if probe_only else "Identification"
                reason_text = f"[{mode_text}] Matched {match_user} ({match_type}) with score {match['score']:.4f}"
                
                iami_matches.append(MatchResult(
                    final_score=match["score"],
                    candidate_entry=candidate,
                    reasoning=[reason_text]
                ))

        return IdentifyResponse(
            matches=iami_matches,
            debug_info={"queried_chroma_id": target_chroma_id, "mode": "resolution" if probe_only else "identification"},
            case_id=payload.case_id,
            session_id=payload.session_id,
            request_id=payload.request_id,
            timestamp=current_time_str,
            success=True,
            message=f"{'Resolution' if probe_only else 'Identification'} completed successfully."
        )

    except Exception as e:
        return IdentifyResponse(
            matches=[],
            timestamp=datetime.utcnow().isoformat(),
            success=False,
            message=f"Process failed: {str(e)}",
            request_id=payload.request_id
        )

# ===================================================================
# Endpoints
# ===================================================================

@app.get("/speaker-ID/", tags=["General"])
def read_root():
    return {"message": "Service is running"}

@app.get("/speaker-ID/users", response_model=UsersResponse, tags=["User Management"])
async def list_users():
    """
    Lists what is stored, one row per entry: the internal speaker label, the audio file it came from
    and whether it is a probe or enrolled data. media_id makes the rows readable, so a row can be
    picked and passed to /speaker-ID/user/delete.
    """
    try:
        rows = [
            StoredEntry(
                user_id=item["metadata"].get("user_id"),
                media_id=media_id_from_metadata(item["metadata"]),
                data_type=item["metadata"].get("data_type", "unknown")
            )
            for item in service.find_entries()
        ]
        # Enrolled data first, then by file name, so the listing reads the same way every time
        rows.sort(key=lambda r: (r.data_type != "enroll", r.media_id or "", r.user_id or ""))
        return UsersResponse(users=rows)
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.delete("/speaker-ID/user/delete", response_model=DeleteResponse, tags=["User Management"])
async def delete_user_embeddings(payload: DeleteRequest):
    """
    Permanently removes stored entries, embeddings and metadata alike. This cannot be undone.

    Provide exactly one of:
    - user_id: every entry carrying that internal speaker label (as listed by /speaker-ID/users)
    - ids: entry ids ("id") or ChromaDB ids ("collection_db_entry_id"), the same identifiers
           /identify and /promote_to_enrollment accept
    - request_id: every entry produced by one extraction call
    """
    given = [f for f in ("user_id", "ids", "request_id") if getattr(payload, f)]
    if len(given) != 1:
        raise HTTPException(
            status_code=422,
            detail="Provide exactly one of 'user_id', 'ids' or 'request_id'. "
                   f"Received: {given or 'none'}."
        )

    try:
        not_found = []

        if payload.user_id:
            targets = [item["id"] for item in service.find_entries({"user_id": payload.user_id})]
            if not targets:
                not_found = [payload.user_id]
            description = f"user_id '{payload.user_id}'"

        elif payload.request_id:
            targets = [item["id"] for item in service.get_entries_by_request_id(payload.request_id)]
            if not targets:
                not_found = [payload.request_id]
            description = f"request_id '{payload.request_id}'"

        else:
            resolved = service.resolve_entries(payload.ids)
            targets = [resolved[i]["chroma_id"] for i in dict.fromkeys(payload.ids) if i in resolved]
            not_found = [i for i in dict.fromkeys(payload.ids) if i not in resolved]
            description = f"{len(payload.ids)} id(s)"

        deleted = service.delete_entries(targets)

        message = f"Deleted {len(deleted)} entries for {description}."
        if not_found:
            message += f" {len(not_found)} not found."

        return DeleteResponse(
            deleted=deleted,
            not_found=not_found,
            # Nothing found is a client-side mistake, not a server failure
            status="success" if not not_found else "partial",
            message=message
        )
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

# --- 1. Single Endpoint for ALL uploaded audio ---
@app.post(
    "/speaker-ID/extract_attributes",
    response_model=IamiExtractionResponse,
    tags=["Core Functionality"],
    responses={
        202: {"description": "Still processing: poll GET /speaker-ID/extract_attributes/{request_id}"},
        409: {"description": "The request_id has already been used"},
        422: {"description": "request_id missing, or request_data is not valid JSON"},
    }
)
async def extract_attributes(
    audios: List[UploadFile] = File(...),
    request_data: str = Form(
        DEFAULT_AUDIO_REQUEST_JSON, 
        description="JSON string of the AudioRequestData model. request_id is REQUIRED and single use."
    )
):
    """
    Extracts attributes from the uploaded audio. This is the single entry point of the pipeline:
    the client calls it first, whatever the user chooses afterwards (Identification, Resolution
    or Enrollment).

    Waits up to EXTRACTION_WAIT_SECONDS for the job to finish (HTTP 200 with the full result); a slow
    job keeps running in the background and the call returns HTTP 202 with status='processing', to be
    polled via GET /speaker-ID/extract_attributes/{request_id}.

    request_id identifies the job: it is required, and reusing one returns HTTP 409.

    Stored with metadata: data_type='probe', so the entries are immediately usable by /identify
    and /resolve within the same session_id.
    To turn them into permanent enrollment data, call /speaker-ID/promote_to_enrollment later.
    """
    return await _process_audio_extraction(audios, request_data, data_type="probe")

# --- 2. Endpoint to RETRIEVE a previous extraction by request_id ---
@app.get(
    "/speaker-ID/extract_attributes/{request_id}",
    response_model=IamiExtractionResponse,
    tags=["Core Functionality"],
    responses={
        202: {"description": "The extraction job is still processing"},
        404: {"description": "Unknown request_id"},
    }
)
async def get_extraction_by_request_id(request_id: str):
    """
    Returns the audio extraction job state: HTTP 202 while status is 'processing', HTTP 200 once
    'complete' or 'failed', HTTP 404 if the request_id is unknown.

    A completed job is answered from the job registry; once that has been evicted the entries are
    rebuilt from ChromaDB, so extractions from earlier runs stay retrievable. No audio is reprocessed.
    """
    if not service:
        return JSONResponse(status_code=500, content={"error": "Service not initialized."})

    current_time_str = datetime.utcnow().isoformat()

    # 1. Only a job this process is running can report 'processing' or 'failed'
    job = _get_job(request_id)
    if job:
        if job["status"] == "processing":
            processing = IamiExtractionResponse(
                entries=[],
                debug_info={},
                status="processing",
                progress=job.get("progress"),
                case_id=job.get("case_id"),
                session_id=job.get("session_id"),
                request_id=request_id,
                timestamp=current_time_str,
                success=False,
                message="Extraction still processing."
            )
            return JSONResponse(status_code=202, content=processing.model_dump())

        if job["status"] == "failed":
            failed = _failed_response(request_id, job["error"])
            return JSONResponse(status_code=200, content=failed.model_dump())

    # 2. A finished job is answered from Chroma rather than from the cached response, so the entries
    #    reflect what happened since (a promotion to enrollment, for instance)
    try:
        stored_entries = service.get_entries_by_request_id(request_id)
    except Exception as e:
        return IamiExtractionResponse(
            entries=[],
            status="failed",
            error=str(e),
            timestamp=current_time_str,
            success=False,
            message=f"Retrieval failed: {str(e)}",
            request_id=request_id
        )

    if not stored_entries:
        # The job ran but stored nothing (every file failed): answer with the result it produced.
        # If it did store entries and Chroma no longer has them, they were deleted, so report the
        # request_id as unknown instead of serving a snapshot of data that is gone.
        if job and job["status"] == "complete" and not job["result"].entries:
            return JSONResponse(status_code=200, content=job["result"].model_dump())

        not_found = IamiExtractionResponse(
            entries=[],
            status="failed",
            error="unknown request_id",
            timestamp=current_time_str,
            success=False,
            message=f"No stored entry found for request_id '{request_id}'.",
            request_id=request_id
        )
        return JSONResponse(status_code=404, content=not_found.model_dump())

    entries_output = [
        build_entry_from_metadata(item["id"], item["metadata"])
        for item in stored_entries
    ]

    # case_id / session_id are identical across the entries of one call: take them from the first one
    first_meta = stored_entries[0]["metadata"]
    data_types = sorted({item["metadata"].get("data_type", "unknown") for item in stored_entries})

    return IamiExtractionResponse(
        entries=entries_output,
        debug_info={"retrieved_entries": len(entries_output), "type": ",".join(data_types), "source": "chroma_storage"},
        status="complete",
        case_id=first_meta.get("case_id") or None,
        session_id=first_meta.get("session_id") or None,
        request_id=request_id,
        timestamp=current_time_str,
        success=True,
        message=f"Retrieved {len(entries_output)} previously extracted entries for request_id '{request_id}'."
    )

# --- 3. Endpoint to PROMOTE stored probe entries to enrollment ---
@app.post("/speaker-ID/promote_to_enrollment", response_model=PromoteResponse, tags=["Core Functionality"])
async def promote_to_enrollment(payload: PromoteRequest):
    """
    Promotes entries already stored in ChromaDB from data_type='probe' to data_type='enroll'.
    Called once the user commits to enrollment, after extract_attributes has done the actual work.
    No audio is uploaded and nothing is recomputed: only the stored metadata changes.

    Each id in the list may be either the "id" of an extract_attributes response entry or its
    "collection_db_entry_id". Ids that do not exist, and entries already enrolled, are reported back
    instead of failing the whole request.
    """
    if not service:
        return JSONResponse(status_code=500, content={"error": "Service not initialized."})

    current_time_str = datetime.utcnow().isoformat()

    if not payload.ids:
        return PromoteResponse(
            timestamp=current_time_str,
            success=False,
            message="No id provided: nothing to promote.",
            case_id=payload.case_id,
            session_id=payload.session_id,
            request_id=payload.request_id
        )

    try:
        outcome = service.promote_to_enrollment(payload.ids)
    except Exception as e:
        return PromoteResponse(
            timestamp=current_time_str,
            success=False,
            message=f"Promotion failed: {str(e)}",
            case_id=payload.case_id,
            session_id=payload.session_id,
            request_id=payload.request_id
        )

    promoted_count = len(outcome["promoted"])
    total = len(payload.ids)
    message = f"Promoted {promoted_count} of {total} entries to enrollment."
    if outcome["already_enrolled"]:
        message += f" {len(outcome['already_enrolled'])} already enrolled."
    if outcome["not_found"]:
        message += f" {len(outcome['not_found'])} not found."

    return PromoteResponse(
        promoted=outcome["promoted"],
        already_enrolled=outcome["already_enrolled"],
        not_found=outcome["not_found"],
        case_id=payload.case_id,
        session_id=payload.session_id,
        request_id=payload.request_id,
        timestamp=current_time_str,
        # An unknown id is a client-side mistake, not a server failure: report it without failing the call
        success=not outcome["not_found"],
        message=message
    )

# --- 4. Identify Endpoint (Filtered Search) ---
@app.post("/speaker-ID/identify", response_model=IdentifyResponse, tags=["Core Functionality"])
async def identify_speakers(payload: IdentifyRequest):
    """
    Identifies speaker based on probe anchor ID.
    Search Scope: All 'enroll' data + 'probe' data from current session_id.
    """
    return await _process_identification_request(payload, probe_only=False)

# --- 5. Resolve Endpoint (Filtered Search: Probe Only) ---
@app.post("/speaker-ID/resolve", response_model=IdentifyResponse, tags=["Core Functionality"])
async def resolve_speakers(payload: IdentifyRequest):
    """
    Performs Speaker Resolution (Diarization/Clustering helper).
    Search Scope: STRICTLY 'probe' data from the current session_id.
    Used to find other segments in the same conversation belonging to this speaker.
    """
    return await _process_identification_request(payload, probe_only=True)