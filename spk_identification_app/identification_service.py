"""
Script Name: identification_service.py

Description:
This service handles the core logic for Speaker Identification. It manages the extraction of 
speaker embeddings (using Nvidia Titanet), audio attribute extraction (using Whisper for language detection), 
and the storage/retrieval of these embeddings using a ChromaDB vector database. It supports 
different data types ('enroll' vs 'probe') to implement selective search logic where probes 
are only matched against enrollment data or other probes from the same session.

Key Components:
- _Identification_Service (Singleton): Main class wrapping all AI models and database interactions.
- Titanet (EncDecSpeakerLabelModel): Computes speaker embeddings from audio waveforms.
- Whisper (WhisperForConditionalGeneration): Used for language identification/transcription tasks.
- ChromaDB: Vector database for storing embeddings with metadata (user_id, session_id, data_type).
- extract_attributes: Processes audio files, extracts embeddings/attributes, and stores them in the DB.
- promote_to_enrollment: Turns already stored 'probe' entries into permanent 'enroll' entries.
- find_entries / delete_entries: List or remove stored records, used by the User Management endpoints.
- identify_by_id: Performs vector similarity search with specific filtering rules (Enroll vs Probe logic).

Usage:
This script is intended to be imported and instantiated by the FastAPI `endpoints.py` script.
It relies on pre-loaded models passed via the factory function `Identification_Service`.

Author: Lorenzo Concina
Date: 08/07/2025
"""
import os
import uuid
import torch
import librosa
from datetime import datetime
from typing import Callable, Dict, List, Any, Optional
from chromadb import Client, PersistentClient
from chromadb.config import Settings
from chromadb.utils.embedding_functions import EmbeddingFunction
from nemo.collections.asr.models import EncDecSpeakerLabelModel


# Every entry this service produces describes an audio recording
ENTRY_TYPE = "voice_recording"


def generate_entry_id() -> str:
    """Generates an IAMI entry id, in the format <entry-type>-<UUID>."""
    return f"{ENTRY_TYPE}-{uuid.uuid4()}"


class AgeProbe(torch.nn.Module):
    def __init__(self, input_dim: int, num_classes: int, pool_type: str = "mean", dropout: float = 0.2):
        super().__init__()
        self.pool_type = pool_type
        # Simplified for inference: focusing on 'mean' as it's common for Stage E
        self.classifier = torch.nn.Sequential(
            torch.nn.LayerNorm(input_dim),
            torch.nn.Linear(input_dim, 512),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor):
        # x is (B, T, D) -> Mean pool over Time
        pooled = x.mean(dim=1) 
        return self.classifier(pooled)

class _Identification_Service:
    """
    This class wrap all functionalitites of the identification system
    """

    # Service instance and models
    _instance = None
    _embedding_model = None
    _language_model = None
    _language_processor = None
    _gender_model = None
    _age_model = None
    # Reported as IAMI "interval" attributes, so every bin is a closed "lower-upper" range
    _age_bins = ["0-19", "20-39", "40-59", "60-99"]
    _gender_processor = None
    _device = None

    # ChromaDB client and collection
    _chroma_client = None
    _collection = None

    def compute_embeddings(self, wavlist):
        """
        This function only compute the Speaker embedding using Titanet on the input audio files corresponding to a certain User.
        
        Parameters:
        ----------
        wavlist (list): list of audio paths for which the fucntion computes embeddings
        """
        for i,wav in enumerate(wavlist):
            x, sr =librosa.load(wav,sr=16000,mono=True)
            sig = torch.from_numpy(x).unsqueeze(0).to(self._device) 
            audio_signal_len = torch.tensor([sig.shape[1]]).to(self._device) 
            with torch.no_grad():
                _ , embedding = self._embedding_model.forward(input_signal=sig, input_signal_length=audio_signal_len)  
            embeddings = embedding if i==0 else torch.cat([embeddings, embedding])    
        return embeddings
    
    def extract_audio_attributes(self, audio_path: str) -> Dict[str, Any]:
        """
        Extracts language from an audio file using Whisper.
        Also reports duration_seconds: the whole file is analysed, so the attributes returned here
        describe the interval 0 -> duration, which the API exposes as the attribute source time_interval.
        A duration of 0.0 means it could not be determined.
        """
        try:
            waveform, sr = librosa.load(audio_path, sr=16000, mono=True)
            duration_seconds = round(len(waveform) / float(sr), 3) if sr else 0.0
        except Exception as e:
            print(f"Failed to load audio file {audio_path}: {e}")
            return {
                "gender": "unavailable", "gender_confidence": 0.0,
                "language": "error", "language_confidence": 0.0,
                "age": "unavailable", "age_confidence": 0.0,
                "duration_seconds": 0.0
            }

        # --- 1. Whisper-based Features (Age & Language) ---
        try:
            inputs = self._language_processor(waveform, sampling_rate=16000, return_tensors="pt")
            input_features = inputs.input_features.to(self._device)

            # --- 1a. Age Estimation  ---
            if self._age_model is not None:
                try:
                    with torch.no_grad():
                        encoder_outputs = self._language_model.get_encoder()(input_features)
                        hidden_states = encoder_outputs.last_hidden_state # (1, T, 384)
                        
                        age_logits = self._age_model(hidden_states)
                        age_probs = torch.nn.functional.softmax(age_logits, dim=-1)
                        age_idx = torch.argmax(age_probs, dim=-1).item()
                        
                        age_label = self._age_bins[age_idx]
                        age_confidence = round(age_probs[0, age_idx].item(), 3)
                except Exception as age_e:
                    print(f"Age estimation inference failed for {audio_path}: {age_e}")
            else:
                print(f"Age model is not initialized. Skipping age estimation for {audio_path}.")

            # --- 1b. Language Identification ---
            try:
                with torch.no_grad():
                    decoder_input_ids = torch.tensor(
                        [[self._language_model.config.decoder_start_token_id]]
                    ).to(self._device)

                    outputs = self._language_model.generate(
                        input_features,
                        decoder_input_ids=decoder_input_ids,
                        max_new_tokens=1,
                        output_scores=True,
                        return_dict_in_generate=True
                    )

                    language_token_id = outputs.sequences[0][-1].item() 
                    language = self._language_processor.decode(language_token_id).strip('<|>')
                    
                    logits = outputs.scores[0]
                    probs = torch.nn.functional.softmax(logits, dim=-1)
                    language_confidence = round(probs[0, language_token_id].item(), 3)
            except Exception as lang_e:
                print(f"Language generation failed for {audio_path}: {lang_e}")

        except Exception as whisper_e:
            print(f"Whisper processing block failed for {audio_path}: {whisper_e}")

        # --- 2. Gender Classification with Wav2Vec2 ---
        try:
            gender_inputs = self._gender_processor(
                waveform,
                sampling_rate=16000,
                return_tensors="pt",
                padding=True
            )
            input_values = gender_inputs.input_values.to(self._device)

            with torch.no_grad():
                gender_outputs = self._gender_model(input_values)
                gender_logits = gender_outputs.logits
                gender_probs = torch.nn.functional.softmax(gender_logits, dim=1).squeeze().tolist()
            
            # Map index to label (0: female, 1: male) and extract highest confidence
            # Capitalised labels ("Male"/"Female"), as the IAMI clients expect
            if gender_probs[0] > gender_probs[1]:
                gender = "Female"
                gender_confidence = round(gender_probs[0], 3)
            else:
                gender = "Male"
                gender_confidence = round(gender_probs[1], 3)

        except Exception as e:
            print(f"Gender classification failed for {audio_path}: {e}")
            gender = "error"
            gender_confidence = 0.0

        return {
            "gender": gender,      
            "gender_confidence": gender_confidence,     
            "language": language,
            "language_confidence": language_confidence,
            "age": age_label,        
            "age_confidence": age_confidence,
            "duration_seconds": duration_seconds        
        }


    def extract_attributes(self, user_audios_map: Dict[str, List[str]], data_type: str, session_id: str, case_id: str = None,
                           request_id: str = None, original_filenames: Dict[str, str] = None,
                           progress_callback: Optional[Callable[[int, int], None]] = None) -> Dict:
        """
        Computes embeddings and saves them to ChromaDB with specific metadata tags.
        Returns the attributes AND the generated ChromaDB ID for each file.
        Attributes are currelty saved in the Chroma collection metadata
        
        Parameters:
        - data_type: "enroll" or "probe"
        - session_id: The session context (crucial for probes)
        - request_id: Identifies the API call that produced these entries. Stored in the metadata so that
                      the entries can be retrieved later via get_entries_by_request_id().
        - original_filenames: Optional map { temp_path -> original uploaded filename }. The temp path is
                              deleted at the end of the request, so the original name is kept as well.
        - progress_callback: Optional f(processed_files, total_files), called after each file is analysed.
                             Used by the extraction endpoint to report progress while a job runs.

        The IAMI response ids (entry_id) and the extraction timestamp are generated here and persisted in
        the metadata, so a later retrieval by request_id can rebuild the exact same response.
        """
        all_extracted_attributes = {}
        total_files = sum(len(wavlist) for wavlist in user_audios_map.values())
        processed_files = 0

        #iterate on each user
        for user_id, wavlist in user_audios_map.items():
            if not wavlist: continue

            try:
                # 1. Compute Embeddings
                embeddings = self.compute_embeddings(wavlist)
                if len(wavlist) == 1 and len(embeddings.shape) == 2: pass
                embedding_vectors = [emb.squeeze().cpu().tolist() for emb in embeddings]

                # 2. Generate IDs (Id identifying each embedding in the Chroma collection)
                generated_ids = [str(uuid.uuid4()) for _ in wavlist]

                documents = wavlist
                metadatas = []
                user_attributes_list = []

                for i, wav_path in enumerate(wavlist):
                    attributes = self.extract_audio_attributes(wav_path)
                    current_id = generated_ids[i]

                    processed_files += 1
                    if progress_callback:
                        progress_callback(processed_files, total_files)

                    # Id of the IAMI response object and extraction time: persisted so that a retrieval
                    # by request_id returns entries identical to the ones returned by the original call.
                    entry_id = generate_entry_id()
                    enrollment_timestamp = datetime.utcnow().isoformat()
                    original_filename = (original_filenames or {}).get(wav_path, os.path.basename(wav_path))

                    # ChromaDB rejects None metadata values, so optional fields fall back to an empty string
                    metadata = {
                        "user_id": user_id,       # a unique UUID (The "Speaker Label")
                        "audio_file": wav_path, 
                        "original_filename": original_filename,
                        "data_type": data_type,
                        "session_id": session_id or "",
                        "case_id": case_id or "",
                        "request_id": request_id or "",
                        "entry_id": entry_id,
                        "enrollment_timestamp": enrollment_timestamp,
                        **attributes
                    }
                    metadatas.append(metadata)
                    
                    user_attributes_list.append({
                        "id": current_id,    
                        "filepath": wav_path, 
                        "original_filename": original_filename,
                        "entry_id": entry_id,
                        "enrollment_timestamp": enrollment_timestamp,
                        "attributes": attributes
                    })
                
                # 3. Add to ChromaDB
                self._collection.add(
                    documents=documents, 
                    metadatas=metadatas, 
                    ids=generated_ids, 
                    embeddings=embedding_vectors
                )
                all_extracted_attributes[user_id] = user_attributes_list
            except Exception as e:
                print(f"Failed to process user {user_id}: {e}")

        return all_extracted_attributes

    def find_entries(self, where: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """
        Returns the stored records matching a Chroma metadata filter, or all of them when no filter
        is given, as [{ "id": <chroma_id>, "metadata": <stored metadata> }, ...] ordered by extraction
        time. Chroma does not guarantee insertion order, so the sort keeps responses deterministic.
        """
        results = self._collection.get(where=where or None, include=["metadatas"])

        entries = [
            {"id": chroma_id, "metadata": meta or {}}
            for chroma_id, meta in zip(results.get("ids") or [], results.get("metadatas") or [])
        ]
        entries.sort(key=lambda e: e["metadata"].get("enrollment_timestamp", ""))
        return entries

    def get_entries_by_request_id(self, request_id: str) -> List[Dict[str, Any]]:
        """
        Retrieves every entry previously stored in the Chroma collection for a given request_id.
        Both 'enroll' and 'probe' entries are returned, since a request_id identifies one single API call.

        Parameters:
        - request_id: The request_id sent in the request_data payload of the extraction endpoints.

        Returns a list of { "id": <chroma_id>, "metadata": <stored metadata> }, ordered by extraction time.
        An empty list means no entry was stored under that request_id.
        Exceptions are propagated so the caller can tell a database failure from an unknown request_id.
        """
        if not request_id:
            return []

        return self.find_entries({"request_id": request_id})

    def delete_entries(self, chroma_ids: List[str]) -> List[str]:
        """
        Removes the given ChromaDB records, embeddings and metadata alike. This cannot be undone.
        Returns the ids that were deleted.
        """
        if not chroma_ids:
            return []

        unique_ids = list(dict.fromkeys(chroma_ids))
        self._collection.delete(ids=unique_ids)
        return unique_ids

    def resolve_entries(self, ids: List[str]) -> Dict[str, Dict[str, Any]]:
        """
        Maps the ids a client sent onto the ChromaDB records they refer to.

        Each id may be the IAMI entry_id (the "id" of a response entry) or the ChromaDB id
        (its "collection_db_entry_id"). entry_id is tried first, since that is the identifier the
        IAMI graph owns; the ChromaDB id is only a fallback for older callers.

        Returns { given id -> {"chroma_id": ..., "metadata": ...} }, leaving unknown ids out.
        Resolution costs at most two bulk queries, whatever the number of ids.
        """
        resolved = {}
        if not ids:
            return resolved

        unique_ids = list(dict.fromkeys(ids))   # de-duplicate, keep the caller's order

        by_entry_id = self._collection.get(where={"entry_id": {"$in": unique_ids}}, include=["metadatas"])
        for chroma_id, meta in zip(by_entry_id.get("ids") or [], by_entry_id.get("metadatas") or []):
            meta = meta or {}
            entry_id = meta.get("entry_id")
            if entry_id in unique_ids:
                resolved[entry_id] = {"chroma_id": chroma_id, "metadata": meta}

        missing = [i for i in unique_ids if i not in resolved]
        if missing:
            by_chroma_id = self._collection.get(ids=missing, include=["metadatas"])
            for chroma_id, meta in zip(by_chroma_id.get("ids") or [], by_chroma_id.get("metadatas") or []):
                resolved[chroma_id] = {"chroma_id": chroma_id, "metadata": meta or {}}

        return resolved

    def promote_to_enrollment(self, ids: List[str]) -> Dict[str, List[str]]:
        """
        Promotes existing entries from data_type 'probe' to data_type 'enroll', without reprocessing audio.

        Audio is always stored as 'probe' by the extraction endpoint, because the UI does not yet know
        whether the user is going to run Identification, Resolution or Enrollment. This method is called
        later, once the user commits to enrollment, to make those entries permanently searchable.

        Parameters:
        - ids: Entry ids to promote. Each one may be either the IAMI entry_id (the "id" field of the
               extraction response) or the ChromaDB id (its "collection_db_entry_id").

        Returns { "promoted": [...], "already_enrolled": [...], "not_found": [...] }, using the ids
        exactly as they were passed in, so the caller can correlate the outcome with its own request.
        """
        outcome = {"promoted": [], "already_enrolled": [], "not_found": []}
        if not ids:
            return outcome

        unique_ids = list(dict.fromkeys(ids))   # de-duplicate, keep the caller's order

        # 1. Resolve the given ids against both identifiers
        resolved = self.resolve_entries(unique_ids)

        # 2. Collect the records that actually need an update
        updates = {}    # { chroma_id -> new metadata }, keyed so the same record is written only once
        for given_id in unique_ids:
            if given_id not in resolved:
                outcome["not_found"].append(given_id)
                continue

            chroma_id, metadata = resolved[given_id]["chroma_id"], resolved[given_id]["metadata"]
            if metadata.get("data_type") == "enroll":
                outcome["already_enrolled"].append(given_id)
                continue

            # Write the full metadata back: Chroma may merge or replace it depending on the version
            new_metadata = dict(metadata)
            new_metadata["data_type"] = "enroll"
            updates[chroma_id] = new_metadata
            outcome["promoted"].append(given_id)

        # 3. Apply every promotion in a single call
        if updates:
            self._collection.update(ids=list(updates.keys()), metadatas=list(updates.values()))

        return outcome

    def identify_by_id(self, query_ids: List[str], top_k: int = 5, session_id: str = None, probe_only: bool = False) -> List[Dict[str, Any]]:
        """
        Retrieves embeddings for query_ids and finds closest matches using filtered search.
        
        Parameters:
        - query_ids: Entry ids to search with. Each one may be the IAMI entry_id (the "id" of a
                     response entry) or the ChromaDB id, exactly as for promote_to_enrollment.
        - probe_only (bool): If True, restricts search strictly to 'probe' data within the current session_id. (for resolution)
                             If False, searches 'enroll' data AND 'probe' data within the current session_id. (for identification)
        """
        if not query_ids:
            return []
            
        try:
            # 1. Retrieve the embedding for the query ID
            resolved = self.resolve_entries(query_ids)
            chroma_ids = [resolved[i]["chroma_id"] for i in dict.fromkeys(query_ids) if i in resolved]
            if not chroma_ids:
                print(f"No stored entry matches ids: {query_ids}")
                return []

            record = self._collection.get(ids=chroma_ids, include=["embeddings"])
            embs_found = record.get('embeddings')
            
            # Safe check for None or Empty 
            if embs_found is None or len(embs_found) == 0:
                print(f"No embeddings found for ids: {query_ids}")
                return []

            # 2. Construct the ChromaDB Filter
            if probe_only:
                # STRICT RESOLUTION: Probe data in THIS session only
                if not session_id:
                    print("Error: session_id is required for probe-only resolution.")
                    return []
                
                where_filter = {
                    "$and": [
                        {"data_type": "probe"},
                        {"session_id": session_id}
                    ]
                }
            else:
                # HYBRID IDENTIFICATION: Enroll data OR (Probe data in THIS session)
                where_filter = {
                    "$or": [
                        {"data_type": "enroll"},
                        {
                            "$and": [
                                {"data_type": "probe"},
                                {"session_id": session_id if session_id else "none"}
                            ]
                        }
                    ]
                }

            # 3. Query with Filter
            query_results = self._collection.query(
                query_embeddings=embs_found,
                n_results=top_k + 1,
                include=["metadatas", "distances"],
                where=where_filter
            )
            
            mapped_results = []
            fetched_ids = record["ids"] 
            
            for i, query_id in enumerate(fetched_ids):
                matches_for_this_id = []
                
                # Check if we have results for this specific query
                if (query_results.get("ids") and len(query_results["ids"]) > i):
                    found_ids = query_results["ids"][i]
                    found_metas = query_results["metadatas"][i]
                    found_dists = query_results["distances"][i]
                    
                    filtered_matches = []
                    
                    for res_id, res_meta, res_dist in zip(found_ids, found_metas, found_dists):
                        # Filter out self-match
                        if res_id != query_id:
                            # Convert Distance to Similarity
                            score = 1.0 - res_dist
                            score = max(0.0, score)
                            
                            filtered_matches.append({
                                "chroma_id": res_id,
                                "score": score,
                                "metadata": res_meta
                            })
                    
                    matches_for_this_id = filtered_matches[:top_k]

                mapped_results.append({
                    "query_id": query_id,
                    "matches": matches_for_this_id
                })

            return mapped_results

        except Exception as e:
            # Print error to server logs so we can debug
            print(f"Identification failed: {e}")
            return []



def Identification_Service(embedding_model, language_processor, language_model, gender_processor, gender_model, age_model, device, chroma_client, collection_name):
    """
    Factory method for the singleton service.
    Accepts pre-loaded AI models and clients.
    """
    if _Identification_Service._instance is None:
        _Identification_Service._instance = _Identification_Service()
        _Identification_Service._device = device

        # 1. Assign pre-loaded models from endpoints.py
        _Identification_Service._embedding_model = embedding_model
        _Identification_Service._language_processor = language_processor
        _Identification_Service._language_model = language_model
        _Identification_Service._gender_processor = gender_processor
        _Identification_Service._age_model = age_model
        _Identification_Service._gender_model = gender_model
        
        # 2. Connect to ChromaDB
        _Identification_Service._chroma_client = PersistentClient(path=chroma_client)
        _Identification_Service._collection = _Identification_Service._chroma_client.get_or_create_collection(name=collection_name, metadata={"hnsw:space": "cosine"})
        
    return _Identification_Service._instance


if __name__ == "__main__":
    """
    Test script
    """

    import argparse

    parser = argparse.ArgumentParser(description='Script interface for testing the Diarization Service')
    parser.add_argument('--embedding_model', help='Nvidia Model used to compute Speaker Embedding', default='titanet_large')
    parser.add_argument('--device', help='Device used for processing: cuda or cpu', default="cpu")
    parser.add_argument('--chroma_collection', help='path to Chroma Collection data folder', default="fastapi/enrolled_data/chroma")
    
    args = parser.parse_args()
    embedding_model = args.embedding_model
    device = args.device
    chroma_collection = args.chroma_collection

    #load the titanet Embedding Model
    model = EncDecSpeakerLabelModel.from_pretrained(model_name=embedding_model)
    model.freeze()

    service = Identification_Service(model, device, chroma_collection)
    wavlist=['/home/lconcina/Music/test_audio.mp3']
    embeddings = service.compute_embeddings(wavlist)
    print(embeddings)