"""
Script Name: diarization_service.py

Description:

Key Components:

Usage:


Date: 08/07/2025
"""
import uuid
import torch
import librosa
from typing import Dict, List
from chromadb import Client, PersistentClient
from chromadb.config import Settings
from chromadb.utils.embedding_functions import EmbeddingFunction
from nemo.collections.asr.models import EncDecSpeakerLabelModel

class _Identification_Service:
    """
    This class wrap all functionalitites of the diarization system
    """

    # Service instance and models
    _instance = None
    _embedding_model = None
    _language_model = None
    _language_processor = None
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
    
    def extract_audio_attributes(self, audio_path: str) -> Dict[str, str]:
        """
        Extracts language from an audio file using Whisper.
        Gender and age are placeholders for future implementation.
        """
        try:
            waveform, sr = librosa.load(audio_path, sr=16000, mono=True)
        except Exception as e:
            print(f"Failed to load audio file {audio_path}: {e}")
            return {"gender": "unavailable", "language": "error", "age": "unavailable"}

        # --- Language Identification with Whisper ---
        try:
            inputs = self._language_processor(waveform, sampling_rate=16000, return_tensors="pt")
            input_features = inputs.input_features.to(self._device)

            decoder_input_ids = torch.tensor(
                [[self._language_model.config.decoder_start_token_id]]
            ).to(self._device)

            predicted_ids = self._language_model.generate(
                input_features,
                decoder_input_ids=decoder_input_ids,
                max_new_tokens=2 
            )

            # The predicted language token is the first token in the output sequence.
            language_token_id = predicted_ids[0][0].item() 
            language = self._language_processor.decode(language_token_id).strip('<|>')

        except Exception as e:
            print(f"Language identification failed for {audio_path}: {e}")
            language = "error"

        return {
            "gender": "unavailable", # Placeholder
            "language": language,
            "age": "unavailable"      # Placeholder
        }

    def extract_attributes(self, user_audios_map: Dict[str, List[str]]) -> Dict:
        """
        This function computes and adds the Speaker Embeddings of one or multiple users
        to the active Chroma Collection and extracts additional audio attributes.
        
        Parameters:
        ----------
        user_audios_map (dictionary): A map where keys are user IDs and values are lists of audio file paths. 
        
        Returns:
        -------
        Dict: A dictionary containing the extracted attributes for each user and audio file.
        """
        all_extracted_attributes = {}

        for user_id, wavlist in user_audios_map.items():
            if not wavlist:
                print(f"Skipping user {user_id}: no audio files provided.")
                continue

            try:
                embeddings = self.compute_embeddings(wavlist)
                embedding_vectors = [emb.squeeze().cpu().tolist() for emb in embeddings]
                documents = wavlist
                ids = [str(uuid.uuid4()) for _ in wavlist]

                # Prepare metadatas and extract attributes
                metadatas = []
                user_attributes_list = []
                for wav_path in wavlist:
                    # Extract attributes
                    attributes = self.extract_audio_attributes(wav_path)
                    
                    # Create the metadata for ChromaDB
                    metadata = {
                        "user_id": user_id,
                        "audio_file": wav_path,
                        **attributes  #
                    }
                    metadatas.append(metadata)

                    # Prepare attributes for the return value
                    user_attributes_list.append({
                        "filepath": wav_path, # We return the full path to map it in the endpoint
                        "attributes": attributes
                    })

                # Add all embeddings for this user in a single batch
                self._collection.add(
                    documents=documents,
                    metadatas=metadatas,
                    ids=ids,
                    embeddings=embedding_vectors
                )
                
                all_extracted_attributes[user_id] = user_attributes_list

            except Exception as e:
                print(f"Failed to process audio files for user {user_id}: {e}")

        return all_extracted_attributes


    def compute_query_attributes(self, audio_files: List[str]) -> List[Dict[str, any]]:
        """
        Computes embeddings and extracts attributes for a list of query audio files.
        The computed embeddings are not saved in the chroma collection.
        
        Parameters:
        ----------
        audio_files (List[str]): List of audio file paths to process

        Returns:
        -------
        List[Dict[str, Any]]: A list of dictionaries, one for each file, containing:
                               - "embedding": The computed embedding vector (List[float])
                               - "attributes": The extracted audio attributes (Dict)
        """
        results = []
        if not audio_files:
            return results

        try:
            # Compute embeddings in a batch
            embeddings = self.compute_embeddings(audio_files)
            embedding_vectors = [emb.squeeze().cpu().tolist() for emb in embeddings]

            # Extract attributes for each file
            for i, wav_path in enumerate(audio_files):
                attributes = self.extract_audio_attributes(wav_path)
                results.append({
                    "embedding": embedding_vectors[i],
                    "attributes": attributes
                })
            
            return results

        except Exception as e:
            print(f"Failed to compute query attributes for batch: {e}")
            return []


    def identify_by_embedding(self, query_embeddings: List[List[float]], top_k: int = 5) -> List[List[str]]:
        """
        Queries the Chroma DB to find the top-k closest user embeddings
        for a given list of *pre-computed* query embeddings.

        Parameters:
        ----------
        query_embeddings (List[List[float]]): List of embedding vectors to query with
        top_k (int): Number of top matches to return for each input file

        Returns:
        -------
        List[List[str]]: A list where each sublist contains the user IDs corresponding
                        to the top-k closest matches for a given input embedding
        """
        if not query_embeddings:
            return []
            
        try:
            # Query Chroma collection
            results = self._collection.query(
                query_embeddings=query_embeddings,
                n_results=top_k
            )

            # Extract user IDs from metadata
            matches = []
            if "metadatas" in results and results["metadatas"]:
                for metadata_list in results["metadatas"]:
                    user_ids = [meta["user_id"] for meta in metadata_list]
                    matches.append(user_ids)
            else:
                # Handle case where no matches are found
                return [[] for _ in query_embeddings]

            return matches

        except Exception as e:
            print(f"Identification by embedding failed: {e}")
            return [[] for _ in query_embeddings]




def Identification_Service(embedding_model, language_processor, language_model, device, chroma_client, collection_name):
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
        
        # 2. Connect to ChromaDB
        _Identification_Service._chroma_client = PersistentClient(path=chroma_client)
        _Identification_Service._collection = _Identification_Service._chroma_client.get_or_create_collection(name=collection_name)
        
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