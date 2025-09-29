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

    _instance = None
    _embedding_model = None
    _device = None
    _chroma_client = None
    _collection = None

    def get_active_collection_name(self):
        """
        Return the name of the active Chroma Collection since this is a singleton service and the endpoints allows to create/delete several collections
        """
        return self._collection.name  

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
        Extracts additional attributes from an audio file.
        This is a placeholder for future implementation.

        Parameters:
        ----------
        audio_path (str): The path to the audio file.

        Returns:
        -------
        Dict[str, str]: A dictionary of extracted attributes.
        """
        # In the future, this method can be expanded to use other
        # ML models to determine gender, language, age, etc.
        return {
            "gender": "unavailable",
            "language": "unavailable",
            "age": "unavailable"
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
                    # Extract attributes using the new method
                    attributes = self.extract_audio_attributes(wav_path)
                    
                    # Create the metadata for ChromaDB, now including the new attributes
                    metadata = {
                        "user_id": user_id,
                        "audio_file": wav_path,
                        **attributes  # Merge attributes into metadata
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


    def identify(self, audio_files: List[str], top_k: int = 5) -> List[List[str]]:
        """
        Computes embeddings for a list of input audio files and queries the Chroma DB
        to find the top-k closest user embeddings for each.

        Parameters:
        ----------
        audio_files (List[str]): List of audio file paths to identify
        top_k (int): Number of top matches to return for each input file

        Returns:
        -------
        List[List[str]]: A list where each sublist contains the user IDs corresponding
                        to the top-k closest matches for a given input audio file
        """
        try:
            # Compute embeddings in batch using existing method
            embeddings = self.compute_embeddings(audio_files)  # shape: (N, D)

            # Convert to list of vectors
            embedding_vectors = [emb.squeeze().cpu().tolist() for emb in embeddings]

            # Query Chroma collection
            results = self._collection.query(
                query_embeddings=embedding_vectors,
                n_results=top_k
            )

            # Extract user IDs from metadata
            matches = []
            for metadata_list in results["metadatas"]:
                user_ids = [meta["user_id"] for meta in metadata_list]
                matches.append(user_ids)

            return matches

        except Exception as e:
            print(f"Identification failed for audio batch: {e}")
            return [[] for _ in audio_files]




def Identification_Service(embedding_model, device, chroma_client, collection_name="speaker_embeddings"):
    """
    Factory methods for the singleton DS
    """
    if _Identification_Service._instance is None:
        _Identification_Service._instance = _Identification_Service()
        _Identification_Service._embedding_model = embedding_model
        _Identification_Service._device = device
        _Identification_Service._chroma_client = PersistentClient(path=chroma_client)
        #_Diarization_Service._chroma_client = Client() #this is a non persistent Chroma client test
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