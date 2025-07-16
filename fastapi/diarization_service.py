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

class _Diarization_Service:
    """
    This class wrap all functionalitites of the diarization system
    """

    _instance = None
    _embedding_model = None
    _device = None
    _chroma_client = None
    _collection = None

    def compute_embeddings(self, wavlist):
        """
        This function only compute the Speaker embedding using Titanet on the input audio files corresponding to a certain User.
        
        Parameters:
        ----------
        wavlist (list): list of audio paths for which the fucntion computes embeddings
        """
        model = EncDecSpeakerLabelModel.from_pretrained(model_name=self._embedding_model)
        model.freeze()

        for i,wav in enumerate(wavlist):
            x, sr =librosa.load(wav,sr=16000,mono=True)
            sig = torch.from_numpy(x).unsqueeze(0).to(self._device) 
            audio_signal_len = torch.tensor([sig.shape[1]]).to(self._device) 
            with torch.no_grad():
                _ , embedding = model.forward(input_signal=sig, input_signal_length=audio_signal_len)  
            embeddings = embedding if i==0 else torch.cat([embeddings, embedding])    
        return embeddings

    def enroll(self, user_audios_map):
        """
        This function compute and add the embeddings of the audios of a new user (or existing one) to the DB
        
        Parameters:
        ----------
        user_audios_map (dictionary): dictionary where keys are the userID and values are lists of audio file paths associated to that specific user. 
        Ex:
        user_audio_map = {
            "user_123": ["path/to/audio1.wav", "path/to/audio2.wav"],
            "user_456": ["path/to/audio3.wav"],
            "user_789": [],  # possible user with no audio yet
        } 
        """
        model = EncDecSpeakerLabelModel.from_pretrained(model_name=self._embedding_model)
        model.freeze()

        for user_id, wavlist in user_audios_map.items():
            if not wavlist:
                print(f"Skipping user {user_id}: no audio files provided.")
                continue

            for wav in wavlist:
                try:
                    x, sr = librosa.load(wav, sr=16000, mono=True)
                    sig = torch.from_numpy(x).unsqueeze(0).to(self._device)
                    audio_signal_len = torch.tensor([sig.shape[1]]).to(self._device)
                    with torch.no_grad():
                        _, embedding = model.forward(input_signal=sig, input_signal_length=audio_signal_len)

                    embedding_vector = embedding.squeeze().cpu().tolist()

                    self._collection.add(
                        documents=[wav],  # Using wav path as document
                        metadatas=[{"user_id": user_id, "audio_file": wav}],
                        ids=[str(uuid.uuid4())],
                        embeddings=[embedding_vector]
                    )
                except Exception as e:
                    print(f"Failed to process {wav} for user {user_id}: {e}")       



    def identify(self, audio_file: str, top_k: int = 5) -> List[str]:
        """
        This function computes the embedding of the input audio file and searches the Chroma DB
        to find the top-k closest user embeddings.

        Parameters:
        ----------
        audio_file (str): Path to the input audio file
        top_k (int): Number of top matches to return (default is 5)

        Returns:
        -------
        List[str]: List of user IDs corresponding to the top-k closest matches
        """
        try:
            # Load audio and compute embedding
            model = EncDecSpeakerLabelModel.from_pretrained(model_name=self._embedding_model)
            model.freeze()
            
            x, sr = librosa.load(audio_file, sr=16000, mono=True)
            sig = torch.from_numpy(x).unsqueeze(0).to(self._device)
            audio_signal_len = torch.tensor([sig.shape[1]]).to(self._device)

            with torch.no_grad():
                _, embedding = model.forward(input_signal=sig, input_signal_length=audio_signal_len)

            embedding_vector = embedding.squeeze().cpu().tolist()

            # Search in the collection
            results = self._collection.query(
                query_embeddings=[embedding_vector],
                n_results=top_k
            )

            # Extract and return user IDs from metadata
            user_ids = [item["user_id"] for item in results["metadatas"][0]]
            return user_ids

        except Exception as e:
            print(f"Identification failed for {audio_file}: {e}")
            return []



def Diarization_Service(embedding_model, device):
    """
    Factory methods for the singleton DS
    """
    if _Diarization_Service._instance is None:
        _Diarization_Service._instance = _Diarization_Service()
        _Diarization_Service._embedding_model = embedding_model
        _Diarization_Service._device = device
        _Diarization_Service._chroma_client = PersistentClient(path="./fastapi/enrollment_data/chroma")
        #_Diarization_Service._chroma_client = Client() #this is a non persistent Chroma client test
        _Diarization_Service._collection = _Diarization_Service._chroma_client.get_or_create_collection(name="speaker_embeddings")
    return _Diarization_Service._instance


if __name__ == "__main__":
    """
    Test script
    """

    import argparse

    parser = argparse.ArgumentParser(description='Script interface for testing the Diarization Service')
    parser.add_argument('--embedding_model', help='Nvidia Model used to compute Speaker Embedding', default='titanet_large')
    parser.add_argument('--device', help='Device used for processing: cuda or cpu', default="cpu")
    
    args = parser.parse_args()
    embedding_model = args.embedding_model
    device = args.device

    service = Diarization_Service(embedding_model, device)
    wavlist=['/home/lconcina/Music/test_audio.mp3']
    embeddings = service.compute_embeddings(wavlist)
    print(embeddings)