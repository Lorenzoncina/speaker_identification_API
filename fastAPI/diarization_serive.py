"""
Script Name: diarization_service.py

Description:

Key Components:

Usage:


Date: 08/07/2025
"""
import torch
import librosa
from nemo.collections.asr.models import EncDecSpeakerLabelModel

class _Diarization_Service:
    """
    This class wrap all functionalitites of the diarization system
    """

    _instance = None
    _embedding_model = None
    _device = None

    def compute_embedding(self, wavlist):
        """
        This function only compute the Speaker embedding using Titanet on the input audio files corresponding to a certain User.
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

    def enroll_user(self):
        """
        This function compute and add the embeddings of the audios of a new user (or existing one) to the DB
        """
        pass

    def identify(self):
        """
        This function compute the embedding of the input audio and runa search on the DB to match the closest embeddings
        """
        pass


def Diarization_Service(embedding_model, device):
    """
    Factory methods for the singleton DS
    """
    if _Diarization_Service._instance is None:
        _Diarization_Service._instance = _Diarization_Service()
        _Diarization_Service._embedding_model = embedding_model
        _Diarization_Service._device = device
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
    embeddings = service.compute_embedding(wavlist)
    print(embeddings)