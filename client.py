"""
Script Name: client.py

Description: 
Test script

Key Components:

Usage:

Author: Lorenzo Concina
Date: 21/07/2025
"""
import os
import json
import argparse
import requests
from collections import defaultdict
import random
import base64


BASE_URL = "http://localhost:8000"  
#hardcoded variables for LibriSpeech test
LIBRISPEECH_ROOT = "/home/lconcina/datasets/LibriSpeech/test-other"
TRAIN_SPLIT_FILE = "enrollment_data/train_split.json"
IAMI_ENROLL_FILES = "/home/lorenzo-concina/development/datasets/Voice_recording_three_suspects/Audio_to_enroll"  # Gideon test dataset
IAMI_TEST_FILES = "/home/lorenzo-concina/development/datasets/Voice_recording_three_suspects/Clean_audio_probe_audios"       # Gideon test dataset
TEST_SPLIT_FILE = "enrollment_data/test_split.json"

def collect_audio_files(root_dir):
    user_audio_map = defaultdict(list)
    for dirpath, _, filenames in os.walk(root_dir):
        for file in filenames:
            if file.endswith(".flac"):
                parts = file.split("-")
                speaker_id = parts[0]
                full_path = os.path.join(dirpath, file)
                user_audio_map[speaker_id].append(full_path)
    return user_audio_map

def collect_audio_files_IAMI_enroll(root_dir):
    """
    This function collects audio files from the IAMI dataset for the enrollement.
    """
    user_audio_map = defaultdict(list)
    train_split = {}
    for filename in os.listdir(root_dir):
        if filename.endswith(".wav"):
            speaker_id = filename.split("_")[0]  # Assuming format like "speaker1_001.wav"
            full_path = os.path.join(root_dir, filename)
            user_audio_map[speaker_id].append(full_path)
    
    for user_id, files in user_audio_map.items():
         train_split[user_id] = files[:]
    return train_split

def collect_audio_files_IAMI_test(root_dir):
    """
    This function collects audio files from the IAMI dataset for the test
    """
    user_audio_map = defaultdict(list)
    test_split = {}
    for filename in os.listdir(root_dir):
        if filename.endswith(".wav"):
            speaker_id = filename.split("_")[0]  # Assuming format like "speaker1_001.wav"
            full_path = os.path.join(root_dir, filename)
            user_audio_map[speaker_id].append(full_path)
    
    for user_id, files in user_audio_map.items():
         test_split[user_id] = files[:]
    return test_split

def split_data(user_audio_map, train_ratio=0.8):
    train_split = {}
    test_split = {}
    for user_id, files in user_audio_map.items():
        random.shuffle(files)
        split_idx = int(len(files) * train_ratio)
        train_split[user_id] = files[:split_idx]
        test_split[user_id] = files[split_idx:]
    return train_split, test_split

def encode_file_to_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()
    
def load_test_split(path):
    with open(path, "r") as f:
        return json.load(f)

def evaluate_accuracy(service, test_split, top_k=1):
    total = 0
    correct = 0

    print("\nDetailed Results:")
    print("-" * 60)

    # Prepare batch of audio paths and their ground-truth user IDs
    audio_paths = []
    ground_truths = []

    for user_id, audio_files in test_split.items():
        for audio_path in audio_files:
            if not os.path.isfile(audio_path):
                print(f"Warning: Audio file not found: {audio_path}")
                continue
            audio_paths.append(audio_path)
            ground_truths.append(user_id)
            

    if not audio_paths:
        print("No valid audio files found in the test set.")
        return 0.0, 0, 0
    
    # Run identification in batch
    predictions_list = service.identify(audio_paths, top_k=top_k)

    # Evaluate predictions
    for i, predictions in enumerate(predictions_list):
        predicted_user = predictions[0] if predictions else None
        true_user = ground_truths[i]
        match_status = "✓" if predicted_user == true_user else "✗"

        print(f"[{match_status}] Audio: {audio_paths[i]}")
        print(f"     Ground Truth: {true_user}")
        print(f"     Predicted   : {predicted_user if predicted_user else 'None'}\n")

        if predicted_user == true_user:
            correct += 1
        total += 1

    accuracy = correct / total if total > 0 else 0.0
    return accuracy, correct, total


if __name__ == "__main__": 
    #define the script interface 
    parser = argparse.ArgumentParser(description='Script interface for text matching client')
    parser.add_argument('--task', help='Task to be performed by the server.', required=True, choices=['check_connection', 'extract_attributes', 'identify', 'create_collection', 'delete_collection', 'switch_collection', 'current_collection', 'list_collections', 'list_users', 'delete_user_embeddings'])
    parser.add_argument('--collection_name', help='Name of the collection to create or switch to if already existing', required=False )
    parser.add_argument('--userid', help='', required=False )

    args = parser.parse_args()
    task = args.task
    collection_name = args.collection_name
    user_id = args.userid

    try:
        if task == "check_connection":
            response = requests.get(f"{BASE_URL}/speaker-ID/")
            if response.status_code == 200:
                print("Server connection successful.")
                print("Response:", response.json())
            else:
                print("Server responded with status code:", response.status_code)
                print("Details:", response.text)

        elif task == "extract_attributes":
                
                print("Collecting audio files...")
                #user_audio_map = collect_audio_files(LIBRISPEECH_ROOT) # Librispeech
                train_split = collect_audio_files_IAMI_enroll(IAMI_ENROLL_FILES) # Gideon test


                #print("Splitting into train/test...")   #for librispeech
                #train_split, test_split = split_data(user_audio_map)   #For Libspeech

                test_split = collect_audio_files_IAMI_test(IAMI_TEST_FILES)#Gideon test

                # Save splits for later useS
                with open(TRAIN_SPLIT_FILE, "w") as f:
                    json.dump(train_split, f)
                with open(TEST_SPLIT_FILE, "w") as f:
                    json.dump(test_split, f)
                
                train_split_file = open(TRAIN_SPLIT_FILE, 'r') #for gideon test
                train_split = json.load(train_split_file) #for gideon test

                # Prepare JSON for upload (base64 encode)
                encoded_json = {}
                for user_id, files in train_split.items():
                    encoded_json[user_id] = []
                    for path in files:
                        try:
                            encoded_json[user_id].append({
                                "filename": os.path.basename(path),
                                "content": encode_file_to_base64(path)
                            })
                        except Exception as e:
                            print(f"Failed to encode file {path}: {e}")

                print("Sending data to enrollment endpoint...")
                headers = {"Content-Type": "application/json"}
                response = requests.post(
                    "http://localhost:8000/speaker-ID/extract_attributes",
                    headers=headers,
                    data=json.dumps(encoded_json)
                )

                if response.status_code == 200:
                    print("Enrollment successful.")
                    print(response.json())
                else:
                    print("Enrollment failed.")
                    print("Status code:", response.status_code)
                    print("Response:", response.text)
                

        elif task == "identify":
                print("Loading test split...")
                test_split = load_test_split(TEST_SPLIT_FILE)

                print("Preparing audio files for identification...")
                encoded_query_json = {}
                for user_id, files in test_split.items():
                    encoded_query_json[user_id] = []
                    for path in files:
                        try:
                            encoded_query_json[user_id].append({
                                "filename": os.path.basename(path),
                                "content": encode_file_to_base64(path)
                            })
                        except Exception as e:
                            print(f"Failed to encode file {path}: {e}")

                print("Sending data to identification endpoint...")
                headers = {"Content-Type": "application/json"}
                response = requests.post(
                    f"{BASE_URL}/speaker-ID/identify",
                    headers=headers,
                    data=json.dumps(encoded_query_json)
                )

                if response.status_code == 200:
                    print("Identification successful.")
                    results = response.json()
                    for filename, matches in results.items():
                        print(f"{filename} → {matches}")
                else:
                    print("Identification failed.")
                    print("Status code:", response.status_code)
                    print("Response:", response.text)

        elif task == "create_collection":
            print("Create a new collection in Chroma DB")
            if not collection_name:
                raise ValueError("Collection name must be provided for creation.")
            response = requests.post(
                f"{BASE_URL}/speaker-ID/collection/create",  
                json={"name": collection_name}               
            )
            print("Status code:", response.status_code)
            try:
                print("Response:", response.json())
            except Exception:
                print("Non-JSON response:", response.text)

        elif task == "delete_collection":
            print("Delete a collection in Chroma DB")
            if not collection_name:
                raise ValueError("Collection name must be provided for deletion.")
            response = requests.delete(
                f"{BASE_URL}/speaker-ID/collection/delete",  
                json={"name": collection_name}               
            )
            print("Status code:", response.status_code)
            try:
                print("Response:", response.json())
            except Exception:
                print("Non-JSON response:", response.text)

        elif task == "switch_collection":
            print("Switch to a different collection in Chroma DB")
            if not collection_name:
                raise ValueError("Collection name must be provided for switching.")
            response = requests.post(
                f"{BASE_URL}/speaker-ID/collection/switch",  
                json={"name": collection_name}               
            )
            print("Status code:", response.status_code)
            try:
                print("Response:", response.json())
            except Exception:
                print("Non-JSON response:", response.text)
        
        elif task == "current_collection":
            print("Get the current active collection in Chroma DB")
            response = requests.get(f"{BASE_URL}/speaker-ID/collection/current")
            if response.status_code == 200:
                print("Current collection:", response.json())
            else:
                print("Failed to get current collection.")
                print("Status code:", response.status_code)
                print("Response:", response.text)

        elif task == "list_collections":
            print("List all available collections:")
            response = requests.get(
                f"{BASE_URL}/speaker-ID/collection/list"         
            )
            if response.status_code == 200:
                collections = response.json().get("collections", [])
                print("Available collections:", collections)
            else:
                print("Failed to list collections.")
                print("Status code:", response.status_code)
                print("Response:", response.text)

        elif task == "list_users":
            print("List all enrolled users to the active collection:")
            response = requests.get(f"{BASE_URL}/speaker-ID/users")
            if response.status_code == 200:
                users = response.json().get("users", [])
                print("Enrolled users:", users)
            else:
                print("Failed to list users.")
                print("Status code:", response.status_code)
                print("Response:", response.text)
        
        elif task == "delete_user_embeddings":
            print("Delete all embeddings for a specific user.")
            if not user_id:
                raise ValueError("User ID must be provided for deletion.")
            response = requests.delete(
                f"{BASE_URL}/speaker-ID/user/delete",  
                json={"user_id": user_id}               
            )
            print("Status code:", response.status_code)
            try:
                print("Response:", response.json())
            except Exception:
                print("Non-JSON response:", response.text)

    except ValueError as e:
        print(e)
