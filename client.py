"""
Script Name: client.py
Description: Test script for the Speaker Identification API.
Date: 30/09/2025 (Updated: 17/11/2025)
"""
import os
import json
import argparse
import requests
from collections import defaultdict
import random
import base64

BASE_URL = "http://localhost:8000"
LIBRISPEECH_ROOT = "/home/lconcina/datasets/LibriSpeech/test-other"
TRAIN_SPLIT_FILE = "enrollment_data/train_split.json"
IAMI_ENROLL_FILES = "/home/lorenzo-concina/development/datasets/Voice_recording_three_suspects/Audio_to_enroll"  # Gideon test dataset
IAMI_TEST_FILES = "/home/lorenzo-concina/development/datasets/Voice_recording_three_suspects/Clean_audio_probe_audios"       # Gideon test dataset
TEST_SPLIT_FILE = "enrollment_data/test_split.json"

def collect_audio_files_IAMI_enroll(root_dir):
    """
    This function collects audio files for enrollment from a directory.
    """
    user_audio_map = defaultdict(list)
    try:
        for filename in os.listdir(root_dir):
            if filename.lower().endswith(".wav"):
                speaker_id = filename.split("_")[0]
                full_path = os.path.join(root_dir, filename)
                user_audio_map[speaker_id].append(full_path)
    except FileNotFoundError:
        print(f"Warning: Enrollment directory not found at {root_dir}")
    return dict(user_audio_map)

def collect_audio_files_IAMI_test(root_dir):
    """
    This function collects audio files for testing from a directory.
    """
    user_audio_map = defaultdict(list)
    try:
        for filename in os.listdir(root_dir):
            if filename.lower().endswith(".wav"):
                speaker_id = filename.split("_")[0]
                full_path = os.path.join(root_dir, filename)
                user_audio_map[speaker_id].append(full_path)
    except FileNotFoundError:
        print(f"Warning: Test directory not found at {root_dir}")
    return dict(user_audio_map)

def encode_file_to_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

def load_test_split(path):
    with open(path, "r") as f:
        return json.load(f)

if __name__ == "__main__":
    # Define the script interface with the updated task list
    parser = argparse.ArgumentParser(description='Client for the Speaker Identification API')
    parser.add_argument('--task', help='Task to be performed by the server.', required=True, choices=[
        'check_connection', 'extract_attributes', 'identify', 'list_users', 'delete_user_embeddings'
    ])
    parser.add_argument('--userid', help='User ID required for deleting a user.', required=False)

    args = parser.parse_args()
    task = args.task
    user_id = args.userid

    try:
        if task == "check_connection":
            print("Checking server connection...")
            response = requests.get(f"{BASE_URL}/speaker-ID/")
            response.raise_for_status()
            print("Server connection successful.")
            print("Response:", response.json())

        elif task == "extract_attributes":
            print("Collecting audio files for enrollment...")
            train_split = collect_audio_files_IAMI_enroll(IAMI_ENROLL_FILES)
            test_split = collect_audio_files_IAMI_test(IAMI_TEST_FILES)

            if not train_split:
                print("No enrollment files found. Please check the IAMI_ENROLL_FILES path.")
                exit()

            # Save splits for later use
            os.makedirs(os.path.dirname(TRAIN_SPLIT_FILE), exist_ok=True)
            with open(TRAIN_SPLIT_FILE, "w") as f: json.dump(train_split, f)
            with open(TEST_SPLIT_FILE, "w") as f: json.dump(test_split, f)
            print(f"Enrollment and test splits saved to {TRAIN_SPLIT_FILE} and {TEST_SPLIT_FILE}")

            # Prepare JSON for upload (base64 encode)
            encoded_json = {}
            for user, files in train_split.items():
                encoded_json[user] = []
                for path in files:
                    encoded_json[user].append({
                        "filename": os.path.basename(path),
                        "content": encode_file_to_base64(path)
                    })
            
            print("Sending data to the /extract_attributes endpoint (enrollment)...")
            headers = {"Content-Type": "application/json"}
            response = requests.post(
                f"{BASE_URL}/speaker-ID/extract_attributes", # This URL is correct
                headers=headers,
                data=json.dumps(encoded_json)
            )
            response.raise_for_status()
            
            print("\n Enrollment successful.")
            data = response.json()
            status = data.get("status")
            enrolled_users = data.get("enrolled_users", [])
            attributes = data.get("extracted_attributes", {})

            print(f"   Status: {status}")
            print(f"   Enrolled Users: {enrolled_users}")
            
            if attributes:
                print("\n--- Extracted Attributes ---")
                for u_id, file_list in attributes.items():
                    print(f"👤 User ID: {u_id}")
                    for file_info in file_list:
                        filename = file_info.get('filename')
                        attr_dict = file_info.get('attributes', {})
                        print(f"  - 🎵 File: {filename}")
                        for key, value in attr_dict.items():
                            print(f"    - {key.capitalize()}: {value}")
                    print("-" * 28)

        # --- MODIFIED 'identify' TASK ---
        elif task == "identify":
            print("Loading test split for identification...")
            try:
                test_split = load_test_split(TEST_SPLIT_FILE)
            except FileNotFoundError:
                print(f"Test split file not found at {TEST_SPLIT_FILE}. Please run the 'extract_attributes' task first to create it.")
                exit()

            # 1. Prepare payload for /extract_query_attributes
            audio_files_payload = {"audio_files": []}
            for user, files in test_split.items():
                for path in files:
                    audio_files_payload["audio_files"].append({
                        "filename": os.path.basename(path),
                        "content": encode_file_to_base64(path)
                    })
            
            if not audio_files_payload["audio_files"]:
                print("No test files found to identify.")
                exit()

            print(f"Sending {len(audio_files_payload['audio_files'])} files to /extract_query_attributes to get embeddings...")
            headers = {"Content-Type": "application/json"}
            response = requests.post(
                f"{BASE_URL}/speaker-ID/extract_query_attributes",
                headers=headers,
                data=json.dumps(audio_files_payload)
            )
            response.raise_for_status()
            
            query_data = response.json()
            results = query_data.get("results", [])
            
            if not results:
                print("API returned no query attributes or embeddings.")
                exit()

            # 2. Extract embeddings and filenames from the response
            query_embeddings = [res['embedding'] for res in results]
            filenames_in_order = [res['filename'] for res in results]
            print(f"Successfully extracted {len(query_embeddings)} query embeddings.")

            # 3. Prepare payload for /identify
            identify_payload = {
                "query_embeddings": query_embeddings,
                "top_k": 5 
            }

            # 4. Call the /identify endpoint
            print("Sending embeddings to the /identify endpoint...")
            response = requests.post(
                f"{BASE_URL}/speaker-ID/identify",
                headers=headers,
                data=json.dumps(identify_payload)
            )
            response.raise_for_status()
            
            print("Identification successful. Results:")
            identify_results = response.json()
            match_lists = identify_results.get("matches", [])
            
            # 5. Map the results back to the original filenames
            for filename, matches in zip(filenames_in_order, match_lists):
                print(f"   {filename} → {matches}")

        elif task == "list_users":
            print("Listing all enrolled users...")
            response = requests.get(f"{BASE_URL}/speaker-ID/users")
            response.raise_for_status()
            users = response.json().get("users", [])
            print("Enrolled users:", users)

        elif task == "delete_user_embeddings":
            if not user_id:
                raise ValueError("User ID must be provided for deletion. Use --userid <id>")
            print(f"Deleting all embeddings for user: {user_id}...")
            response = requests.delete(
                f"{BASE_URL}/speaker-ID/user/delete",
                json={"user_id": user_id}
            )
            response.raise_for_status()
            print("Deletion successful.")
            print(response.json())

    except ValueError as e:
        print(f"Error: {e}")
    except requests.exceptions.HTTPError as e:
        print(f"HTTP Error: {e.response.status_code} {e.response.reason}")
        try:
            print("   Details:", e.response.json())
        except json.JSONDecodeError:
            print("   Details:", e.response.text)
    except requests.exceptions.ConnectionError:
        print(f"Error: Connection to the server could not be established at {BASE_URL}")