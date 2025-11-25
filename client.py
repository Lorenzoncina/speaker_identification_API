"""
Script Name: client.py
Description: Test script for the Speaker Identification API.
Manual Workflow: Enroll -> Copy IDs -> Identify by passing IDs as arguments.

Date: 25/11/2025
"""
import os
import json
import argparse
import requests
from collections import defaultdict
import base64

BASE_URL = "http://localhost:8000"

# Directories for Enrollment
# (We only need these for the 'extract_attributes' task to find files to upload)
IAMI_TEST_FILES = "/home/lorenzo-concina/development/datasets/Voice_recording_three_suspects/Clean_audio_probe_audios"

def collect_audio_files(root_dir):
    """
    Collects all .wav files from a directory and groups them by user ID (prefix).
    """
    user_audio_map = defaultdict(list)
    try:
        for filename in os.listdir(root_dir):
            if filename.lower().endswith(".wav"):
                speaker_id = filename.split("_")[0]
                full_path = os.path.join(root_dir, filename)
                user_audio_map[speaker_id].append(full_path)
    except FileNotFoundError:
        print(f"Warning: Directory not found at {root_dir}")
    return dict(user_audio_map)

def encode_file_to_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Client for the Speaker Identification API')
    
    # Task selection
    parser.add_argument('--task', required=True, choices=[
        'check_connection', 'extract_attributes', 'identify', 'list_users', 'delete_user_embeddings'
    ], help='Task to be performed.')
    
    # Arguments for specific tasks
    parser.add_argument('--userid', required=False, help='User ID required for deleting a user.')
    
    # NEW: Accepts a list of IDs for identification
    parser.add_argument('--query_ids', nargs='+', required=False, 
                        help='List of ChromaDB IDs to identify (space separated).')

    args = parser.parse_args()
    task = args.task
    
    try:
        if task == "check_connection":
            print("Checking server connection...")
            response = requests.get(f"{BASE_URL}/speaker-ID/")
            response.raise_for_status()
            print("Server connection successful.")
            print(response.json())

        elif task == "extract_attributes":
            # ---------------------------------------------------------
            # ENROLLMENT: Upload files -> Print IDs for the user
            # ---------------------------------------------------------
            print("Collecting audio files for enrollment...")
            
            # Change this path if you want to enroll a different folder
            files_to_enroll = collect_audio_files(IAMI_TEST_FILES) 
            
            if not files_to_enroll:
                print(f"No files found to enroll in {IAMI_TEST_FILES}")
                exit()

            encoded_json = {}
            for user, files in files_to_enroll.items():
                encoded_json[user] = []
                for path in files:
                    encoded_json[user].append({
                        "filename": os.path.basename(path),
                        "content": encode_file_to_base64(path)
                    })
            
            print(f"Uploading {sum(len(v) for v in files_to_enroll.values())} files...")
            headers = {"Content-Type": "application/json"}
            response = requests.post(
                f"{BASE_URL}/speaker-ID/extract_attributes",
                headers=headers,
                data=json.dumps(encoded_json)
            )
            response.raise_for_status()
            
            data = response.json()
            attributes = data.get("extracted_attributes", {})

            if attributes:
                print("\n✅ Enrollment Successful.")
                print("\n--- generated IDs ---")
                
                all_generated_ids = []
                
                for u_id, file_list in attributes.items():
                    print(f"👤 User: {u_id}")
                    for file_info in file_list:
                        fid = file_info.get('id')
                        fname = file_info.get('filename')
                        print(f"   📄 {fname} -> {fid}")
                        if fid:
                            all_generated_ids.append(fid)
                    print("-" * 20)

                # PRINT THE READY-TO-USE COMMAND
                print("\n📋 COPY-PASTE THIS COMMAND TO IDENTIFY THESE FILES:")
                ids_string = " ".join(all_generated_ids)
                print(f"\npython client.py --task identify --query_ids {ids_string}\n")

        elif task == "identify":
            # ---------------------------------------------------------
            # IDENTIFY: Use IDs provided in arguments
            # ---------------------------------------------------------
            if not args.query_ids:
                print("❌ Error: You must provide IDs to identify.")
                print("Usage: python client.py --task identify --query_ids <ID1> <ID2> ...")
                exit()

            print(f"Sending {len(args.query_ids)} IDs to /identify endpoint...")
            
            identify_payload = {
                "query_ids": args.query_ids,
                "top_k": 5 
            }

            headers = {"Content-Type": "application/json"}
            response = requests.post(
                f"{BASE_URL}/speaker-ID/identify",
                headers=headers,
                data=json.dumps(identify_payload)
            )
            response.raise_for_status()
            
            identify_results = response.json()
            results_list = identify_results.get("results", [])
            
            print("\n🔍 Identification Results:")
            for result in results_list:
                qid = result.get('query_id')
                matches = result.get('matches')
                
                print(f"   🆔 Query ID: {qid}")
                print(f"      👉 Matches: {matches}")
                print("-" * 20)

        elif task == "list_users":
            response = requests.get(f"{BASE_URL}/speaker-ID/users")
            response.raise_for_status()
            print("Enrolled users:", response.json().get("users", []))

        elif task == "delete_user_embeddings":
            if not args.userid:
                raise ValueError("User ID must be provided for deletion. Use --userid <id>")
            print(f"Deleting user: {args.userid}...")
            response = requests.delete(
                f"{BASE_URL}/speaker-ID/user/delete",
                json={"user_id": args.userid}
            )
            response.raise_for_status()
            print(response.json())

    except ValueError as e:
        print(f"Error: {e}")
    except requests.exceptions.HTTPError as e:
        print(f"HTTP Error: {e.response.status_code} {e.response.reason}")
        print("Details:", e.response.text)
    except requests.exceptions.ConnectionError:
        print(f"Error: Could not connect to {BASE_URL}")