"""
Script Name: client.py
Description: Updated Test script for the IAMI Compliant Speaker Identification API.
Manual Workflow: Enroll -> Copy IDs -> Identify by passing IDs as arguments.

Date: 10/12/2025
"""
import os
import json
import argparse
import requests
import uuid
from datetime import datetime
from collections import defaultdict

BASE_URL = "http://localhost:8000"

# Directories for Enrollment
IAMI_TEST_FILES = "/home/lorenzo-concina/development/datasets/Voice_recording_three_suspects/Audio_to_enroll"

def collect_audio_files(root_dir):
    """
    Collects all .wav files from a directory and groups them by user ID (prefix).
    """
    user_audio_map = defaultdict(list)
    try:
        for filename in os.listdir(root_dir):
            if filename.lower().endswith(".wav") or filename.lower().endswith(".mp3"):
                # Assuming filename format: UserID_RecordingName.wav
                speaker_id = filename.split("_")[0]
                full_path = os.path.join(root_dir, filename)
                user_audio_map[speaker_id].append(full_path)
    except FileNotFoundError:
        print(f"Warning: Directory not found at {root_dir}")
    return dict(user_audio_map)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Client for the IAMI Speaker Identification API')
    
    parser.add_argument('--task', required=True, choices=[
        'check_connection', 'extract_attributes', 'identify', 'list_users', 'delete_user_embeddings'
    ], help='Task to be performed.')
    
    parser.add_argument('--userid', required=False, help='User ID required for deleting a user.')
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
            # ENROLLMENT: Multipart Upload -> Print IDs for the user
            # ---------------------------------------------------------
            print("Collecting audio files for enrollment...")
            files_to_enroll = collect_audio_files(IAMI_TEST_FILES) 
            
            if not files_to_enroll:
                print(f"No files found to enroll in {IAMI_TEST_FILES}")
                exit()

            all_generated_ids = []

            # The new API is designed to process one "Case" (User) at a time per request.
            # We iterate through the users found in the folder and send one request per user.
            for user_id, file_paths in files_to_enroll.items():
                print(f"\n📤 Uploading {len(file_paths)} files for User: {user_id}...")

                # 1. Prepare the JSON string for 'request_data'
                # We map the local 'user_id' to the IAMI 'case_id'
                req_data_dict = {
                    "case_id": user_id,
                    "session_id": str(uuid.uuid4()),
                    "request_id": str(uuid.uuid4()),
                    "timestamp": datetime.now().isoformat(),
                    "return_debug_info": True
                }
                
                # 2. Prepare the Files for Multipart upload
                # requests.post expects a list of tuples: ('audios', (filename, file_object, content_type))
                files_payload = []
                opened_files = [] # Keep track to close them later

                try:
                    for fpath in file_paths:
                        f = open(fpath, "rb")
                        opened_files.append(f)
                        filename = os.path.basename(fpath)
                        # Tuple format: (field_name, (filename, file_obj, content_type))
                        files_payload.append(('audios', (filename, f, 'audio/wav')))

                    # 3. Send Request
                    # Note: We do NOT set Content-Type header manually; requests does it for multipart
                    response = requests.post(
                        f"{BASE_URL}/speaker-ID/extract_attributes",
                        data={"request_data": json.dumps(req_data_dict)},
                        files=files_payload
                    )
                    response.raise_for_status()
                    
                    # 4. Parse IAMI Response Structure
                    resp_json = response.json()

                    # --- ADDED: PRINT RAW RESPONSE ---
                    print("\n--- RAW API RESPONSE ---")
                    print(json.dumps(resp_json, indent=2))
                    print("--------------------------\n")
                    
                    if resp_json.get("success"):
                        print(f"   ✅ Success for {user_id}")
                        entries = resp_json.get("entries", [])
                        
                        for entry in entries:
                            # The ID we need for identification is the one stored in ChromaDB
                            # In endpoints.py, we mapped this to 'collection_db_entry_id'
                            chroma_id = entry.get("collection_db_entry_id")
                            
                            # Find the attribute that contains the filename (we stored it in metadata/notes usually, 
                            # but looking at endpoints.py, strictly speaking filename isn't in IAMI attributes 
                            # unless we check the debug info or trust the order. 
                            # For visualization here, we'll just print the ID.)
                            print(f"      📄 ID: {chroma_id}")
                            
                            if chroma_id:
                                all_generated_ids.append(chroma_id)
                    else:
                        print(f"   ❌ Failed for {user_id}: {resp_json.get('message')}")

                finally:
                    # Close all file handles
                    for f in opened_files:
                        f.close()

            if all_generated_ids:
                print("\n" + "="*50)
                print("📋 COPY-PASTE THIS COMMAND TO IDENTIFY THESE FILES:")
                print("="*50)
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
            # Using custom request since DELETE with body is standard but requests handles it well
            response = requests.request(
                "DELETE",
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