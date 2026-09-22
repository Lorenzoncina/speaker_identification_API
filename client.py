"""
Script Name: client.py
Description: Test script for the IAMI Compliant Speaker Identification API.
Features: Attribute Extraction, Promotion to Enrollment, Retrieval by request_id, Identify, and Resolve.

Date: 10/12/2025
"""
import os
import json
import time
import argparse
import requests
import uuid
from datetime import datetime, timezone
from collections import defaultdict

BASE_URL = "http://localhost:8006"

# Directories
IAMI_TEST_FILES_ENROLL = "/home/lorenzo-concina/development/datasets/Voice_recording_three_suspects/Audio_to_enroll"
IAMI_TEST_FILES_PROBE = "/home/lorenzo-concina/development/datasets/Voice_recording_three_suspects/Audio_probe_1"

def collect_audio_files(root_dir):
    """Collects all .wav/.mp3 files from a directory and groups them by user ID (prefix)."""
    user_audio_map = defaultdict(list)
    try:
        for filename in os.listdir(root_dir):
            if filename.lower().endswith((".wav", ".mp3")):
                # Be careful with split if filename doesn't have underscore
                parts = filename.split("_")
                speaker_id = parts[0] if len(parts) > 0 else "unknown"
                full_path = os.path.join(root_dir, filename)
                user_audio_map[speaker_id].append(full_path)
    except FileNotFoundError:
        print(f"Warning: Directory not found at {root_dir}")
    return dict(user_audio_map)

def poll_extraction(request_id, timeout=600, interval=2.0):
    """
    Polls GET /speaker-ID/extract_attributes/{request_id} until the job leaves the 'processing' state.
    The extraction endpoint answers 202 when a job outlives EXTRACTION_WAIT_SECONDS.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        response = requests.get(f"{BASE_URL}/speaker-ID/extract_attributes/{request_id}")

        if response.status_code == 202:
            progress = response.json().get("progress") or {}
            if progress:
                print(f"       processing {progress.get('processed_files')}/{progress.get('total_files')}"
                      f" ({progress.get('percent')}%)")
            time.sleep(interval)
            continue

        if response.status_code != 200:
            print(f"❌ Error {response.status_code}: {response.text}")
            response.raise_for_status()

        return response.json()

    raise TimeoutError(f"Extraction {request_id} did not finish within {timeout}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Client for the IAMI Speaker Identification API')
    
    parser.add_argument('--task', required=True, choices=[
        'check_connection', 'extract_attributes', 'promote_to_enrollment', 'retrieve_by_request_id',
        'identify', 'resolve', 'list_users', 'delete_user_embeddings'
    ], help='Task to be performed.')
    
    parser.add_argument('--userid', required=False, help='Internal speaker label to delete (see list_users).')
    parser.add_argument('--query_id', required=False, help='A specific ChromaDB ID to identify or resolve.')
    parser.add_argument('--session_id', required=False, help='The session ID context for the probe.')
    parser.add_argument('--entry_ids', required=False, nargs='+', help='One or more entry ids to promote to enrollment, or to delete.')
    parser.add_argument('--request_id', required=False, help='The request_id of a previous extraction to retrieve, or to delete.')

    args = parser.parse_args()
    
    try:
        if args.task == "check_connection":
            print("Checking server connection...")
            response = requests.get(f"{BASE_URL}/speaker-ID/")
            print(response.json())

        # ==========================================
        # TASK 1: EXTRACT ATTRIBUTES (single entry point, stored as 'probe')
        # ==========================================
        elif args.task == "extract_attributes":
            print(f"\n--- Starting Attribute Extraction from {IAMI_TEST_FILES_ENROLL} ---")
            files_map = collect_audio_files(IAMI_TEST_FILES_ENROLL)
            
            if not files_map:
                print("No files found.")
                exit()

            for user_id, file_paths in files_map.items():
                print(f"\n Uploading {len(file_paths)} files for User: {user_id}...")

                req_data_dict = {
                    "case_id": user_id,
                    "session_id": str(uuid.uuid4()), 
                    "request_id": str(uuid.uuid4()),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "return_debug_info": True
                }
                
                # --- CONSTRUCTION OF MULTIPART PAYLOAD ---
                multipart_payload = [
                    ('request_data', (None, json.dumps(req_data_dict))), 
                ]
                
                opened_files = []
                try:
                    for fpath in file_paths:
                        f = open(fpath, "rb")
                        opened_files.append(f)
                        multipart_payload.append(('audios', (os.path.basename(fpath), f, 'audio/wav')))

                    response = requests.post(
                        f"{BASE_URL}/speaker-ID/extract_attributes",
                        files=multipart_payload
                    )

                    if response.status_code == 202:
                        # Slow job: it keeps running in the background, poll it until it is done
                        print(f"    Accepted (202), polling {req_data_dict['request_id']}...")
                        resp_json = poll_extraction(req_data_dict["request_id"])
                    else:
                        if response.status_code != 200:
                            print(f"❌ Error {response.status_code}: {response.text}")
                            response.raise_for_status()
                        resp_json = response.json()

                    if resp_json.get("status") == "failed":
                        print(f"    Failed: {resp_json.get('error')}")
                        continue

                    if resp_json.get("success"):
                        print(f"    Success")
                        for entry in resp_json.get("entries", []):
                            print(f"       Entry ID: {entry.get('id')}   (use it for promote_to_enrollment)")
                            print(f"       ID: {entry.get('collection_db_entry_id')}")
                            if entry.get("attributes"):
                                print("       Attributes:")
                                for attr in entry["attributes"]:
                                    name = attr.get("type", {}).get("name", "unknown")
                                    val = attr.get("values", ["N/A"])[0]
                                    conf = attr.get("confidences", [0.0])[0]
                                    
                                    # Format confidence to 3 decimal places if it's a float
                                    conf_str = f"{conf:.3f}" if isinstance(conf, float) else conf
                                    print(f"         - {name}: {val} (Confidence: {conf_str})")
                    else:
                        print(f"    Failed: {resp_json.get('message')}")

                finally:
                    for f in opened_files: f.close()

        # ==========================================
        # TASK 2: PROMOTE STORED ENTRIES TO ENROLLMENT
        # ==========================================
        elif args.task == "promote_to_enrollment":
            if not args.entry_ids:
                print(" Error: --entry_ids is required (one or more ids from an extract_attributes response).")
                exit()

            promote_payload = {
                "ids": args.entry_ids,
                "case_id": "manual_test",
                "session_id": args.session_id,
                "request_id": str(uuid.uuid4()),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "metadata": {}
            }

            print(f"\n--- Promoting {len(args.entry_ids)} entries to enrollment ---")

            response = requests.post(
                f"{BASE_URL}/speaker-ID/promote_to_enrollment",
                headers={"Content-Type": "application/json"},
                data=json.dumps(promote_payload)
            )

            if response.status_code != 200:
                print(f"❌ Error {response.status_code}: {response.text}")
                response.raise_for_status()

            resp_json = response.json()
            print(f"    {resp_json.get('message')}")
            for label, key in (("Promoted", "promoted"), ("Already enrolled", "already_enrolled"), ("Not found", "not_found")):
                for entry_id in resp_json.get(key, []):
                    print(f"       {label}: {entry_id}")

        # ==========================================
        # TASK 2b: RETRIEVE A PREVIOUS EXTRACTION
        # ==========================================
        elif args.task == "retrieve_by_request_id":
            if not args.request_id:
                print(" Error: --request_id is required.")
                exit()

            print(f"\n--- Retrieving entries for request_id {args.request_id} ---")
            response = requests.get(f"{BASE_URL}/speaker-ID/extract_attributes/{args.request_id}")

            resp_json = response.json()
            if response.status_code == 202:
                progress = resp_json.get("progress") or {}
                print(f"    Still processing {progress.get('processed_files', '?')}/"
                      f"{progress.get('total_files', '?')} files. Poll again in a moment.")
            elif response.status_code == 404:
                print(f"    {resp_json.get('message')}")
            elif response.status_code != 200:
                print(f"❌ Error {response.status_code}: {response.text}")
                response.raise_for_status()
            else:
                print(f"    {resp_json.get('message')}")
                for entry in resp_json.get("entries", []):
                    print(f"       Entry ID: {entry.get('id')}")
                    print(f"       ID: {entry.get('collection_db_entry_id')}")
                    for attr in entry.get("attributes", []):
                        name = attr.get("type", {}).get("name", "unknown")
                        val = attr.get("values", ["N/A"])[0]
                        conf = attr.get("confidences", [0.0])[0]
                        conf_str = f"{conf:.3f}" if isinstance(conf, float) else conf
                        print(f"         - {name}: {val} (Confidence: {conf_str})")
                    print("-" * 30)

        # ==========================================
        # TASK 3: IDENTIFY
        # ==========================================
        elif args.task == "identify":
            if not args.query_id:
                print(" Error: --query_id is required.")
                exit()

            current_session = args.session_id if args.session_id else str(uuid.uuid4())
            anchor_uuid = str(uuid.uuid4())

            identify_payload = {
                "case_id": "manual_test",
                "session_id": current_session,
                "request_id": str(uuid.uuid4()),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "metadata": {},
                "probe": {
                    "anchor_entry_id": anchor_uuid,
                    "entities": [
                        {
                            "id": anchor_uuid,
                            "collection_db_entry_id": args.query_id,
                            "collection": "voice_recording",
                            "attributes": []
                        }
                    ]
                },
                "max_results": 5
            }

            print(f"\n🔍 Identifying ID: {args.query_id} (Session: {current_session})")
            
            headers = {"Content-Type": "application/json"}
            response = requests.post(
                f"{BASE_URL}/speaker-ID/identify",
                headers=headers,
                data=json.dumps(identify_payload)
            )
            
            if response.status_code != 200:
                 print(f"❌ Error {response.status_code}: {response.text}")
                 response.raise_for_status()

            resp_json = response.json()
            
            print("\n--- RESULTS ---")
            if resp_json.get("success"):
                matches = resp_json.get("matches", [])
                if not matches:
                    print("   No matches found.")
                for m in matches:
                    score = m.get("final_score")
                    candidate = m.get("candidate_entry", {})
                    group = candidate.get("group_id")
                    db_id = candidate.get("collection_db_entry_id")
                    reasoning = m.get("reasoning", [""])[0]
                    
                    print(f"    User: {group} | Score: {score:.4f} | ID: {db_id}")
                    print(f"       {reasoning}")
                    print("-" * 30)
            else:
                print(f" Error: {resp_json.get('message')}")

        # ==========================================
        # TASK 4: RESOLVE (New Functionality)
        # ==========================================
        elif args.task == "resolve":
            if not args.query_id:
                print(" Error: --query_id is required.")
                exit()
            if not args.session_id:
                print(" Error: --session_id is required for Resolution.")
                exit()

            current_session = args.session_id
            anchor_uuid = str(uuid.uuid4())

            resolve_payload = {
                "case_id": "manual_test",
                "session_id": current_session,
                "request_id": str(uuid.uuid4()),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "metadata": {},
                "probe": {
                    "anchor_entry_id": anchor_uuid,
                    "entities": [
                        {
                            "id": anchor_uuid,
                            "collection_db_entry_id": args.query_id,
                            "collection": "voice_recording",
                            "attributes": []
                        }
                    ]
                },
                "max_results": 5
            }

            print(f"\n🔍 Resolving ID: {args.query_id} (Session: {current_session})")
            
            headers = {"Content-Type": "application/json"}
            # Notice the endpoint change here
            response = requests.post(
                f"{BASE_URL}/speaker-ID/resolve",
                headers=headers,
                data=json.dumps(resolve_payload)
            )
            
            if response.status_code != 200:
                 print(f"❌ Error {response.status_code}: {response.text}")
                 response.raise_for_status()

            resp_json = response.json()
            
            print("\n--- RESOLUTION RESULTS ---")
            if resp_json.get("success"):
                matches = resp_json.get("matches", [])
                if not matches:
                    print("   No local matches found in this session.")
                for m in matches:
                    score = m.get("final_score")
                    candidate = m.get("candidate_entry", {})
                    # group might be 'unknown' or a temporary label in probe logic
                    group = candidate.get("group_id")
                    db_id = candidate.get("collection_db_entry_id")
                    reasoning = m.get("reasoning", [""])[0]
                    
                    print(f"    Match | Score: {score:.4f} | ID: {db_id}")
                    print(f"       {reasoning}")
                    print("-" * 30)
            else:
                print(f" Error: {resp_json.get('message')}")

        elif args.task == "list_users":
            response = requests.get(f"{BASE_URL}/speaker-ID/users")
            rows = response.json().get("users", [])
            if not rows:
                print("Nothing stored.")
            else:
                print(f"{'data_type':<10} {'media_id':<40} user_id")
                for row in rows:
                    print(f"{row.get('data_type', ''):<10} {str(row.get('media_id')):<40} {row.get('user_id')}")

        elif args.task == "delete_user_embeddings":
            # Any one of these identifies what to remove
            if args.userid:
                payload = {"user_id": args.userid}
            elif args.entry_ids:
                payload = {"ids": args.entry_ids}
            elif args.request_id:
                payload = {"request_id": args.request_id}
            else:
                raise ValueError("Provide --userid, --entry_ids or --request_id")

            response = requests.request("DELETE", f"{BASE_URL}/speaker-ID/user/delete", json=payload)
            if response.status_code != 200:
                print(f"❌ Error {response.status_code}: {response.text}")
                response.raise_for_status()
            print(response.json().get("message"))

    except Exception as e:
        print(f"Error: {e}")