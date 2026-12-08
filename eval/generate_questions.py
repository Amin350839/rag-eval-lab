"""Fill the eval dataset with Claude-generated questions for each chunk."""
import json
import os
import sys
import time
import urllib.request
import urllib.error
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings
from src.ingest import chunk_text, load_documents, clean_text, MIN_PROSE_LEN

OUTPUT_PATH = PROJECT_ROOT / "eval" / "dataset.jsonl"
BACKUP_PATH = PROJECT_ROOT / "eval" / "dataset_old.jsonl"
SEED = 42
NUM_CHUNKS = 40
MIN_FILES = 10


def call_llm(chunk_text):
    prompt = f'Given this document chunk, write a single question that ONLY this chunk can answer. Do not use phrases like "a certain", "the specified", "this", "the above", "the following", "the given", "according to the text/passage". Do not copy exact wording. Output only the question ending with a question mark.\n\nChunk:\n{chunk_text}\n\nQuestion:'
    sysmsg = 'You output ONLY one interrogative question ending with a question mark. No reasoning, no preamble.'
    payload={"model":os.environ.get('CLAUDE_MODEL', 'claude-sonnet-4-5'),"max_tokens":120,"system":sysmsg,"messages":[{"role":"user","content":prompt}]}
    
    url = f'{settings.anthropic_base_url}/v1/messages'
    headers = {
        "content-type": "application/json",
        "x-api-key": os.environ.get('ANTHROPIC_API_KEY'),
        "anthropic-version": "2023-06-01"
    }
    
    req=urllib.request.Request(url,data=json.dumps(payload).encode(),headers=headers,method="POST")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req,timeout=60) as resp:
                d=json.loads(resp.read().decode())
                parts=[b.get("text","") for b in d.get("content",[]) if isinstance(b,dict) and b.get("type")=="text"]
                return "".join(parts).strip()
        except Exception as e:
            if attempt == 2: raise
            print(f"  Attempt {attempt+1} error: {e}")
            time.sleep(2 * (attempt + 1))
    return ""

def validate_question(q, chunk):
    if not q or not q.endswith('?') or '\n' in q or len(q) > 200: return False, 'formatting/length'
    q_lower = q.lower()
    for phrase in ['a certain', 'the specified', 'this', 'the above', 'the following', 'the given', 'according to the text', 'according to the passage']:
        if phrase in q_lower: return False, f'forbidden phrase: {phrase}'
    if any(s in q_lower for s in ['let me', 'i need to', 'the chunk', 'okay,', 'hmmm']):
        return False, 'reasoning marker'
    # Check 6+ word direct copy
    words = re.findall(r'\w+', q_lower)
    chunk_words = re.findall(r'\w+', chunk.lower())
    for i in range(len(words)-5):
        seq = words[i:i+6]
        for j in range(len(chunk_words)-5):
            if seq == chunk_words[j:j+6]:
                return False, '6+ word copy'
    return True, 'ok'

def is_ambiguous(q, gold_id):
    # Rule 2d: Retrieve top 5 with dense search; ask judge if any chunk OTHER than gold_id fully answers q
    results = retrieve(q, mode='dense', top_k=5)
    retrieved_ids = [r['id'] for r in results]
    
    # Fetch content of non-gold chunks in top 5
    other_chunks = []
    for rid in retrieved_ids:
        if rid != gold_id:
            try:
                # Find chunk text using _engine.ids and _engine.documents (which are loaded in retrieve)
                idx = _engine.ids.index(rid)
                other_chunks.append((rid, _engine.documents[idx]))
            except ValueError:
                pass
                
    if not other_chunks:
        return False
        
    other_text_block = '\n\n'.join([f'Chunk ID {cid}:\n{ctxt}' for cid, ctxt in other_chunks])
    judge_prompt = f'Question: {q}\n\nCandidate Chunks:\n{other_text_block}\n\nDoes ANY of the candidate chunks above fully answer the question? Reply with ONLY "YES" or "NO".'
    try:
        ans = call_llm(judge_prompt, sysmsg='You are a precise evaluator. Reply ONLY YES or NO.')
        if 'YES' in ans:
            return True
    except Exception as e:
        print(f'Judge error: {e}')
    return False

def main() -> None:
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        entries = [json.loads(line) for line in f if line.strip()]

    print(f"Loaded {len(entries)} entries, generating questions...")

    client = ClaudeClient(
        base_url=settings.anthropic_base_url,
        api_key=settings.anthropic_api_key,
    )

    # Reload engine for accurate IDs and texts
    from src.retrieve import _engine
    _engine = retrieve_module._engine # This line is needed to ensure _engine is initialized
    
    generated_count = 0
    rejections = {'a': 0, 'b': 0, 'c': 0, 'd': 0}
    final_dataset = []
    
    # Track usage to satisfy Rule 2c (max 2 per file, min 3 between chunks)
    doc_counts = {} # doc_id -> count
    used_chunks = {} # doc_id -> list of chunk_ids

    chunk_idx = 0
    while len(final_dataset) < NUM_CHUNKS and chunk_idx < len(all_chunks):
        chunk = all_chunks[chunk_idx]
        chunk_idx += 1
        doc_id = chunk['doc_id']
        chunk_id = chunk['chunk_id']
        chunk_text = chunk['text']

        # Rule 2a: Check if gold label is valid
        gid = f'{doc_id}_{chunk_id}'
        if gid not in _engine.ids or not chunk_text.strip() or 'Chunk missing or invalid' in chunk_text:
            rejections['a'] += 1
            continue
        
        # Check 2c: Max 2 questions per file
        if doc_counts.get(doc_id, 0) >= 2:
            rejections['c'] += 1
            continue
            
        # Check 2c: No two gold chunks within 3 chunk positions in same file
        too_close = False
        for existing_cid in used_chunks.get(doc_id, []):
            if abs(existing_cid - chunk_id) <= 3:
                too_close = True
                break
        if too_close:
            rejections['c'] += 1
            continue

        # Attempt to generate valid question
        passed = False
        for attempt in range(3):
            generated_count += 1
            try:
                q = call_llm(chunk['text'])
                ok, reason = validate_question(q, chunk['text'])
                if not ok:
                    rejections['b'] += 1
                    continue
                
                # Check 2d: Judge ambiguity
                if is_ambiguous(q, gid):
                    rejections['d'] += 1
                    continue
                    
                # If all checks pass
                passed = True
                final_dataset.append({
                    'question': q,
                    'gold_doc_id': doc_id,
                    'gold_chunk_id': chunk_id,
                    'gold_chunk_text': chunk_text,
                })
                doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
                used_chunks.setdefault(doc_id, []).append(chunk_id)
                print(f'[{len(final_dataset)}/{NUM_CHUNKS}] doc={doc_id} chunk={chunk_id} OK')
                break
            except Exception as e:
                print(f'  Attempt {attempt+1} error: {e}')
                time.sleep(2)
    
    if not passed and len(final_dataset) < NUM_CHUNKS:
        print("WARNING: Could not generate enough valid questions. Stopping early.")

    # Write final dataset
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        for entry in final_dataset:
            f.write(json.dumps(entry) + '\n')

    print(f'\n=== GENERATION & VALIDATION SUMMARY ===')
    print(f'Generated attempts: {generated_count}')
    print(f'Rejected by Rule 2a (invalid/empty): {rejections['a']}')
    print(f'Rejected by Rule 2b (phrase/copy/formatting): {rejections['b']}')
    print(f'Rejected by Rule 2c (file count / chunk spacing): {rejections['c']}')
    print(f'Rejected by Rule 2d (ambiguous in dense search): {rejections['d']}')
    print(f'Final dataset size: {len(final_dataset)}')
    print(f'Files in final sample: {sorted({d['gold_doc_id'] for d in final_dataset})}')


if __name__ == "__main__":
    main()
