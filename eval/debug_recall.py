import json
import sys
sys.path.insert(0, "C:/Users/Werghi Amine/Documents/Qoder/2026-12-04/93e0aab0")

# Direct import to access the engine
import src.retrieve as retrieve_module
from eval.run_eval import load_dataset

# Force engine initialization
retrieve_module.retrieve("test", mode="dense")
_engine = retrieve_module._engine
print(f"Engine initialized: {_engine is not None}\n")

def print_chunk_info(doc_id, chunk_id, label):
    print(f"\n--- {label} ---")
    chunk_id_str = f"{doc_id}_{chunk_id}"
    if chunk_id_str in _engine.ids:
        idx = _engine.ids.index(chunk_id_str)
        text = _engine.documents[idx]
        print(f"Text: {text[:200]}...")
    else:
        print(f"Chunk {chunk_id_str} NOT FOUND in index!")

dataset = load_dataset("C:/Users/Werghi Amine/Documents/Qoder/2026-12-04/93e0aab0/eval/dataset.jsonl")
print("Evaluating first 8 questions:\n")
for i, entry in enumerate(dataset[:8]):
    print(f"[{i}] Q: {entry['question']}")
    print(f"  Gold: doc={entry['gold_doc_id']} chunk={entry['gold_chunk_id']}")
    print_chunk_info(entry['gold_doc_id'], entry['gold_chunk_id'], "Gold")
    for mode in ["dense", "hybrid", "rerank"]:
        results = retrieve_module.retrieve(entry['question'], mode=mode)
        ids = [r['id'] for r in results]
        print(f"  {mode.upper()} top-5: {ids}")
    print("-" * 40)
