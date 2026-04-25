# app/evaluation.py
def recall_at_k(retrieved_clause_ids, expected_clause_ids, k=5):
    retrieved_top_k = retrieved_clause_ids[:k]
    expected_set = set(expected_clause_ids)
    if not expected_set:
        return 0.0
    hits = sum(1 for cid in retrieved_top_k if cid in expected_set)
    return hits / len(expected_set)


def clause_retrieval_accuracy(retrieved_clause_ids, expected_clause_ids, k=5):
    retrieved_top_k = retrieved_clause_ids[:k]
    expected_set = set(expected_clause_ids)
    if not retrieved_top_k:
        return 0.0
    hit = any(cid in expected_set for cid in retrieved_top_k)
    return 1.0 if hit else 0.0