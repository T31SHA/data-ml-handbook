"""Decode BIO tags and calculate exact typed entity-span F1."""
from sklearn.metrics import precision_recall_fscore_support


def bio_spans(tags):
    spans = []
    start = None
    entity_type = None
    for index, tag in enumerate([*tags, "O"]):
        prefix, _, kind = tag.partition("-")
        valid_i = prefix == "I" and kind == entity_type and start is not None
        if start is not None and not valid_i:
            spans.append((start, index, entity_type))
            start = None
            entity_type = None
        if prefix == "B" or (prefix == "I" and not valid_i):
            start = index
            entity_type = kind
    return spans


gold = ["B-PER", "I-PER", "O", "B-LOC", "O", "B-ORG", "I-ORG"]
predicted = ["B-PER", "I-PER", "O", "B-LOC", "O", "B-ORG", "O"]
gold_spans = set(bio_spans(gold))
predicted_spans = set(bio_spans(predicted))
labels = sorted(gold_spans | predicted_spans)
true = [int(span in gold_spans) for span in labels]
guess = [int(span in predicted_spans) for span in labels]
precision, recall, f1, _ = precision_recall_fscore_support(
    true, guess, average="binary", zero_division=0
)
print("gold spans:", sorted(gold_spans))
print("predicted spans:", sorted(predicted_spans))
print(f"exact typed span precision: {precision:.2f}")
print(f"exact typed span recall: {recall:.2f}")
print(f"exact typed span F1: {f1:.2f}")
