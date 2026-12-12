import re
from collections import Counter, defaultdict


SPEAKER_TAG = re.compile(r"#person\d+#", re.IGNORECASE)
WORD = re.compile(r"\b\w+\b")


def _five_word_sequences(dialogue):
    words = WORD.findall(SPEAKER_TAG.sub(" ", dialogue.lower()))
    return set(zip(words, words[1:], words[2:], words[3:], words[4:]))


def near_duplicate_pairs(left, right):
    """Find all cross-split ID pairs with five-word Jaccard similarity >= 0.80."""
    right_sequences = {
        dialogue_id: _five_word_sequences(dialogue)
        for dialogue_id, dialogue in right.items()
    }
    right_index = defaultdict(list)
    for dialogue_id, sequences in right_sequences.items():
        for sequence in sequences:
            right_index[sequence].append(dialogue_id)

    matches = []
    for left_id, dialogue in left.items():
        sequences = _five_word_sequences(dialogue)
        shared_counts = Counter(
            right_id for sequence in sequences for right_id in right_index.get(sequence, ())
        )
        for right_id, shared in shared_counts.items():
            union_size = len(sequences) + len(right_sequences[right_id]) - shared
            if 5 * shared >= 4 * union_size:
                matches.append((left_id, right_id, shared / union_size))

    return sorted(matches)
