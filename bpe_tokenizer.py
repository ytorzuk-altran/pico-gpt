import regex, keras_hub
import numpy as np
from collections import defaultdict

class BpeTokenizerTrainer:
    def __init__(self):
        self.PRE_TOKEN_REGEX = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

    def train_bpe_tokenizer(self, input_path, vocab_size, special_tokens):
        # Read the corpus
        with open(input_path, encoding="utf-8") as f:
            corpus = f.read()

        # Initialize vocabulary with all byte values
        vocab = {idx: bytes([idx]) for idx in range(256)}

        # Pretokenize: split corpus into "words" using regex
        word_frequencies_raw = {}
        for match in regex.finditer(self.PRE_TOKEN_REGEX, corpus):
            word = match.group()
            word_bytes = tuple(word.encode("utf-8"))
            word_frequencies_raw[word_bytes] = word_frequencies_raw.get(word_bytes, 0) + 1

        words = {}
        word_freqs = {}
        for word_id, (word_tuple, freq) in enumerate(word_frequencies_raw.items()):
            words[word_id] = list(word_tuple)
            word_freqs[word_id] = freq

        # Add special tokens to vocabulary
        for i, token in enumerate(special_tokens):
            vocab[256 + i] = token.encode("utf-8")

        merges = []
        num_merges = vocab_size - len(vocab)

        # Count all adjacent pairs across all words
        pair_frequencies = {}
        pair_to_words = defaultdict(set)
        for wid, tokens in words.items():
            frequency = word_freqs[wid]
            for pair in self.get_pairs(tokens):
                pair_frequencies[pair] = pair_frequencies.get(pair, 0) + frequency
                pair_to_words[pair].add(wid)

        for _ in range(num_merges):
            if not pair_frequencies:
                break

            # Find the most frequent pair (tie-break lexicographically)
            best_pair = max(
                pair_frequencies.keys(),
                key=lambda p: (pair_frequencies[p], vocab[p[0]], vocab[p[1]])
            )

            # Create new token
            new_id = len(vocab)
            vocab[new_id] = vocab[best_pair[0]] + vocab[best_pair[1]]
            merges.append((vocab[best_pair[0]], vocab[best_pair[1]]))

            affected_word_ids = list(pair_to_words.get(best_pair, set()))

            for wid in affected_word_ids:
                tokens = words[wid]
                freq = word_freqs[wid]

                # Remove old pair counts from frequencies and index
                for pair in self.get_pairs(tokens):
                    pair_frequencies[pair] = pair_frequencies.get(pair, 0) - freq
                    if pair_frequencies[pair] <= 0:
                        del pair_frequencies[pair]
                    pair_to_words[pair].discard(wid)

                # Apply merge in-place
                new_tokens = []
                i = 0
                while i < len(tokens):
                    if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) == best_pair:
                        new_tokens.append(new_id)
                        i += 2
                    else:
                        new_tokens.append(tokens[i])
                        i += 1
                words[wid] = new_tokens

                # Add new pair counts to frequencies and index
                for pair in self.get_pairs(new_tokens):
                    pair_frequencies[pair] = pair_frequencies.get(pair, 0) + freq
                    pair_to_words[pair].add(wid)

        return vocab, merges

    
    def get_pairs(self, word):
        return [(word[i], word[i + 1]) for i in range(len(word) - 1)]


    def merge_word(self, word, best_pair, new_id):
        new_word = []
        i = 0
        while i < len(word):
            if i < len(word) - 1 and (word[i], word[i + 1]) == best_pair:
                new_word.append(new_id)
                i += 2
            else:
                new_word.append(word[i])
                i += 1
        return tuple(new_word)


class BytesToStringEncoder:
    def __init__(self):
        bs = (
            list(range(ord("!"), ord("~") + 1)) +  # 33–126
            list(range(ord("¡"), ord("¬") + 1)) +  # 161–172
            list(range(ord("®"), ord("ÿ") + 1))    # 174–255
        )
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        self.byte2char = dict(zip(bs, (chr(c) for c in cs)))
        self.char2byte = {v: k for k, v in self.byte2char.items()}
    
    def bytes_to_token_str(self, data: bytes) -> str:
            return "".join(self.byte2char[b] for b in data)

    def token_str_to_bytes(self, token_str: str) -> bytes:
        return bytes(self.char2byte[c] for c in token_str)


#trainer = BpeTokenizerTrainer()
#vocab, merges = trainer.train_bpe_tokenizer('vocab.txt', 1000, [])
#print(vocab)

encoder = BytesToStringEncoder()
raw_bytes = "Hello,\n world!".encode("utf-8")
vocab_str = encoder.bytes_to_token_str(raw_bytes)
print(vocab_str)
decoded = encoder.token_str_to_bytes(vocab_str).decode("utf-8")
print(repr(decoded))
