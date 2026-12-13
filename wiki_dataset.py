import os
import re
import numpy as np
import tensorflow as tf
import mwparserfromhell
from datasets import load_dataset

# Pre-compile regex patterns once globally for speed
_RE_SECTIONS = re.compile(r'\n==\s*(See also|References|External links|Notes|Bibliography)\s*==', flags=re.IGNORECASE)
_RE_HEADERS = re.compile(r'={2,}\s*(.*?)\s*={2,}')
_RE_SPACES = re.compile(r'[ \t]+')
_RE_NEWLINES = re.compile(r'\n\s*\n+')
_RE_TABLES = re.compile(r'\{\|[^*]*?\|\}')
_RE_FILES = re.compile(r'\[\[File:.*?\]\]', flags=re.IGNORECASE)
_RE_DANGLING_TABLES = re.compile(r'\{\|.*')


def cleanup_wikimedia_text(text):
    # Note: wikimedia/wikipedia on HF is already mostly plain text, 
    # so mwparserfromhell is only needed if raw markup remains.
    wikicode = mwparserfromhell.parse(str(text))
    text = wikicode.strip_code()
    text = _RE_SECTIONS.split(text)[0]
    text = _RE_HEADERS.sub(r'\1.', text)
    text = _RE_SPACES.sub(' ', text)
    text = _RE_NEWLINES.sub('\n', text)
    text = _RE_TABLES.sub('', text)
    text = _RE_FILES.sub('', text)
    text = _RE_DANGLING_TABLES.sub('', text)
    return text

def cleanup_wikimedia_batch(batch):
    cleaned_texts = []
    for text in batch["text"]:
        cleanup_wikimedia_text(text)
    return {"cleaned_text": cleaned_texts}


class WikiDataset:
    TRAIN_CACHE_FILE = "wikipedia_training_tokens.npy"
    VALIDATE_CACHE_FILE = "wikipedia_validation_tokens.npy"

    def __init__(self, tokenizer, seq_len, batch_tokenize_size=256, num_proc=None):
        self.seq_len = seq_len
        self.num_proc = num_proc or max(1, (os.cpu_count() or 2) - 1)
        
        self.build_token_matrix(
            tokenizer, seq_len, self.TRAIN_CACHE_FILE, 0, 50000, batch_tokenize_size
        )
        self.build_token_matrix(
            tokenizer, seq_len, self.VALIDATE_CACHE_FILE, 50000, 1000, batch_tokenize_size
        )

    def build_token_matrix(self, tokenizer, seq_len, cache_file, start_from, samples_num, batch_size):
        if os.path.exists(cache_file):
            return

        print(f"Loading and cleaning Wikipedia slice [{start_from}:{start_from + samples_num}]...")
        # 1. Load ONLY the exact slice needed directly via Arrow
        raw_dataset = load_dataset(
            "wikimedia/wikipedia",
            "20231101.en",
            split=f"train[{start_from}:{start_from + samples_num}]"
        )

        # 2. Clean text in parallel across all CPU cores
        cleaned_dataset = raw_dataset.map(
            cleanup_wikimedia_batch,
            batched=True,
            batch_size=500,
            num_proc=self.num_proc,
            remove_columns=raw_dataset.column_names,
            desc="Cleaning text"
        )

        print("Batch tokenizing...")
        chunk_len = seq_len + 1
        token_chunks = []

        # 3. Tokenize in large batches instead of one article at a time
        texts = cleaned_dataset["cleaned_text"]
        for i in range(0, len(texts), batch_size):
            print(f"Tokenizing {i}-{i+batch_size} out of {len(texts)}")
            batch_texts = texts[i : i + batch_size]
            batch_tokens = tokenizer(batch_texts)

            if hasattr(batch_tokens, "flat_values"):
                # TensorFlow RaggedTensor path
                flat_tokens = batch_tokens.flat_values.numpy()
            else:
                # PyTorch / JAX / NumPy object-array path (list of 1D arrays/tensors)
                flat_tokens = np.concatenate([np.asarray(seq, dtype=np.int32) for seq in batch_tokens])

            token_chunks.append(flat_tokens)

        # 4. Concatenate once at the end (much faster than list.extend in a loop)
        all_tokens = np.concatenate(token_chunks).astype(np.int32)

        # Trim to fit exact chunk_len increments
        num_chunks = len(all_tokens) // chunk_len
        token_matrix = all_tokens[: num_chunks * chunk_len].reshape(-1, chunk_len)

        print(f"Successfully processed {token_matrix.shape[0]} fragments!")
        np.save(cache_file, token_matrix)
        print(f"Saved token matrix to disk: {cache_file}")

    def _build_tf_dataset(self, cache_file, batch_size, buffer_size, shuffle=True):
        # Memory-map the .npy file to avoid duplicating RAM and speed up startup
        token_matrix = np.load(cache_file, mmap_mode="r")
        dataset = tf.data.Dataset.from_tensor_slices(token_matrix)

        if shuffle:
            dataset = dataset.shuffle(buffer_size=buffer_size, reshuffle_each_iteration=True)

        # Batch BEFORE mapping so split_input_target runs once per batch (vectorized)
        dataset = dataset.batch(batch_size, drop_remainder=True)
        dataset = dataset.map(
            lambda batch: (batch[:, :-1], batch[:, 1:]),
            num_parallel_calls=tf.data.AUTOTUNE
        )
        return dataset.prefetch(tf.data.AUTOTUNE)

    def get_training_dataset(self, batch_size=64, buffer_size=500000):
        return self._build_tf_dataset(self.TRAIN_CACHE_FILE, batch_size, buffer_size, shuffle=True)

    def get_validation_dataset(self, batch_size=64, buffer_size=500000):
        # Validation datasets typically don't need shuffling
        return self._build_tf_dataset(self.VALIDATE_CACHE_FILE, batch_size, buffer_size, shuffle=False)


def get_training_text(start_from=0, max_articles_to_process=50000):
    # Load with streaming=False but pick a fixed number of rows for a massive text pool
    raw_dataset = load_dataset("wikimedia/wikipedia", "20231101.en", split='train', streaming=False)
    up_to = start_from + max_articles_to_process
    for i, example in enumerate(raw_dataset):
        if i < start_from:
            continue
        if i >= up_to:
            break
        article = cleanup_wikimedia_text(str(example["text"]))
        print(f'Processing sample #{i-start_from} out of {max_articles_to_process}')
        yield article
