## Witt Phillips
## Law and Large Language Models, Spring 2026
## Project 1

from pathlib import Path

class Corpus:
    def __init__(self, text: str | Path):
        if isinstance(text, Path):
            with open(text, 'r') as file:
                self.text = file.read()
        else:
            self.text = text
        self.validate()

    def validate(self):
        if not self.text:
            print("Corpus is empty")
        if not isinstance(self.text, str):
            print("Corpus is not a string")
        if not self.text.strip():
            print("Corpus is whitespace only")
        if not self.text.isprintable():
            print("Corpus contains non-printable characters")
        if not self.text.isascii():
            print("Corpus contains non-ASCII characters")
    
    def summary(self):
        return (
            "length: {}\nhead: {}\n".format(len(self.text), self.text[:100])
        )

## WordPiece Tokenizer

from collections import defaultdict
import re

class Tokenizer:
    def __init__(self, corpus: Corpus, verbose=False):
        self.corpus = corpus
        self.verbose = verbose

        self.word_freqs = defaultdict(int)
        self.alphabet = []
        self.splits = {}
        self.vocab = []

    def _pre_tokenize(self, text: str):
        return re.findall(r"[A-Za-z]+|[0-9]+|[^\sA-Za-z0-9]", text)

    def build_word_freqs(self):
        self.word_freqs.clear()
        for text in self.corpus.text.splitlines():
            if not text.strip():
                continue
            for word in self._pre_tokenize(text):
                self.word_freqs[word] += 1

        return self.word_freqs

    def build_alphabet(self):
        alphabet = []
        for word in self.word_freqs.keys():
            if word[0] not in alphabet:
                alphabet.append(word[0])
            for letter in word[1:]:
                if f"##{letter}" not in alphabet:
                    alphabet.append(f"##{letter}")

        alphabet.sort()
        self.alphabet = alphabet
        return alphabet

    def build_splits(self):
        splits = {
            word: [c if i == 0 else f"##{c}" for i, c in enumerate(word)]
            for word in self.word_freqs.keys()
        }

        self.splits = splits
        return splits

    def build_vocab(self, special_tokens=None):
        if special_tokens is None:
            special_tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
        self.vocab = list(special_tokens) + list(self.alphabet)
        return self.vocab

    def parse(self):
        self.build_word_freqs()
        self.build_alphabet()
        self.build_splits()
        if not self.vocab:
            self.build_vocab()
        return self.splits

    def compute_pair_scores(self, splits):
        letter_freqs = defaultdict(int)
        pair_freqs = defaultdict(int)
        for word, freq in self.word_freqs.items():
            split = splits[word]
            if len(split) == 1:
                letter_freqs[split[0]] += freq
                continue
            for i in range(len(split) - 1):
                pair = (split[i], split[i + 1])
                letter_freqs[split[i]] += freq
                pair_freqs[pair] += freq
            letter_freqs[split[-1]] += freq

        scores = {
            pair: freq / (letter_freqs[pair[0]] * letter_freqs[pair[1]])
            for pair, freq in pair_freqs.items()
        }
        
        return scores

    def merge_pair(self, a, b, splits):
        for word in self.word_freqs:
            split = splits[word]
            if len(split) == 1:
                continue
            i = 0
            while i < len(split) - 1:
                if split[i] == a and split[i + 1] == b:
                    split = split[:i] + [a + b[2:]] + split[i + 2:]
                else:
                    i += 1
            splits[word] = split
        return splits

    def encode_word(self, word, vocab):
        tokens = []
        while len(word) > 0:
            i = len(word)
            while i > 0 and word[:i] not in vocab:
                i -= 1
            if i == 0:
                return ["[UNK]"]
            tokens.append(word[:i])
            word = word[i:]
            if len(word) > 0:
                word = f"##{word}"
        return tokens

    def tokenize(self, text, vocab=None):
        if vocab is None:
            vocab = self.vocab
        if not vocab:
            raise ValueError("Vocab is empty. Call train() first.")
        pre_tokens = self._pre_tokenize(text)
        encoded_words = [self.encode_word(word, vocab) for word in pre_tokens]
        return sum(encoded_words, [])

    def train(self, vocab_size=2000, special_tokens=None):
        self.build_word_freqs()
        self.build_alphabet()
        splits = self.build_splits()
        vocab = self.build_vocab(special_tokens=special_tokens)

        while len(vocab) < vocab_size:
            scores = self.compute_pair_scores(splits)
            if not scores:
                break
            best_pair, max_score = None, None
            for pair, score in scores.items():
                if max_score is None or max_score < score:
                    best_pair = pair
                    max_score = score
            if best_pair is None:
                break
            splits = self.merge_pair(*best_pair, splits)
            new_token = (
                best_pair[0] + best_pair[1][2:]
                if best_pair[1].startswith("##")
                else best_pair[0] + best_pair[1]
            )
            if new_token not in vocab:
                vocab.append(new_token)

        self.splits = splits
        self.vocab = vocab
        return self