"""Closed word-level vocabulary, tokenizer and sequence layout (ported from
toy-cot text.py; mechanics unchanged).

Layout (image-first, fixed positions):
  [BOS] <IMG_START> <IMG>x64 <IMG_END> <|user|> prompt <|assistant|>
  <THINK> trace </THINK> <FINAL> answer </FINAL> [EOS]
A task without a trace (done) has an empty <THINK></THINK> span, as in
toy-cot's no-CoT form. Every trace token and every answer token is
supervised, plus the closing </THINK> and </FINAL>.

The vocabulary is the 13 fixed special tokens (ids 0..12) followed by
sorted(words) for the generator's declared word set (tasks.declared_words),
so ids depend only on that set. Training tokenizes strictly (an unknown
word raises); inference maps an unknown word to <UNK> and counts it
(Tokenizer.n_unk).
"""

import re

MAX_SEQ_LEN = 256
NUM_IMG_TOKENS = 64
IMG_POS_START = 2
PREFIX_LEN = 2 + NUM_IMG_TOKENS + 1  # 67: BOS + IMG_START + 64 <IMG> + IMG_END

SPECIAL_TOKENS = {
    '<PAD>': 0,
    '<BOS>': 1,
    '<EOS>': 2,
    '<UNK>': 3,
    '<|user|>': 4,
    '<|assistant|>': 5,
    '<THINK>': 6,
    '</THINK>': 7,
    '<FINAL>': 8,
    '</FINAL>': 9,
    '<IMG_START>': 10,
    '<IMG_END>': 11,
    '<IMG>': 12,
}


def preprocess_text(text: str) -> str:
    """Lowercase, keep '.' as a standalone token, drop everything else
    (toy-cot SimpleTokenizer._preprocess_text)."""
    text = text.lower()
    text = text.replace('.', ' . ')
    text = re.sub(r'[^a-z0-9. ]', '', text)
    return ' '.join(text.split())


class Tokenizer:
    """Word-level tokenizer over a fixed vocabulary dict (word -> id)."""

    def __init__(self, vocab: dict):
        for w, i in SPECIAL_TOKENS.items():
            if vocab.get(w) != i:
                raise ValueError(f"special token {w!r} must have id {i}")
        if sorted(vocab.values()) != list(range(len(vocab))):
            raise ValueError("vocabulary ids must be 0..V-1")
        self.vocab = dict(vocab)
        self.idx_to_word = {i: w for w, i in self.vocab.items()}
        self.n_unk = 0
        self.pad_token_id = self.vocab['<PAD>']
        self.bos_token_id = self.vocab['<BOS>']
        self.eos_token_id = self.vocab['<EOS>']
        self.unk_token_id = self.vocab['<UNK>']
        self.user_token_id = self.vocab['<|user|>']
        self.assistant_token_id = self.vocab['<|assistant|>']
        self.think_start_id = self.vocab['<THINK>']
        self.think_end_id = self.vocab['</THINK>']
        self.final_start_id = self.vocab['<FINAL>']
        self.final_end_id = self.vocab['</FINAL>']
        self.img_start_id = self.vocab['<IMG_START>']
        self.img_end_id = self.vocab['<IMG_END>']
        self.img_token_id = self.vocab['<IMG>']
        self.special_ids = frozenset(SPECIAL_TOKENS.values())

    @classmethod
    def from_words(cls, words) -> "Tokenizer":
        """Deterministic vocabulary: specials, then sorted(words)."""
        vocab = dict(SPECIAL_TOKENS)
        for w in sorted(set(words)):
            if preprocess_text(w) != w or ' ' in w or not w:
                raise ValueError(f"declared word {w!r} is not a normalised "
                                 "single token")
            if w not in vocab:
                vocab[w] = len(vocab)
        return cls(vocab)

    def get_vocab_size(self) -> int:
        return len(self.vocab)

    def tokenize(self, text: str, allow_unk: bool) -> list:
        """Text -> ids. allow_unk False raises on an unknown word
        (training); True maps it to <UNK> and adds to n_unk (inference)."""
        out = []
        for word in preprocess_text(text).split():
            if word in self.vocab:
                out.append(self.vocab[word])
            elif allow_unk:
                out.append(self.unk_token_id)
                self.n_unk += 1
            else:
                raise ValueError(f"unknown word {word!r} in {text!r}")
        return out

    def tokenize_words(self, words, allow_unk: bool) -> list:
        return self.tokenize(' '.join(words), allow_unk)

    def decode(self, tokens, skip_special_tokens: bool) -> str:
        if hasattr(tokens, 'tolist'):
            tokens = tokens.tolist()
        words = []
        for t in tokens:
            if t in self.idx_to_word:
                w = self.idx_to_word[t]
                if skip_special_tokens and w.startswith('<') and w.endswith('>'):
                    continue
                words.append(w)
        return ' '.join(words)

    def decode_words(self, tokens) -> list:
        s = self.decode(tokens, True)
        return s.split() if s else []


def prompt_prefix_ids(tok: Tokenizer, prompt_ids: list) -> list:
    """[BOS] img_block <|user|> prompt <|assistant|> <THINK> — the decoding
    prompt (toy-cot generate_response)."""
    img_block = ([tok.img_start_id] + [tok.img_token_id] * NUM_IMG_TOKENS
                 + [tok.img_end_id])
    return ([tok.bos_token_id] + img_block + [tok.user_token_id] + prompt_ids
            + [tok.assistant_token_id] + [tok.think_start_id])


def prepare_input_sequence(tok: Tokenizer, prompt_words, trace_words,
                           answer_words) -> tuple:
    """(input_ids, target_ids, rat_mask, ans_mask), toy-cot
    TextProcessor.prepare_input_sequence. trace_words None = empty <THINK>
    span. Tokenization is strict (unknown word raises)."""
    q = tok.tokenize_words(prompt_words, False)
    a = tok.tokenize_words(answer_words, False)
    r = tok.tokenize_words(trace_words, False) if trace_words else []
    input_ids = (prompt_prefix_ids(tok, q) + r + [tok.think_end_id]
                 + [tok.final_start_id] + a + [tok.final_end_id]
                 + [tok.eos_token_id])
    if len(input_ids) > MAX_SEQ_LEN:
        raise ValueError(f"sequence of {len(input_ids)} tokens exceeds "
                         f"MAX_SEQ_LEN={MAX_SEQ_LEN}: {prompt_words} "
                         f"{trace_words} {answer_words}")
    target_ids = input_ids[1:]
    th_s = input_ids.index(tok.think_start_id)
    th_e = input_ids.index(tok.think_end_id)
    fn_s = input_ids.index(tok.final_start_id)
    fn_e = input_ids.index(tok.final_end_id)
    rat_mask = [0] * len(target_ids)
    ans_mask = [0] * len(target_ids)
    for k in range(len(target_ids)):
        p = k + 1
        if th_s < p <= th_e:
            rat_mask[k] = 1
        if fn_s < p <= fn_e:
            ans_mask[k] = 1
    # structural checks (toy-cot's, condensed)
    assert input_ids[1] == tok.img_start_id
    assert input_ids[PREFIX_LEN - 1] == tok.img_end_id
    assert input_ids[PREFIX_LEN] == tok.user_token_id
    assert all(t == tok.img_token_id
               for t in input_ids[IMG_POS_START:PREFIX_LEN - 1])
    assert th_e - th_s - 1 == len(r)
    assert sum(rat_mask) == len(r) + 1 and sum(ans_mask) == len(a) + 1
    return input_ids, target_ids, rat_mask, ans_mask


def pad_sequence(tokens: list, length: int, pad_id: int) -> list:
    if len(tokens) > length:
        raise ValueError(f"{len(tokens)} tokens > pad length {length}")
    return tokens + [pad_id] * (length - len(tokens))
