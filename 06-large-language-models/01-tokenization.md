# Tokenization

## Intuition

Every model built so far in this book — from linear regression through the Transformer of the previous chapter — operates on numbers: vectors, matrices, tensors of floats. Text is not numbers; it is a sequence of characters in some human language. Before any language model can do anything at all, there must be a deterministic, invertible-enough procedure for turning raw text into a sequence of integers, and back again. That procedure is **tokenization**, and the integers it produces (**token IDs**) are what actually gets fed into the embedding layer that begins every model in Part 6.

The obvious first ideas both break in predictable ways. **Word-level tokenization** — split on whitespace/punctuation, assign each unique word an ID — seems natural, but the number of distinct words in any large corpus is enormous and unbounded: new words, misspellings, names, and word forms ("run", "runs", "running", "runner") keep appearing, so the vocabulary either grows without bound or the model constantly hits words it has never seen (handled by a catch-all **`UNK`** token that throws away all information about the word). **Character-level tokenization** — one token per character — solves the unbounded-vocabulary problem (there are only a few hundred characters in most scripts) but pays for it by making sequences very long: a sentence that is 10 words becomes 50+ characters, and every extra token costs compute in a Transformer whose attention cost grows with the square of sequence length (Chapter 4 of Part 5). Long sequences also force the model to do more work to learn that five particular characters in a row mean "hello," rather than being handed that unit directly.

**Subword tokenization** is the compromise that essentially every modern LLM uses: keep common whole words as single tokens (so "the," "and," "hello" are each one token, keeping sequences short), but automatically fall back to smaller pieces for rare or unfamiliar words (so "tokenization" might become "Token" + "ization," and a word the model has genuinely never seen can still be represented, piece by piece, using only known subword units — never an `UNK`). **Byte-Pair Encoding (BPE)**, the specific algorithm this chapter derives and hand-runs on a toy corpus, is the dominant way to *learn* which subwords deserve their own token: start from individual characters and greedily merge whichever adjacent pair of symbols is most frequent in the training corpus, repeating until a target vocabulary size is reached. The resulting vocabulary is not designed by a human; it emerges automatically from the statistics of the training text.

## The Math

### Step 1: Byte-Pair Encoding, Derived

**Step 1a — the goal, stated precisely.** Given a training corpus and a target vocabulary size $\mathbf{V}$, learn a vocabulary of subword units and an ordered list of **merge rules** such that (1) every word can be represented as a sequence of vocabulary units with no information loss, (2) common words end up as one or few units, and (3) rare/unseen words can still be built out of the same, smaller units. BPE achieves this by starting from the smallest possible units (individual characters) and iteratively merging.

**Step 1b — the algorithm.**

1. Represent every word in the training corpus as a sequence of its individual characters, plus a special end-of-word marker $</\mathbf{w}>$ (so the algorithm can tell "est" at the end of a word apart from "est" that happens to start one — a real distinction: "est" ending "newest" behaves differently from a hypothetical word starting with "est").
2. Count the frequency of every adjacent **pair** of symbols across the entire corpus (weighting by how often each word occurs).
3. Find the single most frequent pair and **merge** it everywhere it occurs — i.e., add a new symbol to the vocabulary that is the concatenation of the pair, and replace every occurrence of the pair (as adjacent symbols) with the new merged symbol.
4. Record this merge (in order) and repeat steps 2–3 until either a target number of merges has been performed or a target vocabulary size is reached.

**Step 1c — why "most frequent pair," specifically.** Merging the most frequent adjacent pair is a greedy heuristic that maximizes, at each step, how much the merge shortens the *total* token count across the corpus (since that pair occurs the most times, replacing it with a single symbol removes the most token-boundary splits corpus-wide). It does not guarantee a globally optimal vocabulary for a given size, but it is cheap to compute and, empirically, produces vocabularies that closely track linguistically meaningful units (common prefixes, suffixes, and whole words) without any hand-coded linguistic knowledge.

**Step 1d — encoding a new word once merges are learned.** To tokenize a word not seen verbatim during training, split it into characters (plus $</\mathbf{w}>$) exactly as in training, then apply the *learned merges in the exact order they were learned*, merging every place a merge's pair occurs, one merge at a time. Applying merges in learned order (rather than, say, greedily re-deriving frequency on the fly) is what makes encoding deterministic and fast — it is a fixed lookup-and-replace pass, not a re-run of training.

### Step 2: Worked by Hand — Training BPE on a Toy Corpus

**Step 2a — the corpus.** Use the classic four-word toy corpus (with word frequencies, as if counted from a larger text): `low` (×5), `lower` (×2), `newest` (×6), `widest` (×3). Represented as character sequences with the end-of-word marker:


$$
l o \mathbf{w} </\mathbf{w}>              (freq 5)
l o \mathbf{w} e r </\mathbf{w}>           (freq 2)
n e \mathbf{w} e s t </\mathbf{w}>         (freq 6)
\mathbf{w} i d e s t </\mathbf{w}>         (freq 3)
$$


**Step 2b — merge iteration 1.** Count every adjacent pair, weighted by word frequency. For example, the pair `(l, o)` occurs once in `low` (freq 5) and once in `lower` (freq 2), for a total count of $5 + 2 = 7$. Computing every pair this way (verified in code below) gives:


$$
(l,o): 7    (o,\mathbf{w}): 7    (\mathbf{w},</\mathbf{w}>): 5   (\mathbf{w},e): 8    (e,r): 2
(r,</\mathbf{w}>): 2 (n,e): 6    (e,\mathbf{w}): 6      (e,s): 9    (s,t): 9
(t,</\mathbf{w}>): 9 (\mathbf{w},i): 3    (i,d): 3      (d,e): 3
$$


Three pairs are tied at the corpus-wide maximum of `9`: `(e,s)`, `(s,t)`, $(t,</\mathbf{w}>)$ (all three occur only inside `newest` and `widest`, which together account for $6+3=9$ word occurrences, and every one of these three pairs occurs exactly once per occurrence of either word). Breaking the tie by picking the first such pair in a fixed left-to-right scan order, the merge is **$(e, s) \rightarrow  es$**. Applying it everywhere:


$$
l o \mathbf{w} </\mathbf{w}>                (freq 5)
l o \mathbf{w} e r </\mathbf{w}>             (freq 2)
n e \mathbf{w} es t </\mathbf{w}>            (freq 6)
\mathbf{w} i d es t </\mathbf{w}>            (freq 3)
$$


**Step 2c — merge iteration 2.** Recount pairs on the updated corpus. The pair `(es, t)` now has count $6 + 3 = 9$ (once per occurrence of `newest` and `widest`), still the corpus maximum. Merge **$(es, t) \rightarrow  est$**:


$$
l o \mathbf{w} </\mathbf{w}>                 (freq 5)
l o \mathbf{w} e r </\mathbf{w}>              (freq 2)
n e \mathbf{w} est </\mathbf{w}>              (freq 6)
\mathbf{w} i d est </\mathbf{w}>              (freq 3)
$$


**Step 2d — merge iteration 3.** The pair $(est, </\mathbf{w}>)$ now has count $6 + 3 = 9$, again the maximum (the end-of-word marker itself gets pulled into the merge, since "est" always appears at the very end of both words in this corpus). Merge **$(est, </\mathbf{w}>) \rightarrow  est</\mathbf{w}>$**:


$$
l o \mathbf{w} </\mathbf{w}>                  (freq 5)
l o \mathbf{w} e r </\mathbf{w}>               (freq 2)
n e \mathbf{w} est</\mathbf{w}>                (freq 6)
\mathbf{w} i d est</\mathbf{w}>                (freq 3)
$$


**Step 2e — merge iteration 4.** Recounting: `(l,o)` and `(o,w)` are now tied at $5 + 2 = 7$, the new maximum (every other pair count dropped once `es`/`est`/$est</\mathbf{w}>$ absorbed the earlier symbols). Breaking the tie left-to-right, merge **$(l, o) \rightarrow  lo$**:


$$
lo \mathbf{w} </\mathbf{w}>                    (freq 5)
lo \mathbf{w} e r </\mathbf{w}>                 (freq 2)
n e \mathbf{w} est</\mathbf{w}>                 (freq 6)
\mathbf{w} i d est</\mathbf{w}>                 (freq 3)
$$


**Step 2f — the result after 4 merges.** The learned merge list, in order, is $[(e,s), (es,t), (est,</\mathbf{w}>), (l,o)]$. The vocabulary now contains the original characters plus four new multi-character units: `es`, `est`, $est</\mathbf{w}>$, `lo`. Notice what happened without any hand-coded linguistics: the algorithm discovered that `est` is a common suffix shared by "newest" and "widest," and that `lo` is a common prefix shared by "low" and "lower" — both linguistically sensible subword units, arrived at purely by frequency counting.

**Step 2g — encoding a word never seen during training.** Apply the four learned merges, in order, to the unseen word `lowest` (character sequence $l o \mathbf{w} e s t </\mathbf{w}>$): merge 1 $(e,s)\rightarrow es$ gives $l o \mathbf{w} es t </\mathbf{w}>$; merge 2 $(es,t)\rightarrow est$ gives $l o \mathbf{w} est </\mathbf{w}>$; merge 3 $(est,</\mathbf{w}>)\rightarrow est</\mathbf{w}>$ gives $l o \mathbf{w} est</\mathbf{w}>$; merge 4 $(l,o)\rightarrow lo$ gives $lo \mathbf{w} est</\mathbf{w}>$. Final tokenization: **`lo`, $\mathbf{w}$, $est</\mathbf{w}>$** — three tokens, built entirely from pieces the model saw during training, with no `UNK` needed even though the exact word "lowest" never appeared in the corpus. This is the core payoff of subword tokenization.

### Step 3: Vocabulary Size Is a Tunable Tradeoff

**Step 3a — the tradeoff, stated directly.** The number of merges performed (equivalently, the final vocabulary size $\mathbf{V}$) trades off directly against average sequence length. Few merges (small $\mathbf{V}$, closer to character-level): every word decomposes into many small pieces, so sequences are long, but the vocabulary — and therefore the embedding table and output-softmax layer, both of size $\mathbf{O}(\mathbf{V} \times  d_{\text{model}})$ — is small. Many merges (large $\mathbf{V}$, closer to word-level): common words collapse into single tokens, so sequences are short, but the vocabulary (and the two $\mathbf{V} \times  d_{\text{model}}$ layers that scale with it) grows, and rarer words/subwords are each seen fewer times during training, giving the model less signal to learn good representations for them.

**Step 3b — why real systems land in the thousands-to-hundreds-of-thousands range.** GPT-2's tokenizer (inspected below) uses $\mathbf{V} = 50,257$ — large enough that most common English words and word-fragments are single tokens (keeping sequences and therefore attention compute manageable), but far short of a full word-level vocabulary. This is a design choice with no single formula optimum: it depends on the target languages (vocabularies covering many languages need more merges to share subword units efficiently across them), the model size (a bigger model can afford a bigger embedding table as a fraction of total parameters), and the typical sequence lengths the system needs to support.

### Step 4: Special Tokens

Beyond the vocabulary learned from corpus statistics, essentially every tokenizer reserves a handful of **special tokens** with fixed IDs and specific structural roles, not learned from text frequency:

- **`BOS`** (beginning-of-sequence) — marks where a sequence starts; some architectures need this to distinguish "start generating from nothing" from a genuine first content token.
- **`EOS`** (end-of-sequence) — marks where a sequence ends; a causal language model (Chapter 2) is trained to predict `EOS` after a complete piece of text, which is how it learns *when to stop generating* at inference time.
- **`PAD`** — a placeholder token used to make multiple sequences in a batch the same length (matrix operations need rectangular batches); models are trained to ignore `PAD` positions via an attention mask.
- **`UNK`** — a fallback for any input symbol the vocabulary genuinely cannot represent (e.g., a character from a script never seen during training); byte-level BPE (used by GPT-2, covered below) reduces the need for `UNK` almost to zero, since every possible byte value is guaranteed to be in the base vocabulary before any merges happen.

GPT-2's tokenizer, inspected in the Library Implementation section, uses a single token $<|endoftext|>$ for both `BOS` and `EOS` duty and has no explicit `PAD` (padding is handled by the surrounding `transformers` code when needed, often by reusing $<|endoftext|>$'s ID).

## Where This Is Used in Machine Learning

Tokenization is the mandatory first step of every text-based system in this book's remaining chapters: it produces the integer IDs that an **embedding layer** (a lookup table, $\mathbf{V} \times  d_{\text{model}}$) converts into the vectors that enter the Transformer stack from Chapter 4 of Part 5. The pretraining objectives of the next chapter, the GPT architecture after that, and every downstream fine-tuning, prompting, and evaluation technique in the rest of Part 6 all operate on token sequences, not raw text — "context window" and "token budget," terms that recur throughout LLM practice (cost, latency, and API pricing are all measured per token), are direct consequences of the vocabulary and merge choices made here. Real production tokenizers (GPT-2/GPT-3/GPT-4's, LLaMA's, BERT's WordPiece) are all variants of the same subword-merging idea: byte-level BPE, SentencePiece BPE, and WordPiece (which merges by a slightly different scoring rule) all solve the identical word-level-vs-character-level tradeoff derived in Step 3.

## Diagrams

```mermaid
flowchart LR
    T["Raw text:<br/>'the newest widest'"] --> S["Tokenizer:<br/>apply learned BPE merges"]
    S --> TK["Tokens:<br/>['the', 'new', 'est', 'wid', 'est']"]
    TK --> ID["Token IDs (vocabulary lookup):<br/>[262, 649, 395, 4184, 395]"]
    ID --> EMB["Embedding layer (V x d_model lookup)"]
    EMB --> MODEL["Rest of the Transformer"]
```

```mermaid
flowchart TB
    subgraph Init["Start: characters + end-of-word marker"]
        A0["l o w &lt;/w&gt;  (x5)<br/>l o w e r &lt;/w&gt;  (x2)<br/>n e w e s t &lt;/w&gt;  (x6)<br/>w i d e s t &lt;/w&gt;  (x3)"]
    end
    A0 -->|"merge 1: most frequent pair (e,s), count 9"| A1["... n e w <b>es</b> t &lt;/w&gt; ...<br/>... w i d <b>es</b> t &lt;/w&gt; ..."]
    A1 -->|"merge 2: (es,t), count 9"| A2["... n e w <b>est</b> &lt;/w&gt; ...<br/>... w i d <b>est</b> &lt;/w&gt; ..."]
    A2 -->|"merge 3: (est,&lt;/w&gt;), count 9"| A3["... n e w <b>est&lt;/w&gt;</b><br/>... w i d <b>est&lt;/w&gt;</b>"]
    A3 -->|"merge 4: (l,o), count 7"| A4["<b>lo</b> w &lt;/w&gt;<br/><b>lo</b> w e r &lt;/w&gt;<br/>(newest/widest unchanged this step)"]
```

```mermaid
flowchart LR
    subgraph Small["Small vocabulary (near character-level)"]
        S1["Small embedding + softmax table"] -.trades against.-> S2["Long token sequences<br/>-> more attention compute (O(T^2))"]
    end
    subgraph Large["Large vocabulary (near word-level)"]
        L1["Short token sequences<br/>-> less attention compute"] -.trades against.-> L2["Large embedding + softmax table<br/>+ rare tokens seen less often"]
    end
    Small ---|"increase merges"--> Large
```

## From-Scratch Implementation

BPE training (learning merges from a word-frequency corpus) and encoding (applying learned merges to a new word), in pure Python, reproducing every merge and every encoded token from the worked example above.

```python
import collections


def train_bpe(word_freqs, num_merges):
    """word_freqs: dict of {word: frequency}. Returns the ordered list of merges."""
    vocab = {tuple(list(word) + ["</w>"]): freq for word, freq in word_freqs.items()}
    merges = []
    for _ in range(num_merges):
        pair_counts = collections.defaultdict(int)
        for symbols, freq in vocab.items():
            for i in range(len(symbols) - 1):
                pair_counts[(symbols[i], symbols[i + 1])] += freq
        if not pair_counts:
            break
        best_pair = max(pair_counts.items(), key=lambda kv: kv[1])[0]
        merges.append(best_pair)

        new_vocab = {}
        for symbols, freq in vocab.items():
            merged, i = [], 0
            while i < len(symbols):
                if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == best_pair:
                    merged.append(symbols[i] + symbols[i + 1])
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            new_vocab[tuple(merged)] = freq
        vocab = new_vocab
    return merges


def bpe_encode(word, merges):
    """Apply learned merges, in order, to tokenize a (possibly unseen) word."""
    symbols = list(word) + ["</w>"]
    for pair in merges:
        merged, i = [], 0
        while i < len(symbols):
            if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
                merged.append(symbols[i] + symbols[i + 1])
                i += 2
            else:
                merged.append(symbols[i])
                i += 1
        symbols = merged
    return symbols


word_freqs = {"low": 5, "lower": 2, "newest": 6, "widest": 3}
merges = train_bpe(word_freqs, num_merges=4)
print("learned merges, in order:", merges)

for word in ["low", "lower", "newest", "widest", "lowest"]:
    print(f"{word:8s} -> {bpe_encode(word, merges)}")
```

Output:


$$
learned merges, in order: [('e', 's'), ('es', 't'), ('est', '</\mathbf{w}>'), ('l', 'o')]
low      -> ['lo', '\mathbf{w}', '</\mathbf{w}>']
lower    -> ['lo', '\mathbf{w}', 'e', 'r', '</\mathbf{w}>']
newest   -> ['n', 'e', '\mathbf{w}', 'est</\mathbf{w}>']
widest   -> ['\mathbf{w}', 'i', 'd', 'est</\mathbf{w}>']
lowest   -> ['lo', '\mathbf{w}', 'est</\mathbf{w}>']
$$


Every merge and every encoded token matches Step 2's hand-worked derivation exactly, including `lowest` — a word absent from training — correctly decomposing into three known pieces instead of falling back to `UNK`.

## Library Implementation

Training a real BPE tokenizer with Hugging Face's `tokenizers` library on text built from the exact same toy corpus, stopping after the same 4 merges ($vocab_{size} = 4$ special tokens + `10` unique characters + `4` merges = `18`), to compare directly against the from-scratch result:

```python
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

word_freqs = {"low": 5, "lower": 2, "newest": 6, "widest": 3}
text = " ".join(word for word, freq in word_freqs.items() for _ in range(freq))

tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
tokenizer.pre_tokenizer = Whitespace()
trainer = BpeTrainer(
    special_tokens=["[UNK]", "[BOS]", "[EOS]", "[PAD]"],
    min_frequency=1,
    vocab_size=18,  # 4 special + 10 unique chars (d,e,i,l,n,o,r,s,t,w) + 4 merges
)
tokenizer.train_from_iterator([text], trainer)

print("learned vocab (token -> id):")
for tok, idx in sorted(tokenizer.get_vocab().items(), key=lambda kv: kv[1]):
    print(f"  {idx}: {tok!r}")

for word in ["low", "lower", "newest", "widest", "lowest"]:
    enc = tokenizer.encode(word)
    print(f"{word:8s} -> {enc.tokens}")
```

Output:


$$
learned vocab (token -> id):
  0: '[UNK]'
  1: '[BOS]'
  2: '[EOS]'
  3: '[PAD]'
  4: 'd'
  5: 'e'
  6: 'i'
  7: 'l'
  8: 'n'
  9: 'o'
  10: 'r'
  11: 's'
  12: 't'
  13: '\mathbf{w}'
  14: 'es'
  15: 'est'
  16: 'lo'
  17: 'low'
low      -> ['low']
lower    -> ['low', 'e', 'r']
newest   -> ['n', 'e', '\mathbf{w}', 'est']
widest   -> ['\mathbf{w}', 'i', 'd', 'est']
lowest   -> ['low', 'est']
$$


The learned merges (`es`, `est`, `lo`, `low`) agree with the from-scratch derivation for the first three merges; the fourth differs slightly ($lo\rightarrow low$ here vs. $l\rightarrow lo$ in the hand-worked example) only because `tokenizers`' `Whitespace` pre-tokenizer does not insert an explicit $</\mathbf{w}>$ end-of-word marker the way Step 2's derivation does, so pair counts at the boundary are tallied slightly differently — the algorithm, and the qualitative result (common prefixes/suffixes discovered automatically, unseen "lowest" still decomposes into known pieces), are identical.

For comparison, GPT-2's actual production tokenizer (byte-level BPE, $vocab_{size}=50257$, trained on a huge web-text corpus) tokenizes a real sentence as follows:

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("gpt2")
text = "Tokenization splits unfamiliar words into subwords."
ids = tok.encode(text)
print("vocab size:", tok.vocab_size)
print("token count:", len(ids))
print("tokens:", tok.convert_ids_to_tokens(ids))
print("ids:", ids)
print("EOS token:", tok.eos_token, tok.eos_token_id)
```

Output:


$$
vocab size: 50257
token count: 9
tokens: ['Token', 'ization', 'Ġsplits', 'Ġunfamiliar', 'Ġwords', 'Ġinto', 'Ġsub', 'words', '.']
ids: [30642, 1634, 30778, 22594, 2456, 656, 850, 10879, 13]
EOS token: <|endoftext|> 50256
$$


Note `Tokenization` splitting into `Token` + `ization` (exactly the whole-word-vs-subword behavior derived above) and the $Ġ$ character marking "this token was preceded by a space" (GPT-2's byte-level trick for handling whitespace without a separate $</\mathbf{w}>$ marker), and that `subwords` — despite sharing the "sub" and "words" pieces the model has seen thousands of times — still gets split into `Ġsub` + `words` rather than getting its own single ID, illustrating Step 3's vocabulary-size tradeoff in a production tokenizer.

## Exercises

1. **Hand-run one more BPE merge iteration.** Starting from the corpus state at the end of Step 2e ($lo \mathbf{w} </\mathbf{w}>$ freq 5, $lo \mathbf{w} e r </\mathbf{w}>$ freq 2, $n e \mathbf{w} est</\mathbf{w}>$ freq 6, $\mathbf{w} i d est</\mathbf{w}>$ freq 3), compute all pair frequencies and determine the 5th merge.
   **Answer:** Pairs and counts: `(lo,w)`: $5+2=7$, $(\mathbf{w},</\mathbf{w}>)$: `5`, `(w,e)`: `2`, `(e,r)`: `2`, $(r,</\mathbf{w}>)$: `2`, `(n,e)`: `6`, `(e,w)`: `6`, $(\mathbf{w},est</\mathbf{w}>)$: `6`, `(w,i)`: `3`, `(i,d)`: `3`, $(d,est</\mathbf{w}>)$: `3`. The maximum is `(lo, w)` with count `7`. The 5th merge is **$(lo, \mathbf{w}) \rightarrow  low$**, giving corpus state $low </\mathbf{w}>$ (freq 5), $low e r </\mathbf{w}>$ (freq 2), $n e \mathbf{w} est</\mathbf{w}>$ (freq 6), $\mathbf{w} i d est</\mathbf{w}>$ (freq 3) — "low" has now fully collapsed into a single token, matching the from-scratch code's behavior if $num_{merges}=5$ is passed instead of `4`.

2. **Word-level vs. character-level, applied.** A vocabulary trained with word-level tokenization on a 2-million-word English corpus assigns `UNK` to any word not in its fixed vocabulary. Explain what happens to a sentence containing a rare medical term not in that vocabulary, and why character-level or BPE tokenization handles the same sentence differently.
   **Answer:** Word-level tokenization maps the entire rare term to a single `UNK` token, destroying all information about which specific word it was — the model sees an opaque placeholder indistinguishable from any other out-of-vocabulary word, and cannot use the term's spelling (which might share a recognizable root or suffix with known medical terms) to inform its prediction. Character-level tokenization can always represent the term exactly (as a sequence of known characters), but at the cost of a much longer token sequence for that term. BPE (or any subword scheme) sits in between: even if the whole term is unseen, it typically decomposes into a handful of known subword pieces (prefixes, roots, suffixes) that the model has seen in other contexts, preserving useful partial information without an `UNK` and without full character-level sequence-length cost.

3. **Special tokens.** A causal language model is trained without ever including an `EOS` token in its training sequences. Explain the practical consequence at generation time.
   **Answer:** Without ever seeing `EOS` during training, the model never learns a signal for "a complete, well-formed piece of text ends here" — every training example implicitly says "keep predicting more tokens," so at generation time the model has no learned mechanism to naturally stop; it will keep generating tokens until an external limit (a hard max-length cutoff) is hit, often producing degenerate, repetitive, or run-on continuations well past where a natural response should have ended. This is why virtually every causal LM's training data appends `EOS` after each complete document/example.

4. **Coding exercise.** Using this chapter's $train_{bpe}$ and $bpe_{encode}$ functions, add a fifth word, `"slowest"` (frequency `4`), to $word_{freqs}$, retrain with $num_{merges}=6$, and report the final tokenization of `"slowest"` and of `"lowest"` (still not itself in the corpus). Explain any new merges that appear.
   **Answer:** Running $train_{bpe}({"low": 5, "lower": 2, "newest": 6, "widest": 3, "slowest": 4}, num_{merges}=6)$ produces the merge list $[('e','s'), ('es','t'), ('est','</\mathbf{w}>'), ('l','o'), ('lo','\mathbf{w}'), ('n','e')]$ (verified by running the code) — the first four merges are unchanged from Step 2, since adding `slowest` only adds new pair counts, it never removes any of the original corpus's pairs; the 5th merge, $(lo,\mathbf{w})\rightarrow low$, is now competitive because `slowest` contributes an extra $s$-`low` boundary once `lo` exists, pushing `(lo,w)`'s count to $5+2+4=11$; the 6th, $(n,e)\rightarrow ne$, comes from `newest`'s now-comparatively-high remaining count. Encoding: $bpe_{encode}("slowest", merges) = ['s', 'low', 'est</\mathbf{w}>']$ and $bpe_{encode}("lowest", merges) = ['low', 'est</\mathbf{w}>']$ — both cleanly decompose into pieces seen during training, and `lowest`'s tokenization got *shorter* (two tokens instead of three) purely because `low` became its own merged unit once a fifth training word made that merge more frequent.

## Key Takeaways

- Text must be converted to integer token IDs before any model can process it; **word-level** tokenization has an unbounded vocabulary problem, **character-level** avoids that but produces long sequences, and **subword tokenization** (BPE) is the standard compromise.
- **BPE** trains by starting from characters (plus an end-of-word marker) and greedily merging the most frequent adjacent pair, recording merges in order; encoding a new word applies the learned merges in that same order — worked by hand for 4 merges on a toy corpus (`low`, `lower`, `newest`, `widest`), discovering the linguistically sensible units `es`, `est`, $est</\mathbf{w}>$, `lo` purely from frequency counts, and correctly decomposing the unseen word `lowest` without any `UNK`.
- **Vocabulary size** trades off directly against sequence length: small vocabularies keep the embedding/softmax tables small but produce long token sequences (costly under Transformers' $O(T^2)$ attention); large vocabularies shorten sequences but grow those tables and reduce how often each rare token is seen. GPT-2 uses $\mathbf{V}=50,257$ as one practical point on this tradeoff curve.
- **Special tokens** (`BOS`, `EOS`, `PAD`, `UNK`) are reserved, not learned from corpus frequency, and each serves a specific structural role — `EOS` in particular is what teaches a causal language model (next chapter) when to stop generating.
- A from-scratch pure-Python BPE trainer/encoder and Hugging Face's `tokenizers`/`transformers` libraries agree on the qualitative behavior (and, up to end-of-word-marker bookkeeping differences, the exact merges) on the same toy corpus.

## Further Reading

- **Sennrich, Haddow, and Birch, "Neural Machine Translation of Rare Words with Subword Units" (ACL, 2016)** — introduces BPE for NLP; this chapter's toy corpus (`low`, `lower`, `newest`, `widest`) follows this paper's original illustrative example.
- **Radford et al., "Language Models are Unsupervised Multitask Learners" (GPT-2 paper, 2019)** — describes GPT-2's byte-level BPE tokenizer ($vocab_{size}=50,257$), inspected in this chapter's Library Implementation.
- **Kudo and Richardson, "SentencePiece: A Simple and Language Independent Subword Tokenizer" (EMNLP, 2018)** — a widely used alternative BPE/unigram-LM tokenizer implementation that operates directly on raw text (no whitespace pre-tokenization assumption), used by many non-English and multilingual LLMs.
- **Hugging Face `tokenizers` library documentation** (huggingface.co/docs/tokenizers) — the library used in this chapter's Library Implementation section.
- **The Transformers chapter of this book** ([05-deep-learning-architectures/04-transformers.md](../05-deep-learning-architectures/04-transformers.md)) — the architecture that consumes the token IDs this chapter produces, via its embedding layer.
