# ARIA X: routing and memory experiments

Aranya Ghosh, December 2026

This is the write-up for the two parts of ARIA X that I treated as research questions rather than plumbing. Everything here can be reproduced with the scripts in `eval/` in under a minute on a laptop, without API keys.

1. Intent routing: can a small local classifier decide which agent handles a request, and only call an LLM when it's unsure? How many LLM calls does that save, and what does it cost in accuracy?
2. Long-term memory retrieval: the Generative Agents paper (Park et al., 2023) scores memories by relevance + recency + importance. Does that hold up for a personal assistant, where facts go out of date ("I moved to Pune") and people sometimes ask about the old fact on purpose ("where did I live before")?

## 1. Intent routing

### Setup

Eight intents: conversation, research, coding, document, task, memory, vision, planning. I wrote 271 training utterances and, separately, 160 test utterances (20 per intent). The test set was written after the training set and phrased differently on purpose: shorter, more like speech transcripts ("whats left on my todo", "um hello are you there"), no shared sentences (a unit test checks this).

The router has three stages:

1. regex rules that I only add if they are close to 100% precise ("remind me ...", "remember that ...", a Python traceback);
2. TF-IDF over word 1-2 grams and character 2-5 grams, then logistic regression;
3. if the top class probability is below a threshold τ, ask the LLM for the label.

### Results

Held-out test set, n = 160, no LLM involved:

| Model | Accuracy | Macro F1 |
|---|---|---|
| Majority class | 0.125 | 0.028 |
| Rules only (unmatched goes to conversation) | 0.231 | 0.195 |
| TF-IDF words + naive Bayes | 0.838 | 0.828 |
| TF-IDF words + logistic regression | 0.812 | 0.806 |
| TF-IDF words+chars + linear SVM | 0.869 | 0.864 |
| TF-IDF words+chars + logistic regression (used) | 0.863 | 0.859 |
| Rules + the above | 0.863 | 0.859 |

The SVM is one test sentence better, but logistic regression gives probabilities, which stage 3 needs. Character n-grams add about 5 points over words alone, mostly on misspellings and run-together words.

The rules don't change accuracy at all. Every sentence they catch, the classifier already got right. I kept them anyway because they make the common commands deterministic: "remind me ..." will always create a reminder, whatever the model was trained on.

Per-class F1: planning 0.97, vision 0.98, document 0.95, task 0.92, memory 0.92, research 0.84, coding 0.71, conversation 0.57.

Conversation is the weakest by far. Almost all its errors are general-knowledge questions ("how far is the moon", "who painted the mona lisa") that the model sends to research or coding. That boundary is fuzzy for people too: is "what's the boiling point of water" a chat question or a lookup? The cost of the mistake is low because both agents can answer it.

### How often do we need the LLM?

![coverage vs accuracy](../eval/results/router_threshold_sweep.png)

Coverage is the share of requests the local stages decide on their own.

| τ | Coverage | Accuracy on covered | Overall if the rest default to conversation | LLM calls per 100 requests |
|---|---|---|---|---|
| 0.00 | 1.000 | 0.863 | 0.863 | 0 |
| 0.30 | 0.938 | 0.900 | 0.869 | 6 |
| 0.40 | 0.875 | 0.921 | 0.850 | 12 |
| 0.45 | 0.825 | 0.955 | 0.850 | 18 |
| 0.50 | 0.762 | 0.984 | 0.819 | 24 |
| 0.55 (chosen) | 0.681 | 0.991 | 0.756 | 32 |
| 0.60 | 0.637 | 1.000 | 0.719 | 36 |

τ is not picked on this table. It is picked on out-of-fold predictions from 5-fold cross-validation on the training set, as the smallest τ with at least 95% accuracy on covered items; that gave τ = 0.55 (45% coverage on the training folds). On the test set the full model is more confident than the fold models, so coverage is higher (68%).

At τ = 0.55, about two thirds of requests never reach the LLM, and those are routed correctly 99% of the time. The other third goes to the LLM for labelling. I couldn't measure the LLM's accuracy on that third here (no API key in my test environment); `python eval/eval_router.py --llm` does it when a key is set.

The table also shows a design mistake I made at first. The first version sent low-confidence requests to "conversation" when there was no LLM to ask. That's the third column, and it is worse than just trusting the classifier (0.756 vs 0.863). So the router now keeps the classifier's best guess when no LLM is configured, and escalates only when there is one.

### Noisy input

Voice input comes through speech recognition, so I added synthetic ASR-like noise to the test sentences: dropped words, homophone swaps (to/two, write/right) and character transpositions, with probability p per word, averaged over 5 seeds.

| p | Accuracy |
|---|---|
| 0.0 | 0.863 |
| 0.1 | 0.843 ± 0.005 |
| 0.2 | 0.825 ± 0.022 |
| 0.3 | 0.789 ± 0.035 |

The drop is gradual, which I think is mostly the character n-grams. This noise model is crude; real Whisper errors look different (it tends to produce fluent but wrong words rather than typos).

Routing takes about 1.1 ms median and 2.4 ms p95 on CPU (3200 calls). An LLM labelling call is typically several hundred milliseconds, so the saving per avoided call is real, but I haven't measured end-to-end voice latency.

## 2. Memory retrieval

### Setup

Each user has a list of short facts ("User's flat number is 4B") with an embedding, an importance score (0-1, from the extraction pattern) and a last-accessed time. Retrieval scores every memory and takes the top k.

There was no ready dataset for this, so I wrote one: 40 memories for one imaginary user over about 16 months, and 29 questions with the correct memory marked. I split the questions into four types because I expected recency and importance to help some and hurt others:

- update (6): a newer fact replaces an older one. "Where do I live?" should find the new city.
- salience (7): an important fact competes with a recent trivial one that shares words. "Am I allergic to peanuts?" vs "bought peanut butter cookies yesterday".
- historical (4): the question is about the old fact on purpose. "What was my old flat number?"
- single (12): only one memory is relevant.

After I had settled the scoring rules, I wrote 15 more questions against the same memories and ran them once, without changing anything afterwards. These held-out questions paraphrase more ("who do I report to" for the manager) because I was deliberately trying not to reuse the words in the memories.

Three embedders are compared: feature hashing of stemmed words and bigrams (the default, no download), averaged spaCy word vectors (`en_core_web_md`), and a 50/50 concatenation of the two ("hybrid").

### A bug the evaluation caught

The first run said recency made things worse. Looking at individual failures, "where do I live" scored zero against every memory: the stemmer turned "lives" into "liv" but left "live" alone. The word "user", which is in every stored fact, was also diluting every vector. After fixing both (stems are now consistent, "user" is a stopword), the picture changed completely. I mention this because the numbers before the fix would have led me to the wrong design.

### Results

hit@1 on the tuning questions (n = 29) and held-out questions (n = 15):

| Scoring | Hashing | Held-out | Word vectors | Held-out | Hybrid | Held-out |
|---|---|---|---|---|---|---|
| Relevance only | 0.83 | 0.33 | 0.76 | 0.33 | 0.83 | 0.33 |
| + importance | 0.79 | 0.33 | 0.69 | 0.33 | 0.83 | 0.33 |
| + recency | 0.93 | 0.20 | 0.45 | 0.13 | 0.62 | 0.13 |
| + recency + importance (Park et al. style) | 0.90 | 0.20 | 0.48 | 0.13 | 0.62 | 0.13 |
| + recency, min-max relevance | 0.83 | 0.33 | 0.48 | 0.20 | 0.86 | 0.33 |
| + recency, gate 0.8 | 0.90 | 0.27 | 0.55 | 0.20 | 0.90 | 0.33 |
| + recency, temporal cue | 1.00 | 0.33 | 0.52 | 0.20 | 0.69 | 0.27 |
| + recency, gate 0.8, temporal cue (default) | 0.97 | 0.40 | 0.62 | 0.27 | 0.97 | 0.47 |

![memory ablation](../eval/results/memory_hybrid.png)

What I take from this:

Recency helps exactly where expected and hurts elsewhere. With hashing it fixes all six update questions, but with word vectors it drops hit@1 from 0.76 to 0.45. The reason is scale. Averaged word vectors put almost every pair of sentences at 0.5-0.8 cosine similarity, so a recency bonus of up to 0.5 swamps the differences in relevance. Hashing similarities are spread from 0 to 1, so the same bonus only breaks near-ties. An additive score is only meaningful if its terms are on comparable scales, and the embedder decides the scale of one of them.

The relevance gate fixes the scale problem. Recency (and importance) only reorder memories whose relevance is at least 80% of the best match. Everything else stays ranked by relevance alone. With the gate, hybrid embeddings go from 0.62 to 0.90. Park et al. min-max normalise each component instead; that helped hybrid (0.86) but not word vectors (0.48), because normalising doesn't change how flat the distribution is.

Importance didn't help retrieval. Adding it never raised hit@1 and often lowered it. It favours "sister's birthday" (importance 0.8) when the question is about what the sister likes (0.4). I removed it from the retrieval score. It still decides which facts are always included in the prompt (name, home, job).

Questions about the past need the opposite of recency. No weighting of recency can answer both "who is my manager" and "who was my old manager". A small regex for past-tense cues ("old", "previous", "before", "used to", "was my") flips the recency term for those questions. Historical questions go from 2/4 to 4/4 with hashing. Caveat: I wrote that word list while looking at the four tuning questions. On the held-out set it helps less but still helps, and the default combination is the best held-out result for every embedder.

Most of the remaining error comes from the embedder. Held-out hit@1 tops out at 0.47. Most of those 15 questions share few or no words with the right memory ("which city am I based in" vs "lives in New Brunswick"), and neither hashing nor averaged word vectors handles that. The scoring changes in this section are worth a few questions; a proper sentence encoder would probably be worth far more. `eval/eval_memory.py --embeddings openai` runs the same benchmark with OpenAI embeddings; I couldn't run it in my environment.

Search is a brute-force dot product in numpy: 0.04 ms for 100 memories, about 0.6 ms for 1,000 and 6 ms for 10,000 (hashing, 1024 dims). One person's memories are unlikely to reach the size where a vector database pays off, so memories live in the main SQL database as BLOBs.

## Limitations

- Both datasets are small and I wrote all of them myself, which means they reflect how I phrase things. The router test set is 160 sentences; one sentence is 0.6 points of accuracy. The memory held-out set is 15 questions; one question is 6.7 points. Differences of one or two items in either should not be read as real.
- No user study. I don't know whether the routing errors that remain are ones people would notice.
- The LLM stage of the router and the OpenAI embedder were not evaluated here because the test environment had no API access. The scripts support both.
- The ASR noise is simulated.
- Memory extraction is pattern-based and misses a lot (it catches "my sister is called Meera", not "Meera, my sister, ..."). That was a deliberate choice: a wrong memory is worse than a missing one, and an LLM extractor tends to store things the user never said. I haven't measured either rate.

## Reproducing

```bash
pip install -r backend/requirements-dev.txt
python eval/eval_router.py                       # ~10 s
python eval/eval_memory.py                       # hashing
pip install spacy && python -m spacy download en_core_web_md
python eval/eval_memory.py --embeddings wordvec
python eval/eval_memory.py --embeddings hybrid
```

Results go to `eval/results/` as JSON, CSV and PNG.

## Reference

J. S. Park, J. C. O'Brien, C. J. Cai, M. R. Morris, P. Liang, M. S. Bernstein. Generative Agents: Interactive Simulacra of Human Behavior. UIST 2023. https://arxiv.org/abs/2304.03442
