# NLP Fundamentals

tagline: Text processing from normalization and tokenization through classical models, sequence labels and robust evaluation.

## Define the text task and data boundary

Specify the unit (document, sentence, message or token), label policy, language/script, time boundary and decision. Deduplicate templates and near-duplicates before splitting. For user-authored text, split by author or conversation when deployment requires generalisation to unseen people or threads. Preserve raw text and version each transformation so errors can be traced.

## Normalisation and tokenization

Normalization may standardize Unicode forms, whitespace, case and selected punctuation. Lowercasing can help sparse models but destroys casing signals useful for names and acronyms. Do not strip diacritics or normalize spelling blindly: these may distinguish words and encode language identity. URLs, emoji, hashtags, code and negation often carry task signal and deserve explicit policies.

Tokenization maps text to units. Word tokenizers use whitespace/rules or linguistic segmentation; subword tokenizers balance vocabulary size and sequence length. **BPE** repeatedly merges frequent adjacent symbol pairs; **WordPiece** selects merges using a likelihood-oriented criterion; **Unigram** begins with a candidate vocabulary and prunes pieces to maximize a sentence likelihood objective. These are related but not interchangeable algorithms. SentencePiece is a tokenizer framework that can train BPE or Unigram models directly from raw text. Llama 2 uses a SentencePiece BPE tokenizer. Tokenizer choice changes unknown-word handling, sequence lengths and multilingual coverage.

## Sparse text baselines

An $n$-gram is a sequence of $n$ adjacent tokens. Bag-of-words and TF-IDF features are strong, cheap baselines for many classification tasks. With document frequency $df(t)$ over $N$ training documents, a smoothed inverse document frequency is

$$\operatorname{idf}(t)=\log\frac{1+N}{1+df(t)}+1,$$

and a document feature is commonly term frequency times IDF, often L2-normalized. Fit vocabulary and IDF on training data only. A regularized logistic regression or linear SVM often gives a useful reference point before a neural model.

@@code code/n18_text_classification.py@@
@@out code/out/n18_text_classification.txt@@

The reviews are synthetic and seeded: the first clause carries the label, 35% of reviews add a contrary clause, and 8% of labels are flipped as noise. Bigrams such as "late but" let the linear model learn which clause comes first, which unigrams alone cannot express. Synthetic text shows the mechanics, not real-world accuracy; for a real comparison, collect representative documents, split by the deployment unit and quantify uncertainty.

## N-gram language models and perplexity

An $n$-gram language model approximates the next token probability using a finite history: $P(w_t\mid w_{t-n+1:t-1})$. Maximum-likelihood counts assign zero probability to unseen events, so smoothing (such as add-$\alpha$ or Kneser-Ney) and an unknown-token strategy are needed. Keep train, validation and test text separated before estimating counts.

For a sequence of $T$ tokens with conditional probabilities $p_t$, perplexity is

$$\operatorname{PP}=\exp\left(-\frac{1}{T}\sum_{t=1}^{T}\log p_t\right).$$

Lower perplexity means better next-token likelihood on the same tokenization and evaluation corpus. It is not directly comparable across tokenizers or a substitute for downstream task quality.

## Word embeddings

Static embeddings map each word type to a dense vector. Word2Vec learns vectors by predicting nearby words (skip-gram) or a centre word from context (CBOW); GloVe uses global co-occurrence statistics. Similarity is often measured with cosine similarity, but nearest neighbours reflect training corpus frequency and bias. Static vectors assign one representation to a word regardless of sense; contextual encoders produce token representations conditioned on surrounding text.

## Sequence labelling and NER

Named entity recognition labels token spans such as people, locations and organizations. BIO tagging marks a span beginning with `B-TYPE`, continuation tokens with `I-TYPE`, and outside tokens with `O`; `I-TYPE` cannot legally start a span. Define how tokenization aligns labels and how malformed transitions are handled.

Evaluate entity spans using exact-match precision, recall and F1, rather than token accuracy alone. A system can get most `O` tokens correct while missing every entity. State whether type must match and how partial overlap is treated; report per-entity type and language where relevant.

@@code code/n19_sequence_labels.py@@
@@out code/out/n19_sequence_labels.txt@@

## Evaluation and translation metrics

For classification, report precision/recall/F1 at a stated averaging scheme, confusion matrices and threshold behavior; check calibration when decisions use probabilities. Keep examples grouped by author, conversation or source as required by deployment. Inspect errors and label disagreement, not only aggregate scores.

BLEU measures clipped n-gram precision with a brevity penalty and is most useful for comparing translation systems under a consistent reference and evaluation setup. It can penalize valid paraphrases and correlate imperfectly with human quality. ROUGE variants measure reference overlap, often recall-oriented, and likewise miss semantic equivalence. Use task-specific human evaluation or targeted checks for meaning, factuality, fluency and safety when stakes justify it; never treat one overlap score as a universal quality measure.

## Multilingual and low-resource NLP

Tokenization and model quality vary by script, morphology and language. A shared subword vocabulary can fragment low-resource languages into many pieces, raising sequence cost and weakening representations. For Swahili, Somali and other under-resourced languages, check dialect and orthographic variation, code-switching, diacritics, domain mismatch and representation across user groups. Build language-aware splits, obtain fluent annotator review, document label guidance, and report per-language uncertainty. Translation into a high-resource language may help in some tasks but can erase distinctions or introduce systematic errors.

## Classical NLP or an LLM?

Use TF-IDF plus a linear classifier when labels are available, the task is narrow, latency/cost/privacy matter, and errors can be handled with transparent features. Use pretrained contextual encoders when context, semantic variation or transfer across tasks adds value and the deployment budget supports them. Use an LLM when flexible generation or instruction following is central, with evaluation, privacy, latency, cost and failure containment designed in. Compare all candidates on the same representative split, baseline and operational constraints; a larger model is not automatically better.

## Cheat card: NLP

- Preserve raw text; make normalization and tokenizer versions explicit.
- Fit vocabulary and IDF on training data only; compare against sparse linear baselines.
- Report span-level NER F1 and define exact-match rules.
- Treat BLEU/ROUGE as reference-overlap measures with known limitations.
- Audit language coverage and token fragmentation, especially in low-resource settings.
- Choose classical, encoder or LLM approaches by task, evidence and operating constraints.
