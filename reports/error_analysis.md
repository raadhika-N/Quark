# T-12 Categorized Error Analysis: Qwen2.5-0.5B LoRA English-to-Hindi Translation

## 1. Overall Evaluation Results

In **T-11**, `Qwen/Qwen2.5-0.5B` was fine-tuned with 4-bit QLoRA (`r=16`, `alpha=32`, `8,798,208` trainable parameters / `2.7162%` of total) for 1 epoch on `5,000` training examples from `cfilt/iitb-english-hindi` and evaluated on a fixed `500`-example test set using greedy decoding (`do_sample=false`, `max_new_tokens=128`, `seed=42`).

| Metric | Base Model | Fine-Tuned LoRA | Delta |
|---|---:|---:|---:|
| Corpus BLEU (`sacrebleu`) | `0.1194` | `0.9103` | `+0.7909` |
| Corpus chrF (`sacrebleu`) | `6.3877` | `12.1254` | `+5.7377` |

While LoRA fine-tuning produced a measurable relative gain over the un-tuned base model, **absolute translation quality remains poor**: across all `500` test predictions (`reports/task_eval_predictions.jsonl`), there are **`0` exact matches** and a mean sentence-level chrF of **`12.1868`**.

### Aggregate Statistics Across All 500 Test Examples

Computed offline over all `500` records in `reports/task_eval_predictions.jsonl` via `src/eval/error_analysis.py` (`reports/error_analysis_candidates.json`):

| Statistic | Count / Value | Share of 500 |
|---|---:|---:|
| Total evaluated examples | `500` | `100.0%` |
| Mean sentence-level chrF | `12.1868` | — |
| Empty predictions | `0` | `0.0%` |
| Exact matches (stripped) | `0` | `0.0%` |
| Repetition heuristic hits (`repetition`) | `191` | `38.2%` |
| Unicode replacement character (`replacement_char`, `\ufffd`) | `65` | `13.0%` |
| Severe length mismatch (`severe_length_mismatch`) | `49` | `9.8%` |

---

## 2. Failure Taxonomy & Heuristic Limitations

The 28 concrete failure cases below are grouped into six qualitative categories:

1. **Repetition Loops** — The model collapses into repeating a single token or short phrase until generation stops.
2. **Unicode Replacement Character (`\ufffd`) / Output Corruption** — Outputs end with the Unicode replacement character `\ufffd`, indicating broken UTF-8 byte decoding.
3. **Semantic Hallucination / Wrong Meaning** — Fluent or semi-fluent Devanagari output whose meaning is unrelated to the English source.
4. **Named Entity / Technical Term Corruption** — Proper nouns, domain terms, numbers, or technical concepts are distorted, replaced with unrelated words, or mis-transliterated.
5. **Under-Translated or Untranslated Output** — Source markup, English words, or acronyms are copied verbatim or only partially translated.
6. **Dataset Noise / Reference Quality Issues** — Cases where the model's failure is compounded or masked by corrupted/noisy gold references in `cfilt/iitb-english-hindi` (e.g., UTF-8 mojibake or unstripped localization metadata).

### Limitations of Heuristic Detection

The automated tags in `reports/error_analysis_candidates.json` (`repetition`, `replacement_char`, `severe_length_mismatch`) are **triage signals, not confirmed root-cause diagnoses**:
- **`repetition`** only detects whitespace-tokenized n-grams repeating `>= 3` times (or `>= 4` times for 1-word tokens). It misses 2-time repetitions or subtle semantic loops with slight wording variations (e.g., `id=6`), and does not explain *why* the model entered a loop.
- **`replacement_char`** only flags literal `\ufffd` characters; it does not diagnose whether `\ufffd` came from token-budget truncation or byte-level BPE decoding artifacts.
- **`severe_length_mismatch`** flags character length ratios `< 0.3` or `> 2.5` relative to the reference; on noisy references (e.g., `id=65` or `id=231`), the ratio reflects reference noise rather than prediction length alone.
- **Zero heuristic tags (`tags=[]`)** does *not* mean a translation is good: many `chrf = 0.0` semantic hallucinations and dataset-noise cases trigger no heuristic tags.

---

## 3. Concrete Failure Cases (28 Examples)

### Category 1: Repetition Loops

1. **`example_id = 305`** (`chrF = 0.7899`, tags: `['repetition', 'severe_length_mismatch']`)
   - **Source:** `Little is known whether Pearl is still alive.`
   - **Reference:** `पता नहीं, पर्ल जिंदा भी हैं या नहीं.`
   - **Fine-tuned prediction:** `जब जब लोग लोग लोग लोग लोग लोग लोग लोग लोग लोग लोग लोग लोग लोग लोग लोग लोग लोग लोग लोग लोग लोग लोग लोग लोग लोग लोग लोग लोग लोग ल`
   - **Explanation:** After generating two unrelated words (`जब जब`), the model collapses into a 1-word loop (`लोग`) under greedy decoding.

2. **`example_id = 19`** (`chrF = 2.3674`, tags: `['repetition', 'severe_length_mismatch']`)
   - **Source:** `Show Main Window`
   - **Reference:** `मुख्य विंडो दिखाएँ`
   - **Fine-tuned prediction:** `निर्माण निर्माण निर्माण निर्माण निर्माण निर्माण निर्माण निर्माण निर्माण निर्माण निर्माण निर्माण निर्माण निर्माण निर्माण निर्माण`
   - **Explanation:** For a 3-word UI string, the model outputs an unrelated noun (`निर्माण`) and repeats it 16 times with no stopping signal.

3. **`example_id = 4`** (`chrF = 3.5651`, tags: `['repetition', 'severe_length_mismatch']`)
   - **Source:** `Others followed him.`
   - **Reference:** `औरों नें उसका अनुसरण किया।`
   - **Fine-tuned prediction:** `उनके बाद उनके बाद उनके बाद उनके बाद उनके बाद उनके बाद उनके बाद उनके बाद उनके बाद उनके बाद उनके बाद उनके बाद उनके बाद उनके बाद उ`
   - **Explanation:** A plausible opening phrase (`उनके बाद`, "after him/them") immediately locks into a 2-word repetition loop.

4. **`example_id = 79`** (`chrF = 2.5880`, tags: `['repetition', 'severe_length_mismatch']`)
   - **Source:** `The lamb again started bleating.`
   - **Reference:** `भेड़ मिमियाने लगी।`
   - **Fine-tuned prediction:** `बारे में लाल बात बात बात बात बात बात बात बात बात बात बात बात बात बात बात बात बात बात बात बात बात बात बात बात बात बात बात बात बात`
   - **Explanation:** The model fails to translate `lamb` or `bleating`, hallucinates `बारे में लाल`, and then repeats `बात` 29 times.

5. **`example_id = 3`** (`chrF = 10.3650`, tags: `['repetition']`)
   - **Source:** `you see a renal anything, that 's actually referring to`
   - **Reference:** `तुम कुछ भी है, कि वास्तव में करने की बात है एक गुर्दे देखें`
   - **Fine-tuned prediction:** `आप एक रेलियां देखते हैं, जो यह एक रेलियां नहीं है, जो यह रेलियां नहीं है, जो यह रेलियां नहीं है, जो यह रेलियां नहीं है, जो यह र`
   - **Explanation:** `renal` is corrupted into `रेलियाँ`, followed by a 5-word clause loop (`जो यह रेलियां नहीं है,`).

---

### Category 2: Unicode Replacement Character (`\ufffd`) / Output Corruption

Across all `65` predictions tagged `replacement_char`, `\ufffd` appears exclusively as the **final character** (`65/65` at end, `0/65` in the middle), with prediction character lengths ranging from `118` to `144` characters.

6. **`example_id = 405`** (`chrF = 1.9608`, tags: `['replacement_char', 'repetition', 'severe_length_mismatch']`)
   - **Source:** `It smells really good.`
   - **Reference:** `अच्छी खुशबू आ रही है.`
   - **Fine-tuned prediction:** `यह बात बहुत बहुत बहुत बहुत बहुत बहुत बहुत बहुत बहुत बहुत बहुत बहुत बहुत बहुत बहुत बहुत बहुत बहुत बहुत बहुत बहुत बहुत बहुत बहुत �`
   - **Explanation:** A repetition loop on `बहुत` runs until output termination, ending in `\ufffd` (incomplete multi-byte UTF-8 sequence).

7. **`example_id = 105`** (`chrF = 2.3333`, tags: `['replacement_char', 'repetition']`)
   - **Source:** `- are single and looking after a 16 or 17 year old -`
   - **Reference:** `अकेले है और 16 या फिर 17 साल की आयु का पालन कर रहे हे।`
   - **Fine-tuned prediction:** `- वह एक दिन तक एक दिन तक एक दिन तक एक दिन तक एक दिन तक एक दिन तक एक दिन तक एक दिन तक एक दिन तक एक दिन तक एक दिन तक एक दिन तक एक �`
   - **Explanation:** Combines semantic drift (`एक दिन तक` instead of `16 or 17 year old`), 3-word repetition, and trailing `\ufffd` corruption.

8. **`example_id = 43`** (`chrF = 14.3458`, tags: `['replacement_char', 'severe_length_mismatch']`)
   - **Source:** `Again, we can 't know, but we can be pretty sure that some form of`
   - **Reference:** `कोई सबूत नहीं है मगर ये तो हुआ ही होगा कि किसी तरह की`
   - **Fine-tuned prediction:** `अतः, हम नहीं जानते हैं, लेकिन हम अपने बातों के बारे में बहुत से भी भी जानते हैं कि एक भी भी कार्यक्रम का अनुसार हमने अपने बातों के बारे मे�`
   - **Explanation:** Shows `\ufffd` corruption at the end even without triggering the 3-repeat n-gram heuristic, alongside bloated filler phrasing (`अपने बातों के बारे में`).

9. **`example_id = 58`** (`chrF = 13.7997`, tags: `['replacement_char']`)
   - **Source:** `The setting up of BT Parks in Himachal endeavours to create favourable environment for developing a strong BT - based industry as a business entrepreneurship to push the State at center stage of progress in a short time.`
   - **Reference:** `हिमाचल में जैव प्रौद्योगिकी पार्को की स्थापना द्वारा व्यवसाय उद्यमता के रूप में सुदृढ जैव प्रौद्योगिकी आधारित उद्योग विकसित करने के लिए उचित वातावरण का निर्माण करने का प्रयास किया गया है ताकि राज्य में अल्पाविधि में अत्यधिक उन्नति की जा सके।`
   - **Fine-tuned prediction:** `भारतीय राष्ट्रीय विश्वविद्यालय ब्यूटपी राष्ट्रीय विश्वविद्यालय के बारे में बनाने के लिए ब्यूटपी के विश्वविद्यालय के बारे में बनाने के �`
   - **Explanation:** `BT Parks in Himachal` is hallucinated as `भारतीय राष्ट्रीय विश्वविद्यालय ब्यूटपी`, and the output terminates mid-character with `\ufffd`.

10. **`example_id = 109`** (`chrF = 13.2712`, tags: `['replacement_char']`)
    - **Source:** `They seek to deceive God and those who believe, but they deceive none but themselves, though they are not aware.`
    - **Reference:** `खुदा को और उन लोगों को जो ईमान लाए धोखा देते हैं हालाँकि वह अपने आपको धोखा देते हैं और कुछ शऊर नहीं रखते हैं`
    - **Fine-tuned prediction:** `उन्होंने अपने अनुसार अपनी देवता को बदल दिया और जो उन्हें अपने देवता के लिए बदल दिया तो उन्होंने उन्हें अपने देवता के लिए बदल दिया �`
    - **Explanation:** Replaces `deceive` with `बदल दिया` ("changed"), repeats clauses around `अपनी देवता के लिए`, and ends with `\ufffd`.

---

### Category 3: Semantic Hallucination / Wrong Meaning

11. **`example_id = 16`** (`chrF = 0.0000`, tags: `[]`)
    - **Source:** `however`
    - **Reference:** `तब भी`
    - **Fine-tuned prediction:** `और`
    - **Explanation:** Translates the contrastive conjunction `however` as `और` ("and"), reversing/losing the discourse relation.

12. **`example_id = 29`** (`chrF = 0.0000`, tags: `[]`)
    - **Source:** `folder`
    - **Reference:** `गुटका`
    - **Fine-tuned prediction:** `फ़ैरेंडर`
    - **Explanation:** Outputs a nonexistent/garbled word (`फ़ैरेंडर`) instead of a valid Hindi translation or standard transliteration (`फ़ोल्डर`).

13. **`example_id = 26`** (`chrF = 3.4722`, tags: `[]`)
    - **Source:** `observational method`
    - **Reference:** `प्रेक्षण प्रणाली`
    - **Fine-tuned prediction:** `विभिन्न विकास`
    - **Explanation:** Produces generic domain words (`विभिन्न विकास`, "various development") with zero semantic overlap with `observational method`.

14. **`example_id = 66`** (`chrF = 5.5556`, tags: `[]`)
    - **Source:** `A trainee solicitor.`
    - **Reference:** `एक प्रशिक्षु वकील।`
    - **Fine-tuned prediction:** `निर्वासकार.`
    - **Explanation:** Completely hallucinates an unrelated/non-standard word (`निर्वासकार`) for `trainee solicitor`.

15. **`example_id = 106`** (`chrF = 4.4633`, tags: `[]`)
    - **Source:** `Switch to Photo Mode`
    - **Reference:** `फोटो मोड में जाएँ`
    - **Fine-tuned prediction:** `लेख विकास निर्धारण करें`
    - **Explanation:** Translates a camera UI command into unrelated administrative phrasing (`लेख विकास निर्धारण करें`).

---

### Category 4: Named Entity / Technical Term Corruption

16. **`example_id = 54`** (`chrF = 3.9062`, tags: `[]`)
    - **Source:** `Category: Taoism`
    - **Reference:** `श्रेणीःताओ धर्म`
    - **Fine-tuned prediction:** `तोयामिंस`
    - **Explanation:** Drops `Category:` entirely and corrupts the proper noun `Taoism` into a garbled transliteration `तोयामिंस`.

17. **`example_id = 83`** (`chrF = 4.1152`, tags: `[]`)
    - **Source:** `Conjunctivitis (Red eyes): Symptoms`
    - **Reference:** `नेत्र शोथःलक्षणः`
    - **Fine-tuned prediction:** `रोग्य बाजार (दिली बाजार)`
    - **Explanation:** Medical terminology (`Conjunctivitis`, `Symptoms`) is completely lost and replaced with hallucinated location/market words (`दिली बाजार`).

18. **`example_id = 102`** (`chrF = 5.9981`, tags: `[]`)
    - **Source:** `Best fit algorithm`
    - **Reference:** `बेस्ट फिट एल्गोरिथ्म`
    - **Fine-tuned prediction:** `विभिन्न विकल्प विभिन्न विकल्प`
    - **Explanation:** Technical CS term `Best fit algorithm` is replaced with generic repeated words (`विभिन्न विकल्प`).

19. **`example_id = 51`** (`chrF = 11.9680`, tags: `[]`)
    - **Source:** `Captain Menon has delivered your Highness' s letter dated 22nd instant together with its accompaniments not printed discusses Praja Mandal agitation especially re: Congress flag.`
    - **Reference:** `पत्र-व्यावहार 1. सरदार का पत्र बीकानेर के महाराजा को ता. 24-7-1946 कैप्टन मेनन ने मुझे आपका 22 जुलाई का पत्र तथा उसके साथ संलग्न कागजात दिये है।`
    - **Fine-tuned prediction:** `चालिक नेटाने के लिए आप अपने अधिकार के दौरान दिन 22 अक्सर अनुसार उसके दिन और उसके दिन अपने अधिकार के दौरान उसके दिन और उसके दिन अ`
    - **Explanation:** Proper nouns (`Captain Menon`, `Praja Mandal`, `Congress`) are completely omitted; only the number `22` survives amid repetitive filler.

20. **`example_id = 9`** (`chrF = 11.8238`, tags: `[]`)
    - **Source:** `The area of this Sanctuary is 50 Sq. Km.`
    - **Reference:** `इस अभयारण्य का क्षेत्रफल 50 वर्ग किलोमीटर है।`
    - **Fine-tuned prediction:** `यह आंशिक निर्माण का आंशिक निर्माण 50 किमी. का है।`
    - **Explanation:** Preserves `50` and `किमी.`, but drops `Sq.` (square) and mistranslates `area of this Sanctuary` as `आंशिक निर्माण` ("partial construction").

---

### Category 5: Under-Translated or Untranslated Output

21. **`example_id = 141`** (`chrF = 9.8339`, tags: `[]`)
    - **Source:** `< html > < head > < style type = “text / css” > b {font: 13pt “Lucida Grande”} p {font: 11pt “Lucida Grande”; margin - top: 8px} < / style > < / head > < b > Do you want to save changes to this sketch < BR > before closing? < / b > < p > If you don 't save, your changes will be lost. < html > < head > < style type = “text / css” > b {font: 13pt “Lucida Grande”} p {font: 11pt “Lucida Grande”; margin - top: 8px} < / style > < / head > < b > क्या`
    - **Reference:** `आप इस स्केच मे बदलाव सहेजना चाहते हैं <BR> बंद करने से पहले? </b> <p> अगर आप नही सहेजते हैं, आपके परिवर्तन खो जाएँगे`
    - **Fine-tuned prediction:** `< html > < head > < style type = “text / css” > b {font: 13pt “Lucida Grande”} p {font: 11pt “Lucida Grande”; margin - top: 8px} < / style > < / head > < b > आप इस शक्ति को बाहर निकालने के लिए या उसके बाद फिर खेलने के लिए जाने`
    - **Explanation:** Copies the entire HTML/CSS header verbatim, consuming generation budget before mistranslating `save changes to this sketch` as `इस शक्ति को बाहर निकालने`.

22. **`example_id = 211`** (`chrF = 11.8157`, tags: `['replacement_char']`)
    - **Source:** `Classification of States for State Data Centre (SDC) & State Implementing Agency (SIA) & State Consultant`
    - **Reference:** `राज्य डेटा केंद्र (एसडीसी) और कार्यान्वयन एजेंसी (एसआईए) एवं राज्य परामर्शदाता के लिए राज्यों का वर्गीकरण।`
    - **Fine-tuned prediction:** `शिक्षा स्थानों के अधिकारित विकास संस्थान (SDC) और शिक्षा अधिकारित विकास अधिकारित (SIA) और शिक्षा अधिकारित विकास अध्ययन (SIC) के अधिकारित �`
    - **Explanation:** Leaves acronyms `(SDC)`, `(SIA)` untranslated in Latin script, hallucinates a third acronym `(SIC)`, and substitutes `शिक्षा` ("education") for `State Data Centre`.

23. **`example_id = 166`** (`chrF = 62.8375`, tags: `['severe_length_mismatch']`)
    - **Source:** `Pogo (TV channel)`
    - **Reference:** `पोगो`
    - **Fine-tuned prediction:** `पोगो (TV चला)`
    - **Explanation:** Leaves `TV` untranslated in Latin script and mistranslates `channel` as the verb `चला` ("went/ran").

24. **`example_id = 371`** (`chrF = 14.0816`, tags: `['repetition', 'severe_length_mismatch']`)
    - **Source:** `80CCA. (1) Where an assessee, being—`
    - **Reference:** `80गगक. (1) जहां किसी निर्धारिती ने, जो–`
    - **Fine-tuned prediction:** `80CCA. (1) जिसका निर्माण बनाने के लिए अपने निर्माण के लिए अपने निर्माण के लिए अपने निर्माण के लिए अपने निर्माण के लिए अपने निर्माण के ल`
    - **Explanation:** Copies `80CCA.` untranslated instead of transliterating/adapting it, then collapses into a repetition loop.

---

### Category 6: Dataset Noise / Reference Quality Issues

25. **`example_id = 206`** (`chrF = 0.0000`, tags: `[]`)
    - **Source:** `Inserting Fields`
    - **Reference:** `à¤¸à¤à¤¬à¤¨à¥à¤§`
    - **Fine-tuned prediction:** `निर्धारण करना`
    - **Explanation:** The gold reference itself is UTF-8 mojibake (double-encoded Devanagari), making `chrF = 0.0` partly an artifact of corrupted reference text, though the model's prediction (`निर्धारण करना`, "to determine") is also semantically off for `Inserting Fields`.

26. **`example_id = 100`** (`chrF = 0.0000`, tags: `[]`)
    - **Source:** `Fit to page / canvas`
    - **Reference:** `à¤à¥à¤®à¤¾à¤à¤`
    - **Fine-tuned prediction:** `विशेष विकास / विशेष विकास`
    - **Explanation:** Another corrupted mojibake gold reference, paired with a generic hallucinated prediction (`विशेष विकास`).

27. **`example_id = 65`** (`chrF = 1.7583`, tags: `['severe_length_mismatch']`)
    - **Source:** `Ann Arbor`
    - **Reference:** `एन आर्बरCity name (optional, probably does not need a translation)`
    - **Fine-tuned prediction:** `अन्नार्ट्र`
    - **Explanation:** The reference contains unstripped KDE/GNOME translator-comment metadata (`City name (optional, probably does not need a translation)`), inflating reference length (`severe_length_mismatch`) while the model also mangles the city name (`अन्नार्ट्र`).

28. **`example_id = 231`** (`chrF = 0.0000`, tags: `['severe_length_mismatch']`)
    - **Source:** `SEK`
    - **Reference:** `SConstellation name (optional)`
    - **Fine-tuned prediction:** `सेक`
    - **Explanation:** The gold reference is a corrupted localization template (`SConstellation name (optional)`), whereas the model's phonetic transliteration (`सेक`) is actually closer to the source token `SEK` than the noisy reference.

---

## 4. Root-Cause Analysis (Observed Evidence vs. Hypotheses)

### Observed Evidence
- **Training budget & scale (`reports/lora_train_summary.json`):** The adapter was trained for only `1` epoch on `5,000` examples (`final_train_loss = 3.1013`, `final_val_loss = 2.9443`) with `8.80M` trainable parameters on `Qwen/Qwen2.5-0.5B`.
- **Decoding configuration (`reports/task_eval_summary.json`):** Evaluation used pure greedy decoding (`do_sample=false`, `max_new_tokens=128`) with no `repetition_penalty` or `no_repeat_ngram_size` (`null` in `task_eval_summary.json`).
- **Repetition & `\ufffd` co-occurrence:** `191/500` (`38.2%`) predictions exhibit n-gram repetition, and `65/500` (`13.0%`) end with `\ufffd`.
- **Reference noise in `cfilt/iitb-english-hindi`:** Multiple test references contain UTF-8 mojibake (`id=100`, `id=206`), unstripped software localization comments (`id=65`, `id=231`), or raw HTML/CSS markup (`id=141`).

### Hypotheses (Not Directly Proven by Current Logs)
1. **Why repetition is so frequent (`38.2%`):** Under-trained 0.5B attention/LM heads on Hindi combined with greedy decoding (`repetition_penalty=None`, `no_repeat_ngram_size=None`) likely allow high-probability local loops to self-reinforce.
2. **Why `\ufffd` appears at the end of `65` predictions:** `Qwen2.5` uses byte-level BPE where a single Devanagari character spans multiple UTF-8 bytes (and often multiple tokens). Hitting `max_new_tokens=128` mid-character is a plausible explanation for trailing `\ufffd`, though token-level output lengths were not saved in `task_eval_predictions.jsonl` to confirm this directly.
3. **Why domain/entity hallucinations occur:** `Qwen2.5-0.5B` has limited Hindi pretraining capacity, and `5,000` noisy parallel sentences for `1` epoch is likely insufficient to teach reliable English-to-Hindi lexical mappings for rare entities and technical terms.

---

## 5. Actionable Improvements

1. **Decoding controls (inference-only, zero retraining):**
   - Enable `repetition_penalty` (e.g., `1.1–1.2`) and/or `no_repeat_ngram_size` (e.g., `3`) in `src/eval/task_eval.py` (which already supports both CLI flags) to test how much of the `38.2%` repetition rate is purely a greedy-decoding artifact.
2. **Generation limits & stopping criteria:**
   - Increase `max_new_tokens` (e.g., from `128` to `256`) for long inputs and verify whether trailing `\ufffd` disappears when generation stops at `eos_token_id` rather than a hard token cap.
3. **More training data & steps:**
   - Scale beyond `5,000` examples / `1` epoch (e.g., `25k–50k` clean examples for `2–3` epochs) so validation loss drops well below `2.94`.
4. **Stronger multilingual base model:**
   - Evaluate a `1.5B–3B` or Indic/multilingual-focused base model if VRAM permits, since `0.5B` capacity is a bottleneck for low-resource script generation.
5. **Named-entity & technical-vocabulary handling:**
   - Include clean domain/entity-rich parallel pairs or synthetic back-translation data, and avoid stripping/corrupting acronyms during preprocessing.
6. **Dataset cleaning & reference validation:**
   - Filter out mojibake (`à¤` patterns), unstripped localization metadata (`City name (optional...)`, `Constellation name...`), and raw HTML/CSS boilerplate from both training and test splits before measuring BLEU/chrF.
