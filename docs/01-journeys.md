# 1. The whole journey, end to end

Every other chapter explains one piece. This one is the map: **what order to do things in,
what each step is actually for, and how to tell it worked** — written for someone who has
never trained a model and wants to get from an empty folder to something that answers
questions.

Nothing here is new code. Every command below is implemented and explained somewhere else,
and this chapter links to it. If you only read one page of these docs, read this one and
follow the links out.

> **The one-sentence version.** You feed a pile of text to a model that only knows how to
> guess the next word (*pretraining*), then you show it examples of answering questions
> (*post-training*), and then you make it small enough or fast enough to use (*inference*).
> Everything else on this page is a variation on those three moves.

---

## The map

```mermaid
flowchart TD
    RAW["📚 raw text<br/>(downloaded)"] --> TOK["✂️ tokenizer<br/>text → numbers"]
    TOK --> BIN["📦 train.bin / val.bin<br/>one long list of numbers"]
    BIN --> PRE["🏋️ PRETRAIN<br/>guess the next token<br/><i>days</i>"]
    PRE --> BASE(["base model<br/>fluent, not helpful"])

    BASE --> EVAL{"📊 is it any good?<br/>eval + contamination"}
    EVAL --> SFT["💬 SFT<br/>examples of answering<br/><i>~2 h</i>"]
    SFT --> CHAT(["chat model<br/>follows instructions"])
    CHAT --> ALIGN["⚖️ DPO or GRPO<br/>prefer better answers<br/><i>~3 h</i>"]
    ALIGN --> FINAL(["aligned model"])

    FINAL --> USE["🚀 use it<br/>playground · server · API"]

    BASE -.optional.-> SMALL["🗜️ quantize<br/>4x smaller"]
    BASE -.optional.-> LONG["📏 long context<br/>4x the window, free"]
    BASE -.optional.-> MOE["🧩 MoE upcycle"]
    BASE -.optional.-> PYS["🐍 Python specialist<br/>continued pretraining"]
    SMALL -.-> USE
    LONG -.-> USE
    MOE -.-> USE
    PYS -.-> SFT

    classDef stage fill:#2d6cdf,stroke:#1a4a9e,color:#fff
    classDef art fill:#e8f0fe,stroke:#2d6cdf,color:#1a1a1a
    classDef side fill:#f5f5f5,stroke:#999,color:#333,stroke-dasharray: 4 3
    class PRE,SFT,ALIGN,TOK,USE stage
    class BASE,CHAT,FINAL,RAW,BIN art
    class SMALL,LONG,MOE,PYS side
```

Solid arrows are **the main line** — the route that ends in a model you can talk to. Dotted
arrows are **side routes**: each one takes a finished model and changes one property of it
(size, speed, context length, capacity) without going back to the beginning.

---

## Which route am I on?

Most questions about "what do I do next" are really one of these five.

```mermaid
flowchart TD
    Q{"what do you<br/>have already?"}
    Q -->|"nothing"| A["Route 0 — the 30-minute taste<br/>scripts/phase1.sh"]
    Q -->|"a base model"| B["Route 1 — make it useful<br/>eval → SFT → DPO"]
    Q -->|"a chat model<br/>that is too big"| C["Route 2 — make it cheaper<br/>quantize · LoRA"]
    Q -->|"a chat model<br/>that is too slow"| D["Route 3 — make it faster<br/>serve · speculative"]
    Q -->|"a model that<br/>forgets too soon"| E["Route 4 — make it longer<br/>RoPE scaling"]

    classDef q fill:#2d6cdf,stroke:#1a4a9e,color:#fff
    class Q q
```

There are also **Route 5** (make it *better* rather than cheaper — distillation, MoE,
scaling up) and **Route 6** (do something other than text — diffusion, audio, vision).

> **Where the portal views are.** Every "In the portal: the **X** view" below means the
> **☰ Menu** button at the top left of `scripts/portal.sh` — the menu is closed until you
> open it, and the button names whichever view you are in. Each view also has its own
> address, so `http://127.0.0.1:8765/#evals` goes straight there.

---

## Route 0 — the 30-minute taste

**Do this first, before anything else.** It runs the entire pipeline end to end on a toy
model, so if something in your setup is broken you find out in half an hour rather than on
day four of a six-day run.

```bash
scripts/phase1.sh
```

That downloads TinyStories, trains a tokenizer, tokenizes the corpus, pretrains a 13.8M
model to a validation loss around 1.47, and generates a sample story. About 30 minutes on a
3090. The chapters behind it are [data](02-data.md), [the tokenizer](03-tokenizer.md),
[the model](04-model.md) and [pretraining](05-pretraining.md).

If the story it prints is grammatical nonsense about a little girl and a ball, everything
works. That is what a 13.8M model sounds like and it is the correct result.

---

## Route 1 — the main line

This is the route that produces something you can actually talk to. Six stages, in order,
each gated on the one before.

```mermaid
flowchart LR
    D["1 · data"] --> P["2 · pretrain"] --> E["3 · evaluate"] --> S["4 · SFT"]
    S --> A["5 · align"] --> E2["6 · evaluate<br/>the chat model"]
    classDef s fill:#2d6cdf,stroke:#1a4a9e,color:#fff
    class D,P,E,S,A,E2 s
```

**Evaluation appears twice on purpose.** Stage 3 records what the base model knew, and it is
the last moment that is measurable. Stage 6 asks a different question — not "what does it
know" but "did post-training change its behaviour without damaging what stage 3 recorded".
Neither one substitutes for the other, and § 6 below says which measurements belong to which.

### 1 · Data — turn text into numbers

A model cannot read. The tokenizer converts text into a vocabulary of integers, and the
corpus becomes one enormous array of them on disk.

```bash
# one source
python -m aksharallm.data.prepare fineweb-edu-10bt --out-dir data/fineweb

# or a blend — 85% prose, 15% Python, so one base model can do both
python -m aksharallm.data.prepare_blend --out-dir data/blend \
    --source fineweb-edu-10bt:0.85 --source codeparrot-python:0.15
```

**How you know it worked:** `data/blend/train.bin` exists and is tens of gigabytes, and
`val.manifest.json` says which source each part of the validation split came from. That
manifest is what makes the per-domain loss split in [chapter 13](13-eval.md) possible later.

**Worth doing once:** `python -m aksharallm.data.dedup data/blend/fineweb-edu-10bt.bin`
measures how much of the corpus is the same thing twice. On this project's blend, FineWeb-Edu was 0.014% duplicated and
CodeParrot-Python 8.04% — a two-hundred-fold difference that changes how you read the
Python-vs-prose loss gap.

📖 [chapter 2 — data](02-data.md) · [chapter 3 — the tokenizer](03-tokenizer.md)

### 2 · Pretrain — the long one

The model reads the corpus and learns to predict the next token. This is where essentially
all of the compute goes, and it is the only stage measured in days.

```bash
scripts/phase2.sh                    # the real base model: ~300M params, ~10B tokens, ~6 days
STOP_IN=90m scripts/phase2.sh        # ...but stop after 90 minutes
scripts/stop.sh small-code --in 30m  # ...or queue a stop on a run already going
```

In the portal: the **Dashboard** tab, Start button. Same script, same files — the browser
and the terminal never disagree because the browser shells out to the same launcher.

**How you know it worked:** validation loss falls and keeps falling. On this project the
300M model went 3.62 → 2.55 over 40,000 steps. There is no threshold that means "done";
you stop when the curve flattens or the budget runs out.

**It is safe to stop and resume.** Every session picks up from `ckpt_last.pt` with the data
order restored, so a six-day run is really forty evenings. Stopping is not damage.

📖 [chapter 5 — pretraining](05-pretraining.md) ·
[chapter 10 — running and watching](10-running-and-watching.md) ·
[chapter 9 — when it goes wrong](09-troubleshooting.md)

### 3 · Evaluate — find out what you have

Do this **before** post-training, because it is the only chance to record what the base
model could do on its own. Everything after this changes the model.

```bash
python -m aksharallm.eval suites                        # what can be measured, and why
python -m aksharallm.eval small-code                    # the default set, quick
python -m aksharallm.eval small-code --suite all --limit 0   # everything, full splits
python -m aksharallm.eval contaminate --config configs/small-code.yaml --verify
```

In the portal: the **Eval** tab. Pick a checkpoint, click a group chip (`fast`, `default`,
`all`), set the limit, press Evaluate.

**How you read the result:** a single score means nothing. 25.4% on MMLU is only meaningful
beside the 25% chance line, its own error bar, and what the same suite scored ten thousand
steps ago. The tab leads with the trend chart for exactly this reason.

**Do not skip the contamination check.** It measures how much of the benchmark was already
in the training data. A score you have not checked is not a measurement. It streams the whole
10B-token corpus and takes about half an hour; the portal offers a shorter scan (first 500M
or 2B tokens) for a quick look, and labels the result **"Partial scan — these are lower
bounds"**, because contamination you did not read is invisible rather than absent.

📖 [chapter 13 — evaluation](13-eval.md)

### 4 · SFT — teach it to answer

A base model has never been asked a question. It completes text. Supervised fine-tuning
shows it thousands of conversations and trains only on the assistant's half.

```bash
scripts/stage.sh sft small-code
```

In the portal: the **Post-training** panel, which refuses to start until a base checkpoint
exists and says so rather than failing later.

SFT trains every weight, so it needs as much memory per micro-batch as pretraining did.
The defaults suit the tiny models; on a bigger one, lower `BS` (and raise `ACCUM` to match)
— see [the stage knobs](10-running-and-watching.md#when-a-stage-dies-and-the-panel-says-ready).

Like a base run, it stops and resumes: `scripts/stop.sh small-code-sft` saves and exits,
and running the stage again continues from where it stopped. It is also a run in its own
right — pick `small-code-sft` in the run picker for its log, loss curve, sessions and cost.

**How you know it worked:** the Playground's Chat mode unlocks. It is hard-refused on a
base checkpoint on purpose — a base model has never seen a chat token, and letting it try
would look like a broken model rather than a wrong stage. If the stage dies instead, the
panel's card turns red and shows the last line the trainer printed — it will not quietly
return to "ready".

### 5 · Align — teach it which answer is better

SFT teaches the model to answer. Alignment teaches it which of two answers is preferable —
and there are two ways to say "preferable", which is the whole decision here.

#### Which one: DPO or GRPO?

They are **alternatives, not a sequence.** Both are gated on the same SFT checkpoint and
neither needs the other, so the ordinary case is: pick one, run it, compare it against the
SFT model. Chaining them (manners *first*, then correctness) is a real thing the method
allows — but `scripts/stage.sh grpo` hardwires `--init` to `sft_best.pt`, so it is not what
the launcher does. Chaining means calling the trainer yourself; see
[chapter 6 § where this sits](06-posttraining.md#where-this-sits).

```mermaid
flowchart TD
    Q{"can a program decide<br/>whether the answer is right?"}
    Q -->|"yes — run the tests,<br/>check the number"| G["GRPO<br/>reward = the sandbox"]
    Q -->|"no — it is a matter of<br/>tone, length, helpfulness"| D["DPO<br/>learn from ranked pairs"]
    G --> GM["a code / math specialist"]
    D --> DM["a better-mannered chat model"]

    classDef q fill:#2d6cdf,stroke:#1a4a9e,color:#fff
    classDef s fill:#e8f0fe,stroke:#2d6cdf,color:#1a1a1a
    class Q q
    class G,D,GM,DM s
```

That is the only question that matters. Everything else follows from it:

| | **DPO** | **GRPO** |
|---|---|---|
| learns from | pairs someone already ranked | a reward it computes itself |
| needs a dataset? | **yes** — and it is not on this machine yet | **no** — the sandbox tasks are built in |
| starts from | `checkpoints/small-code-sft/sft_best.pt` | the same file |
| writes | `checkpoints/small-code-dpo/dpo_best.pt` | `checkpoints/small-code-grpo/grpo_best.pt` |
| memory | ~2x SFT — a frozen reference model sits beside the policy | ~1x, plus sampling G completions per prompt |
| cost per step | one batch, four forward passes | sample 8 completions, **execute all of them**, then a step |
| good for | tone, length, hedging, refusal shape | Python, arithmetic — anything with a checkable answer |
| the number to watch | `acc`, 50% → 65–80% | `reward` and `solved%`, both climbing |

**For this project, GRPO is the interesting one**, because the base model is a 85/15
prose/Python blend and the sandbox reward is already built — `infer/sandbox.py` was written
to *evaluate* the model and GRPO reuses it as the training signal, so the expensive half was
free. DPO is the one that needs a download first.

#### GRPO — the one you can start right now

```bash
scripts/stage.sh grpo small-code
```

No download: the tasks are the sandbox-verified Python problems in `data/synth/py-v1`
(made on the Synth tab, [14](14-synthetic-data.md)), 20 of them held out and scored as it
trains; without that folder it falls back to the ten built-in Playground tasks, which are
enough to see the reward move and too few to learn from. The reward is whether the generated
function passes the hidden tests. Cheapest stage to *start*, slowest per step — every step
samples eight completions and runs all eight.

Useful knobs, all environment variables (`stage.sh` reads them; there are no flags):

```bash
STEPS=2000 GROUP=16 scripts/stage.sh grpo small-code    # longer, lower-variance advantage
LR=5e-7 scripts/stage.sh grpo small-code                # twitchier than DPO — go lower, not higher
HOLDOUT=30 scripts/stage.sh grpo small-code             # hold out more tasks (default 20)
TASKS=builtin scripts/stage.sh grpo small-code          # the ten Playground tasks, no holdout
```

**How you know it worked.** At step 0, `loss ≈ 0` and `KL = 0` — the policy still *is* the
reference, so every advantage is zero by construction. That is the sanity check, not a
problem. Then `reward` and `solved%` should climb while KL stays bounded — and the number
that says it *learned* rather than memorised is the third line, **held-out solved**, which
`grpo_best.pt` is chosen on ([06 § What it trains on](06-posttraining.md)).

**How you know it did not.** `reward` flat at zero means no completion ever passed, so there
is nothing to learn from — the task is beyond the model, not the trainer misconfigured. The
fix is a better SFT, not a bigger learning rate. Rising KL with flat reward is the other
failure: the model is drifting away from fluent language while gaining nothing. Raise `beta`.

#### DPO — and the download that happens first

```bash
scripts/stage.sh dpo small-code
```

**`data/dpo/` does not exist on this machine yet.** The first thing that command does is
download and tokenize UltraFeedback (~61k pairs) — minutes, before a single training step.
That is expected, and the portal names it: the stage's card reads **preparing data** with
the recipe on it, rather than sitting on "ready" as though the button had done nothing.

To use something else, or something already on disk:

```bash
DATA=orca-dpo scripts/stage.sh dpo small-code     # 12k pairs — a quicker first pass
BETA=0.2 scripts/stage.sh dpo small-code          # hold closer to the SFT model
```

`data/synth/pref-v1/` holds preference pairs this project generated itself, each with one
*named* flaw so the model learns one difference at a time — see
[chapter 14](14-synthetic-data.md). `data/dpo-synth/` is the already-tokenized smoke set.

**How you know it worked.** `acc` — the fraction of pairs the policy prefers *more than the
reference does* — starts near 50% by construction and should reach 65–80%. `loss` starts at
`ln 2 = 0.693` and falls.

**How you know it did not.** `acc` past 90% is overfitting the preference set, and the model
that comes out hedges endlessly or rambles. Stop early; that number is not a score to
maximise. And DPO's learning rate is **5e-7**, ten to fifty times below SFT's — that is not
a typo, and it is the most common way to ruin this stage.

#### Both of them

Both are runs in their own right: `small-code-dpo` and `small-code-grpo` appear in the run
picker with their own log, loss curve, sessions and cost, and both stop and resume exactly
like a base run (`scripts/stop.sh small-code-grpo`, then run the stage again). In the portal
they are the second and third cards of the **Post-training** panel, side by side, with the
choice above spelled out on them.

📖 [chapter 6 — post-training](06-posttraining.md)

### 6 · Evaluate the chat model — what post-training changed, and what it broke

Yes, evaluate again. **But not by re-running stage 3 and comparing**, which is the mistake
this section exists to prevent: stage 3 asked *what does this model know*, and SFT does not
teach it anything new. Stage 6 asks two different questions — **did the behaviour change**,
and **did the knowledge survive**.

```bash
python -m aksharallm.eval domains small-code-sft                     # did Python survive?
python -m aksharallm.eval small-code-sft --suite judge --label sft   # did the manners arrive?
python -m aksharallm.eval small-code-sft --suite fast --label sft    # did anything break?
python -m aksharallm.eval calibrate small-code-dpo                   # after aligning, only
python -m aksharallm.eval small-code-sft --suite judge48 --label sft # 48 prompts, for comparing
python -m aksharallm.eval versus small-code small-code-sft           # which answers better?
```

| what to run | what it answers | what a good result looks like |
|---|---|---|
| `eval domains` | catastrophic forgetting | Python loss near the base's **1.2558**. SmolTalk is all prose, so this is the number SFT can quietly destroy |
| `--suite judge` | did the behaviour change | it should **move** — this is the only suite that asks a chat model *as* a chat model |
| `--suite fast` | did anything break | ARC-Easy and PIQA near the base's **46.7%** / **65.0%**. Unchanged is the *correct* result |
| `eval calibrate` | is its confidence still honest | run it after DPO, not after SFT — alignment is where calibration degrades. On our 300M it was SFT that did it (ECE 0.012 → 0.053) |
| `eval versus A B` | which of two stages answers better | judged in both orders, a win needs both; read the sign-test `p`. Base vs SFT is the positive control — it should be a rout ([13](13-eval.md)) |

Three things that make this stage easy to read wrong:

1. **SFT's val loss is not comparable with the base's.** The base finished at **2.5552** and
   the SFT run at **1.4218**, and that fall measures *nothing*: different data (SmolTalk, not
   the 10B blend) and a different loss (assistant tokens only, not every token). Two numbers
   in the same units, from the same trainer, that cannot be put on one axis.
2. **A benchmark that does not move is the expected outcome, not a failed run.** SFT changes
   the *shape* of an answer, and ARC-Easy and PIQA are scored by log-likelihood over fixed
   candidates, where shape does not help. A *fall* larger than the error bar is the finding —
   it means the learning rate erased pretraining.
3. **Only the judge suite speaks ChatML.** The multiple-choice suites, GSM8K and HumanEval
   are handed the raw prompt even on a chat checkpoint, deliberately, so a base-vs-SFT
   comparison is like-for-like rather than two different benchmarks. See
   [chapter 13 § evaluating a chat model](13-eval.md#evaluating-a-chat-model-what-changes-and-what-must-not).

Use `--label` on every one of these (`base`, `sft`, `dpo`): it is what lines the rows up in
the trend table afterwards, and stage is exactly what you will want to compare by.

📖 [chapter 13 — evaluation](13-eval.md)

### Then: use it

```bash
python -m aksharallm.infer.cli small-code --probes   # a terminal playground
scripts/serve.sh small-code --bg                     # an OpenAI-shaped HTTP API on :8770
```

In the portal: the **Playground** tab, and the **Serve** panel. The Playground lists only
text models as things to talk to; a codec, recogniser, picture or world model is shown with
the tab that uses it. With a tool-use model, Chat runs the Python it writes
(`python -m aksharallm.infer.cli small-code-py-tools-v3 --mode chat --tools`).

📖 [chapter 7 — inference](07-inference.md) · [chapter 17 — serving](17-serving.md)

---

## Route 2 — make it cheaper

Two different problems that sound the same.

| Problem | Route | What it buys |
|---|---|---|
| The model is too big to *store or load* | **quantize** | 4-bit weights, ~3x smaller |
| Fine-tuning it does not *fit in memory* | **LoRA / QLoRA** | 4,791 MB → 327 MB to train |
| You want a *smaller model*, not smaller weights | **distillation** | a student a fraction of the size, taught by the big one (Route 5) |

```bash
python -m aksharallm.quant small-code --bits 4 --group 64
python -m aksharallm.lora budget small-code       # what each option would cost, before spending
```

Both have portal tabs — **Quantize** and **Finetune** — and the Finetune tab deliberately
leads with the memory-budget table rather than the Run button, so you can see the whole
trade-off without spending any GPU time.

**The catch worth knowing:** LoRA is *slower* in wall-clock time than a full fine-tune. It
buys memory, not speed. And on this project the best 4-bit setting turned out to be
`gptq-nf4-g64`, which beat int4 at the same group size *and* was smaller.

📖 [chapter 11 — quantization](11-quantization.md) · [chapter 12 — LoRA](12-lora.md)

---

## Route 3 — make it faster

```mermaid
flowchart LR
    ONE["one request<br/>50 tok/s"] -->|continuous batching| BATCH["batch 32<br/>238 tok/s"]
    BATCH -->|speculative decoding| SPEC["batch 32 + draft<br/>372 tok/s"]
    classDef s fill:#2d6cdf,stroke:#1a4a9e,color:#fff
    class ONE,BATCH,SPEC s
```

Those are measured numbers on this project's 300M model, greedy, with the output verified
identical at every step. **7.4x, and not one token changed** — which is the whole appeal:
speculative decoding is an exact method, not an approximation.

```bash
SPECULATE=4 scripts/serve.sh small-code --bg
```

Speculation depth is an environment variable, not a flag — `scripts/serve.sh` treats any
unrecognised `-*` argument as an error rather than ignoring it, so `--speculate 4` exits 2.

The trade is latency: batching raises total throughput and raises per-request latency at the
same time. That is why the Playground does not batch and the server does.

📖 [chapter 17 — serving](17-serving.md) · [chapter 4 § FlashAttention](04-model.md)

---

## Route 4 — make it remember more

The context window is how much the model can see at once. Extending it costs **no training
at all** — the position encoding has no parameters, so an extended checkpoint contains
byte-identical weights.

```bash
python -m aksharallm.longctx sweep small-code     # compare every scaling method
python -m aksharallm.longctx extend small-code --factor 4 --method yarn
python -m aksharallm.longctx needle small-code    # can it find a fact buried in the middle?
```

On this project, extended 4x, the 300M model found a needle at 4,096 tokens **92.5% of the
time** (chance is 25%) — while the 13.8M model sat at chance. Retrieval over a long context
is a capability that only appears with scale; you cannot get it by asking.

**Or change the memory itself.** A hybrid model keeps softmax attention in one block of N
and puts a Gated DeltaNet layer (a fixed-size memory per head, no KV cache) in the rest:

```bash
scripts/experiment.sh tiny-hybrid       # tiny-adamw + full_attn_every: 3 (val 1.458 vs 1.475; no cliff at 2x its window)
python -m aksharallm.longctx curve checkpoints/tiny-hybrid/ckpt_best.pt --len 1024 --windows 32
```

**How you know it worked:** its val loss sits near `tiny-adamw`'s 1.4752, and its loss by
position past 512 rises less. It is built and tested ([doc 4](04-model.md) § "Linear
attention"); the measured answer goes there.

That is fluency. Whether the memory gives back what it was told is a different question,
asked by **associative recall**: documents of key–value pairs, then queries, scored by how
many pairs and how far back, past the trained window too. Three arms one key apart:

```bash
python -m aksharallm.longctx recall-data           # -> data/recall (+ easy.bin), ~3 min on the CPU
scripts/experiment.sh recall-hybrid-easy           # a curriculum: easy documents first
scripts/experiment.sh recall-hybrid                # then the full range; same for -dense, -deltanet
python -m aksharallm.longctx recall recall-hybrid --device cuda
```

**How you know it worked:** recall far above 1/64 inside the window for all three, and the
gap sweep shows which ones still find the pair once it is past position 512
([doc 19](19-long-context.md) § "A task that is all retrieval"). Measured 2026-11-22: all
three 100% inside; at 1,586 tokens dense 7%, hybrid and all-DeltaNet 100%. Compare arms
with `longctx recall-compare a.json b.json`, which pairs them query by query.

Two follow-ups (built 2026-11-22, queued for the 11-23 night). **How much can it hold?** All
three hold every one of the vocabulary's 64 keys, so the narrow arms (16-wide heads instead of
64) ask where a DeltaNet memory runs out. **Does it hold at a real size?** The same hybrid at
~101M on real text, with the needle on it and its control, paired trial for trial:

```bash
python -m aksharallm.longctx recall recall-deltanet-narrow --pairs 32,48,56,64 --gaps 0
scripts/experiment.sh small-student-hybrid         # small-student-muon + full_attn_every: 3
python -m aksharallm.longctx needle small-student-hybrid --lengths 512 1024 2048 4096 --trials 6
python -m aksharallm.longctx needle-compare A-needle.json B-needle.json
```

📖 [chapter 19 — long context](19-long-context.md)

---

## Route 5 — make it better

The expensive routes. Each one is a real research direction rather than a switch.

- **Give it a tool** — teach the chat model to write a Python call for what it cannot do in
  its head (multiplying, counting letters, dates), read the result and answer.

  ```bash
  python -m aksharallm.tools data                    # 30k teaching conversations
  python -m aksharallm.tools eval checkpoints/small-code-py-tools/sft_best.pt --label after
  python -m aksharallm.tools ask checkpoints/small-code-py-tools/sft_best.pt "What is 48213 times 9071?"
  ```

  In the portal: **☰ Menu → Tools** (the scores paired, and a box to ask it anything).

  **How you know it worked:** on the same held-out problems, accuracy with the tool beats
  accuracy without it, paired per problem, including the kind it never trained on. The SFT
  between those two commands is in [doc 6](06-posttraining.md) § "Tool use". Measured
  2026-11-20: 120 of 120 on the trained kinds (from 2), 0 of 20 on the held-out kind, where it
  called the tool and wrote a multiplication instead of `%`. Set v2 (twenty trained kinds,
  four held out) asked whether breadth fixes that, and it did not (2026-11-21): trained kinds
  81% (v1 29%, paired 250–1), held-out kinds 0/80, each answered with a neighbour's code:
  `python -m aksharallm.tools data --set v2`, then the same SFT, then
  `python -m aksharallm.tools eval <ckpt> --set v2` on both tool models and `tools compare`.

  Then reward the answer instead of imitating the call: GRPO with the tool run in the middle
  of each completion, on twelve new kinds (set `rl`), the same four held out:

  ```bash
  STAGE_RUN=small-code-py-tools-v2-grpo INIT=checkpoints/small-code-py-tools-v2/sft_best.pt TASKS=tools FILTER=8 STEPS=300 scripts/stage.sh grpo small-code-py-tools-v2
  python -m aksharallm.tools eval checkpoints/small-code-py-tools-v2-grpo/grpo_best.pt --set v2 --label setv2
  ```

  **How you know it worked:** `tools compare` of the v2 model against the GRPO one on set v2,
  the four held-out rows above all ([doc 6](06-posttraining.md) § "GRPO with the tool in the
  loop"). Measured 2026-11-21: read the probe first. It kept 27 of 480 problems, every one an
  absolute difference, so that kind went 5 → 14 of 20 and nothing else moved (held-out 0 →
  1/80). If the probe keeps one kind, the run can only teach one kind.

  The other eleven kinds were 0 of 320 completions each, so a bigger probe would find nothing.
  Set v3 shows them by imitation instead: SFT on all 32 kinds (v2's + rl's), the same four
  held out ([doc 6](06-posttraining.md) § "Set v3"; data built, queued for 2026-11-23):

  ```bash
  python -m aksharallm.tools data --set v3
  python -m aksharallm.tools eval checkpoints/small-code-py-tools-v3/sft_best.pt --set v3 --label setv3
  ```

- **Distillation** — train a small model to copy a big one's *probabilities*, not just its
  answers. Both models must share a tokenizer, so here it is between our own models. Start
  with the controlled pair: the same ~5M student from scratch and taught by `tiny`.

  ```bash
  scripts/experiment.sh tiny-student      # the control: no teacher
  scripts/experiment.sh tiny-distil       # the same student, taught by tiny (val 1.472)
  ```

  **How you know it worked:** the distilled run's **val** loss ends below the control's.
  Both are the student's plain cross-entropy, so they compare directly; the training losses
  do not (the distilled one is a mix). In the portal, both are in the run picker with Start
  on the dashboard, and the Configuration panel names the teacher. **Measured:** val 1.6341
  against the control's 1.6595 (−0.025, largest early at −0.109 by step 1,000), at 4.6× the
  wall clock. **At 300M → ~100M** it helped per step (val 3.2812 vs 3.3705) and **lost per
  hour**: the same student given the teacher's 2.9× GPU time as plain steps reached
  **3.0616**, and won on prose, Python, ARC-Easy and PIQA too. So check a distillation run
  against a matched-compute control, not only a matched-steps one ([doc 24](24-distillation.md)).
  And if the goal is only a *small file*, Route 3's quantization wins outright: the 300M at
  4 bits (209 MB) beat the best ~100M (~202 MB) by 0.47 nats of prose ([doc 11](11-quantization.md)).
- **MoE upcycling** — split the feed-forward layer of a trained model into several experts
  plus a router, so the model has more capacity at the same cost per token. Measured here at
  13.8M scale: **val 1.4081 against the dense 1.4764**. At 300M, upcycled for 737M tokens of
  continued training, it **tied** the dense control at 2.5× the cost ([doc 15](15-moe.md)):
  upcycling needs a far longer run than one card affords here.
- **Specialise it (the Python specialist)** — keep pretraining the base, but on mostly
  Python: fresh code it has never seen, deduplicated against what it has, with 30% prose
  replayed so it does not forget how to write English. This is the route to take when
  post-training has stopped helping — here, SFT, DPO and three rounds of GRPO left HumanEval
  at 3–7 of 164, because RL can only choose among programs the base can already write.

  ```bash
  python -m aksharallm.data.prepare codeparrot-python --out-dir data/py \
      --tokenizer data/blend/tokenizer.json --val-tokens 0 --skip-docs 665000 \
      --max-train-tokens 1400000000 --train-name codeparrot-fresh.raw.bin
  python -m aksharallm.data.dedup data/py/codeparrot-fresh.raw.bin \
      --write-kept data/py/codeparrot-fresh.bin --against data/blend/codeparrot-python.bin
  scripts/experiment.sh small-code-py                  # 3-4 nights; stop/resume as usual
  python -m aksharallm.eval domains small-code-py --val-bin data/blend/val.bin
  python -m aksharallm.eval domains small-code-py --val-bin data/py-heldout/val.bin
  python -m aksharallm.eval small-code-py --suite humaneval --limit 0
  # then the code SFT, on the decontaminated code mix (data.mix_sft; docs/08)
  python -m aksharallm.data.mix_sft --part data/sft-parts/self-oss-instruct \
      --part data/sft-parts/magicoder-python --part data/sft:0.32 \
      --out-dir data/sft-code --tokenizer data/blend/tokenizer.json
  scripts/stage.sh sft small-code-py
  python -m aksharallm.eval small-code-py-sft --suite humaneval-pass10 --limit 0
  ```

  **How you know it worked:** the loss on Python **no run has seen** (`data/py-heldout`,
  built in [docs/08](08-scaling.md)) falls below the base's 1.564 — here to 1.465 — while
  prose on the blend's val stays within ~0.1 of 2.763. Do not judge it on the blend's own
  Python span: that shares duplicated files with the base's training data and rewards
  memory. Greedy HumanEval counts are too small to compare at 300M, so the code SFT is judged
  sampled (`humaneval-pass10`): here pass@10 **6.7% against the general SFT's 5.3%**. In the
  portal it is `small-code-py` in the run picker, with Start on the dashboard, and the
  sampled suite is a checkbox on the **Eval** tab.

  **Where it stopped:** 737M more fresh Python (`configs/small-code-py-dense.yaml`, then
  `scripts/stage.sh sft small-code-py-dense`) lowered the loss another 0.018 and moved no
  benchmark significantly (MBPP 28 vs 27, pass@10 7.6 vs 6.7%). At 300M, the size is the cap
  ([doc 8](08-scaling.md)).
- **A better optimizer (Muon)** — the cheapest experiment on this route. Muon replaces
  AdamW for the block matrices with a step that moves every direction of a matrix equally;
  everything else, including the learning rate, stays the same.

  ```bash
  scripts/experiment.sh tiny-adamw        # the control
  scripts/experiment.sh tiny-muon         # identical but for optim.name: muon
  ```

  **How you know it worked:** `tiny-muon`'s val loss ends below `tiny-adamw`'s at the same
  step. Both are in the portal's run picker with Start on the dashboard, and the trainer's
  header line `optimizer` says which one ran ([doc 5](05-pretraining.md)). **Run
  2026-11-19:** val 1.4418 vs 1.4752 at 8,000 steps, and still ahead at matched wall clock
  (Muon's step is 23% slower). One seed at 13.8M, so a direction, not a law. **At ~100M (run
  2026-11-20):** `scripts/experiment.sh small-student-muon`, val 3.267 vs `small-student`'s
  3.371, ARC-Easy 43.2 vs 39.0% (paired p 0.006), for 3.5% more wall clock. Over the long
  budget: `scripts/experiment.sh small-student-long-muon` against `small-student-long`'s
  3.0616: 2.972, ahead from step 1,000, benchmarks no different (ARC p 0.36, PIQA p 0.85).
- **Scale up** — a bigger model on more tokens. The honest answer to most quality problems,
  and the one that costs the most.

📖 [chapter 24 — distillation](24-distillation.md) · [chapter 15 — mixture of experts](15-moe.md) ·
[chapter 8 — scaling](08-scaling.md) · [chapter 14 — synthetic data](14-synthetic-data.md)

---

## Route 6 — do something other than text

The same transformer, unchanged, pointed at a different kind of data.

```mermaid
flowchart TD
    T["the same transformer"] --> A["🔊 audio<br/>a codec turns sound into integers"]
    T --> V["🖼️ vision<br/>an image is already a grid of numbers"]
    A --> R["🎙️ dictation<br/>speech in, text out<br/>(its own encoder, CTC)"]
    T --> D["🎲 diffusion<br/>fill in blanks instead of<br/>predicting the next token"]
    T --> W["🎮 world model<br/>the next frame of a game<br/>we wrote"]
    T --> P["🎨 pictures<br/>an image tokenizer, then<br/>a transformer that draws"]
    classDef s fill:#2d6cdf,stroke:#1a4a9e,color:#fff
    class T s
```

**A world model** is the fourth: the transformer predicting the next *frame* of a game we
wrote (push boxes onto goals), from the frames before it and the action. Each cell is a
token, so it needs no codec and no new trainer:

```bash
python -m aksharallm.world prepare                 # 60,000 random games -> data/world/
scripts/experiment.sh world-sokoban                # ~6 min on a 3090; 100% exact frames (solved)
python -m aksharallm.world eval checkpoints/world-sokoban/ckpt_best.pt
python -m aksharallm.world play checkpoints/world-sokoban/ckpt_best.pt
python -m aksharallm.world results                 # every saved evaluation
```

Sokoban is solved, so the next world is one that can't be: **keys** adds a key that is never
drawn once picked up (whether a door opens depends on memory) and a floor that slips one move
in ten (the right answer is a distribution). It is scored on calibration, not exact frames:

```bash
python -m aksharallm.world prepare --game keys     # -> data/world-keys/
scripts/experiment.sh world-keys                   # same model and budget
python -m aksharallm.world eval checkpoints/world-keys/ckpt_best.pt --episodes 600
```

`world-keys` was too sure that agents had keys (mean belief 0.281 where 0.237 were held),
because its agent walked to doors when it had one. The blind agent never does. Measured: on
the blind agent's games the old model believes 0.204 where 0.065 is true; the one trained on
them believes 0.062, and still 0.86 when it saw the pickup:

```bash
python -m aksharallm.world prepare --game keys --policy blind     # -> data/world-keys-blind/
scripts/experiment.sh world-keys-blind
python -m aksharallm.world eval checkpoints/world-keys-blind/ckpt_best.pt --episodes 1000
```

In the portal: **☰ Menu → World** (scores beside the copy baseline, and a game drawn beside
the truth).

**How you know it worked:** next-frame exact accuracy on `moved` and `pushed` (where copying
the last frame scores 0%), and rollouts that stay exact for several steps without producing
an impossible frame. For `keys`: KL from the true next-frame distribution near 0, and at a
door a belief near 1 when the pickup is in view and near 0 when nothing is held, and a mean
belief over doors with no pickup in view that matches the share really held (calibrated).
📖 [chapter 25 — world model](25-world-model.md)

**Making pictures** is the other direction from vision: generate them, not read them. The
first piece is an **image tokenizer** (G0): the audio codec in two dimensions, turning a
64×64 shapes picture into an 8×8 grid of codes and back, judged by a program that reads each
reconstruction back (count, colour, shape) and is exact on every original:

```bash
python -m aksharallm.pictures read                 # the judge on the corpus: must be 100%
scripts/audio.sh imgtok-shapes                     # train (and imgtok-shapes16, the 16x16 grid)
python -m aksharallm.pictures report imgtok-shapes # PSNR + what the judge reads, 1-4 codebooks
python -m aksharallm.pictures reports
```

In the portal: **☰ Menu → Pictures** (the table, the gallery, two reports paired).

**How you know it worked:** the originals' row at 100% (the judge's control), "all three"
near it at four codebooks, the held-out purple triangles as good as the rest, and every
codebook with hundreds of entries in use.

The second piece (**G1**) draws from a sentence: a transformer reads "two red circles" and
writes the picture's codes, with classifier-free guidance pushing the drawing towards the
words, and the same judge reads the result:

```bash
python -m aksharallm.pictures codes imgtok-shapes --books 2      # the corpus as codes
scripts/audio.sh imggen-shapes                                   # train G1
python -m aksharallm.pictures draw imggen-shapes "two red circles" --guidance 3
python -m aksharallm.pictures gen-report imggen-shapes --guidance 3   # all 60 captions
```

In the portal: **Pictures → From a sentence to a picture** (pick three words, Draw).

The best G1 so far trains on 64,000 pictures with a slot embedding (`scripts/audio.sh
imggen-shapes64k-pos-long`; the corpus and codes commands are in chapter 26).

The third piece (**G2**) draws the way Stable Diffusion 3 does: pure noise moved to a picture in
50 small steps by **flow matching**, with the same transformer run over picture patches, the
same judge and the same captions, so it compares drawing for drawing with G1:

```bash
scripts/audio.sh flow-shapes                                          # train G2
python -m aksharallm.pictures gen-report flow-shapes --guidance 3 --k 32
python -m aksharallm.pictures draw flow-shapes "three purple triangles"
```

The fourth piece (**G3**) is G2 in the image tokenizer's 8×8×64 latent instead of pixels, the
way every real image model works: 64 tokens instead of 256, and the tokenizer's decoder paints
the result (`python -m aksharallm.pictures latents imgtok-shapes --corpus data/vision/shapes64k
--out data/pictures/latents-imgtok-shapes-64k`, then `scripts/audio.sh flow-latent-shapes`).
First run: 16 minutes instead of ~42, colour and shape kept, count down to 88% (it sometimes
puts two shapes touching): cheaper, coarser. The finer 16×16 latent scores ~50%: reconstructing
perfectly does not make a latent easy to generate (chapter 26). A continuous autoencoder with a
light KL term (`scripts/audio.sh ae-shapes`, then `flow-ae-shapes`) fixes it: 98.9%, level
with G2, in 15 minutes.

The fifth piece (**G4a**) reads a sentence instead of three words: the frozen `tiny` model
turns the caption into vectors that the flow model reads (`scripts/audio.sh flow-text-shapes`).
First run: 99.3% on the plain captions, 99.0% on a phrasing it never saw, and the Draw panel
takes any sentence ("could you paint three yellow squares please": 4 of 4 right).

The sixth (**G4b**) is a judge that learned: our own contrastive picture-caption model, the
kind real image models are scored with, trained on the CPU in about twenty minutes and trusted
only where it agrees with the reader. It also brings captions that say size and place
("two big red circles on the left"), with circles on the right held out:

```bash
python -m aksharallm.pictures scenes                     # the scenes corpus (seconds)
scripts/audio.sh clip-shapes                             # the contrastive model
python -m aksharallm.pictures clip-report clip-shapes    # beside the reader, on known pictures
python -m aksharallm.pictures gen-report imggen-shapes-gpu --clip clip-shapes
scripts/audio.sh ae-scenes                               # then flow-text-scenes: drawing scenes
```

**How you know G4b worked:** the model picks every original's own caption (100%, held-out
combinations included), and on real drawing mistakes it agrees with the reader 95–98% of the
time (kappa ~0.9). Where it does not, read why (it cannot say "five" if no caption does;
`pictures clip-calibrate clip-shapes` adds a "none fits" floor, at a cost the report shows).
The scenes model draws 91% of seen captions right (the autoencoder's own ceiling is 93%) and 85%
of the held-out ones at guidance 3 (67% without: circles on the right only come out round with
guidance).

The seventh (**G4c**) is real photos: COCO 2017 (118k photos, five people-written captions each),
cut to 64×64, drawn from a caption read by the frozen 300M, and judged by a contrastive model
trained on COCO, every number printed beside the real photo's and chance:

```bash
python -m aksharallm.pictures coco                       # the three COCO zips in data/coco/raw/ first
scripts/audio.sh ae-coco                                 # then clip-coco, then flow-coco
python -m aksharallm.pictures coco-report flow-coco --clip clip-coco --guidance 3
```

**How you know G4c worked:** the drawings' own captions land in the top 5 of 1,000 far more often
than chance (0.5%), closing on the real photos' rate, and their distance to the real photos in our
features shrinks toward what two halves of the real photos score. Measured 2026-11-23: top 5
18% at guidance 1 and 60% at guidance 3, real photos 34%, distance 0.08 against 0.04; the
bear, the stop sign and the kitchen are recognisable at 64 px. Past the real photos' row the
judge is rewarding typical drawings, not better ones ([doc 26](26-pictures.md) § Measured: real
photos).

The eighth is **sharper photos**: the drawings are no sharper than the autoencoder that paints
them, and `ae-coco` keeps only 54% of a photo's fine detail. A patch discriminator beside its
pixel loss (`ae-coco-gan`), then the same flow model on its latent:

```bash
python -m aksharallm.pictures ae-report ae-coco                         # how sharp is it now?
scripts/audio.sh ae-coco-gan                                            # then flow-coco-gan
python -m aksharallm.pictures ae-report ae-coco-gan --against ae-coco      # paired per photo
python -m aksharallm.pictures coco-report flow-coco-gan --clip clip-coco --guidance 3
```

**How you know it worked:** sharpness moves toward 1.00 for the reconstructions *and* for the
drawings, and the reconstructions' top 5 does not fall (texture that is not in the photo would
cost it). Measured: reconstructions 0.54 → 0.77, drawings 0.47 → 0.68, and the drawings' top 5 at
guidance 1 rose too (18% → 22%, p 0.005).

The ninth is **larger photos**: the same two runs at 128×128, with the latent compressing exactly
as much and the flow model reading the same 64 tokens, judged by the 64-px judge after shrinking:

```bash
python -m aksharallm.pictures coco --out data/vision/coco128 --size 128
scripts/audio.sh ae-coco128-gan                                          # then flow-coco128-gan
python -m aksharallm.pictures coco-report flow-coco128-gan --guidance 1
```

**How you know it worked:** faces and lettering in the gallery, and sharpness *at 64 px* above
the 64-px model's; top 5 may move little, since the judge sees 64 px either way. Measured: the
sharpness rose (0.68 → 0.75) and top 5 *fell* (22% → 18%, p 0.025), so at the same model size
and steps the bigger picture does not help ([doc 26](26-pictures.md) § Larger photos).

The tenth is **moving pictures (G5)**: short clips of moving shapes, the flow model drawing eight
frames at once in the shapes autoencoder's latent, each frame judged by the reader and the motion
by where the shapes went:

```bash
python -m aksharallm.pictures videos                     # the clip corpus (seconds)
python -m aksharallm.pictures video-latents ae-shapes    # every frame to the latent
scripts/audio.sh flow-video-shapes
python -m aksharallm.pictures video-report flow-video-shapes --guidance 1
```

**How you know it worked:** every frame reads right *and* the shapes moved the asked way, on
captions it saw and on the two combinations it never did: purple triangles and circles moving up
([doc 26](26-pictures.md) § G5). In the portal: Pictures → Moving pictures (G5). Measured: 86% of clips right in
every frame, 87% of circles moving up, motion 98–100%; the misses are a wrong count held steady.
A bigger transformer (`scripts/audio.sh flow-video-shapes-big`, 39M against 15M, 2.1x the GPU time)
fixes most of it: 95% of seen clips, 97.5% of circles moving up, three shapes 79% → 92%. The same
GPU time spent as steps on the small model (`flow-video-shapes-long`) reaches only 91% and 81%: size, not compute.

**Then physics (G5b): bouncing shapes.** The model is given the first two frames of a clip and
draws the next six; every shape bounces off the walls, and the judge holds each drawn shape to
within 2 pixels of where the simulator put it:

```bash
python -m aksharallm.pictures bounces                    # the bouncing corpus (~5 min)
python -m aksharallm.pictures bounce-read --through ae-shapes   # judge + baselines: must be 100%
python -m aksharallm.pictures video-latents ae-shapes --corpus data/vision/bounce48k
scripts/audio.sh flow-bounce-shapes
python -m aksharallm.pictures bounce-report flow-bounce-shapes
```

**How you know it worked:** it beats the **straight on** baseline (keep the velocity, never
bounce), which is right on only 1% of clips that bounce, and it gets circles bouncing off the top
wall, which training never showed ([doc 26](26-pictures.md) § G5b). In the portal: Pictures →
Bouncing shapes (G5b). First run (39M, 2 h 40 min): the bounce is learned (a bouncing clip drifts
3 px by frame 8, sliding through the wall 36), circles off the top as well as seen clips, but the
speed is read ~0.45 px/frame wrong, so only 20% of clips stay within 2 px in all six frames (72%
within 4 px). **Three given frames** (`scripts/audio.sh flow-bounce-shapes3`, paired against the
two-frame model judged on the same frames with `bounce-report --judge-from 4`) fix it: 20% → **74%**
of seen clips within 2 px (498–10), circles off the top 18% → 83%, 99% within 3 px; the speed
error per frame halves. **Four given frames** (`scripts/audio.sh flow-bounce-shapes4`, all three judged from frame 5): 74% → **97%** of seen clips within 2 px (220–11), circles off the top 99%; at a matched horizon 88% → 97%, but the error per frame did not halve again (~0.20 → ~0.17 px), so more given frames have stopped paying.

**Then collisions (G5c).** The same box, and now the shapes bounce off each other too, like
billiard balls. Two or three shapes a clip, the first three frames given:

```bash
python -m aksharallm.pictures bounces --world collide          # the colliding corpus (~15 min)
python -m aksharallm.pictures bounce-read --world collide --through ae-shapes   # must be 100%
python -m aksharallm.pictures video-latents ae-shapes --corpus data/vision/collide48k \
    --out data/pictures/latents-ae-shapes-collide48k
scripts/audio.sh flow-collide-shapes
python -m aksharallm.pictures bounce-report flow-collide-shapes
python -m aksharallm.pictures bounce-report flow-bounce-shapes3 --world collide  # the control
```

**How you know it worked:** two numbers, both in the report. **Follows the collision**: after
two shapes meet, are the drawn ones closer to the physics than to passing through each other?
And **within 2 px**, paired clip by clip with `bounce-compare` against the three-frame bounce
model, which never saw a collision, and the **walls only** baseline. First run (2026-12-01,
2 h 55 min): it follows the collision in **94%** of frames against the bounce model's 3%, but
only 3.3% of colliding clips stay within 2 px (bounce model 2.9%, walls only 4.0%), and colliding
triangles, never trained, follow in only 44%: it learned which way shapes turn, not the outgoing
speed to a pixel, and not independently of the shape ([doc 26](26-pictures.md) § G5c). Twice the steps
(`scripts/audio.sh flow-collide-shapes-long`) doubles the colliding clips within 2 px (3.3 → 6.9%,
24–4) and follows the collision in 98% of frames, but leaves colliding triangles at 1.7%. A held-out collision angle
(`bounces --world collide-angle`, then `scripts/audio.sh flow-collide-angle-shapes`) tests the rule
on shapes training saw collide: collisions from above or below, never trained, turn the right way
in 91% of frames, as often as seen ones, so the rule transfers; precision is what is left. A bigger
model (`scripts/audio.sh flow-collide-shapes-big`, 86M) helps per step (5.5%) but not past the
60k-step run, and the report's **from pixels** column (the exact physics started from what the
given frames show: 75%) says the frames carry the answer: the model is the limit. Four times
the clips at the same steps (`scripts/audio.sh flow-collide-shapes-192k`) changes nothing (2.7%):
scaling the same model has run out, and what is left is how the problem is posed. Before changing
it, measure whether the miss is the sampler's noise or the model's belief: `python -m
aksharallm.pictures bounce-report flow-collide-shapes --draws 8 --device cuda` draws every clip
eight times and splits the error into bias and spread ([doc 26](26-pictures.md) § Bias or noise).
In the portal: Pictures → Bouncing shapes (G5b) and collisions (G5c), world *collide*, **Draws per
clip**. Measured: the sampler's settings change nothing, but the average of eight draws more
than doubles the colliding clips within 2 px (60k model 6.9 → 15.2%); about 60% of a draw's error
is belief, 40% noise. A first state head (`scripts/audio.sh flow-collide-shapes-state`, a head
that says every shape's position and velocity as numbers beside the picture) failed: it learned to
read the half-drawn frames instead of predicting them, and its gradient swamped the drawing (0.2%
vs 30.3%; [doc 26](26-pictures.md) § A state head). The second try trains the head only on clips
whose predicted frames are pure noise, so it has to predict: `scripts/audio.sh
flow-collide-shapes-state0`. It worked: drawings 30.3 → 39.2% seen and 3.3 → 10.1% colliding
within 2 px (the 60k control's level at half the steps), and on colliding clips the head's
numbers beat its own drawings, 16.6% vs 10.1%. So the next run draws from them: `scripts/audio.sh
flow-collide-shapes-cond` gives every predicted frame one token per shape holding the head's
centre and velocity, and `bounce-report flow-collide-shapes-cond --state-from truth` shows how
closely the drawing follows the numbers it is given ([doc 26](26-pictures.md) § Drawing from the
numbers). Measured 2026-12-07: the drawings follow the head (colliding 12.1% drawn, 13.7% from its
numbers; 66.4% when handed the true numbers), but the head was no better than state0's, so the
next thing to improve is the head itself. Averaging several readings of it (`bounce-report
--head-reads 8`) changes nothing: its readings barely vary, so its error is bias. So the numbers are now made
outside the head: `python -m aksharallm.pictures.train_rollout configs/rollout-collide-sub.yaml`
trains a per-patch shape reader on the frozen model's given frames plus a learned dynamics,
`python -m aksharallm.pictures rollout-check rollout-collide-sub` scores those numbers alone,
and `bounce-report flow-collide-shapes-cond --state-from rollout --rollout rollout-collide-sub`
draws from them: colliding 12.1 → **19.0%** within 2 px, seen 45.2% (doc 26 § Find, then carry
forward; Pictures tab → Find, then carry forward). Ten sub-steps a frame
(`configs/rollout-collide-k10.yaml`) make better numbers (39.1%) and drawings (22.5%); training
the five-step version four times as long made it worse (doc 26 § Better dynamics). Then the
drawing itself: `scripts/audio.sh flow-collide-shapes-cond-sharp` retrains it with 0.3 px of
noise on the numbers it is given instead of 1.5, and handed the true numbers it draws **100%**
of colliding clips within 2 px (was 66.4%); `bounce-report flow-collide-shapes-cond-sharp
--state-from rollout --rollout rollout-collide-k10` draws it from the learned numbers:
colliding clips **36.0%** within 2 px (cond 22.5%; the numbers themselves 39.1%), so the drawing
keeps 92% of what it is handed and the numbers are the whole remaining gap. To see where the
numbers lose, `python -m aksharallm.pictures dynamics-check rollout-collide-k10` (CPU, ~2 min;
Pictures tab → *Where does the dynamics lose?*) starts every clip from the true state and splits
it at the first collision: a collision turns a quarter-pixel error into a missed clip (the exact
simulator nudged 0.25 px keeps 82%), and both the learned approach (0.36 px off at contact) and
the outgoing velocity (0.32 px/frame) are at that scale (doc 26 § Where the dynamics loses).
`python -m aksharallm.pictures.train_rollout configs/rollout-collide-contact.yaml` trains the
same dynamics with its pairs allowed to act only through a learned contact gate, along the line
of centres, equal and opposite (doc 26 § A dynamics that waits for contact); score it with
`dynamics-check rollout-collide-contact` beside k10. Its first run (night of 2026-12-11)
diverged to NaN at step ~13,500 and saved those weights, so it scores 0%; up to step 12,000 it
was level with k10, not ahead. With the contact term bounded and the trainer skipping
non-finite steps and keeping its best weights, the rerun (night of 12-12) trained cleanly and
**tied k10**: 55.8% of colliding clips from the true state (k10 55.9%), 36.0% from the reader
(39.1%), drawn 32.2% (36.0%). Its approach error was larger (0.41 px), near walls too, so the
quarter pixel is lost in how one shape is carried and bounced, not in the pair term; k10 stays
the dynamics to use. The reader is the larger loss (from its numbers even the exact simulator
keeps only 64%), and its 0.31 px is the autoencoder latent's, not its own: blob centres off the
given frames' pixels are 0.12 px off. `python -m aksharallm.pictures.train_rollout
configs/rollout-collide-sharp.yaml` trains a reader of the pixels (`reader_kind: pixels`) and
borrows k10's dynamics unchanged; score it with `rollout-check rollout-collide-sharp` beside k10
(Pictures tab → *Find, then carry forward*: pick the run, and the table says which reader made it;
doc 26 § A sharper reader). Run the night of 2026-12-13: the exact simulator from its reading
keeps **77.7%** of colliding clips (64.0% from the old reader, 74.8% for simulator-from-pixels),
the learned numbers 47.2% (39.1%), and drawn from them **45.3%** (36.0%, paired 80–29). The
dynamics is now the larger loss: 55.9% even from the true state. `configs/rollout-collide-contactw.yaml`
goes after it: k10's recipe with the frames around each collision counting four times in the
training loss (`contact_weight: 3.0`; doc 26 § Weighting the loss toward collisions). Run the night
of 2026-12-23, it made things worse: 51.9% of colliding clips from the true state (55.9%), drawn
40.6% (45.3%, paired p 0.014), and it lost more speed in the collisions it was weighted toward.
Whether a 4-point gap is real depends on how far two seeds of one recipe land apart, so
`configs/rollout-collide-k10-seed2.yaml` (the same recipe, seed 2) ran the night of 2026-12-24: it
lands **6 points** from the first seed (62.0 against 55.9% of colliding clips from the true state,
paired p 0.001; drawn 46.8 against 45.3%). That is larger than the contact (55.8%) and weighted
(51.9%) gaps, so neither result is established: comparing recipes here needs several seeds each
(doc 26 § How far apart are two seeds?). Seed 2 is the best single dynamics so far. Two more seeds
of each recipe (`configs/rollout-collide-k10-seed3.yaml`, `-seed4`, `rollout-collide-contactw-seed2`,
`-seed3`) are queued for the nights from 2026-12-25, so each recipe is judged on three runs.

**How you know G2 worked:** first run, 56 minutes on the card: 99% of seen captions and 100% of
the never-seen purple triangles drawn right, against 89% / 70% for the best G1, no copies.

**How you know it worked:** most seen captions drawn right, the four purple-triangle captions
(never in training) drawn right too, and few drawings that are code-for-code copies of a
training picture. 📖 [chapter 26 — pictures](26-pictures.md)

The point of every one is how little had to change. Audio needed a codec and got TTS and ASR
as *one model in two orders*. Vision needed no codec at all — patches replace one — and
trains 0.82M new parameters against 13.77M frozen ones. Diffusion needed no second trainer:
the existing pretraining loop grew one seam for the objective.

**Dictation** is the branch that is *not* the same transformer: listening well wants an
encoder that reads the spectrogram directly, so it is a Conformer trained with CTC, reusing
the audio front end. It is measured against a list of what a dictation app gets wrong once
someone actually uses it — words on silence, accents, names — and **check 1 already found a
bug in our own model**: it wrote text on silence until it was trained on clips with nothing
to say. You know it worked when `asr silence` prints `0 characters`, and when `asr eval`
shows the worst speaker beside the median rather than one average.

On top of the ear sits the part that makes it **dictation**: a punctuation **tagger** (it
labels words and cannot write one, so cleanup never puts words in your mouth), a memory of
your corrections, and a keyboard shortcut that types the finished text into whatever app you
are in. In order: train the tagger (about an hour on the card), run the day-two suite, then
start the daemon and install the shortcut. You know it worked when `asr daytwo` prints `0
words invented` and a rising curve on check 5, and when pressing the shortcut, talking and
pressing it again types a punctuated sentence where your cursor is (the words appear in the
notification while you talk). Then make it harder: test-other, real noise and your own voice
say how far from audiobook speech it still works, and the 460-hour run is the fix they point at. (Typing into other apps needs
`sudo apt install xdotool xclip` once, and the daemon started after each reboot —
[chapter 23 § Using it, step by step](23-speech-recognition.md).)

```bash
scripts/audio.sh codec-lj                          # train the speech codec (done: 2.60 dB at 4 kbps)
python -m aksharallm.audio encode checkpoints/codec-lj/ckpt_best.pt --corpus data/audio/lj --out data/audio/lj-codes
scripts/audio.sh audiolm-lj                        # text-to-speech in LJSpeech's voice
scripts/audio.sh audiolm-lj-stop                   # ...plus a stop head, so it picks its own length
python -m aksharallm.audio tts-report checkpoints/audiolm-lj-stop/ckpt_best.pt --duration own   # judged by asr-libri460 (54.9% WER)
python -m aksharallm.audio speak checkpoints/audiolm-lj-stop/ckpt_best.pt "Any sentence you like."
python -m aksharallm.audio codec-transfer checkpoints/codec-lj/ckpt_best.pt --cpu   # does the codec carry other voices? (no: 9.1 vs 2.5 dB)
scripts/audio.sh codec-many         # the codec again on LJ + LibriSpeech 460 h, from codec-lj (run 2026-11-19: other voices 9.1 → 3.7 dB)
scripts/audio.sh codec-many-content # the same, with codebook 0 taught by our recogniser (run 2026-11-19: no better than codec-many)
scripts/audio.sh speaker-libri      # a speaker model: does a voice still sound like itself? (trained 2026-11-19, ~16 min)
python -m aksharallm.audio encode-many checkpoints/codec-many/ckpt_best.pt --corpus data/audio/lj --corpus data/asr/train-clean-100 --corpus data/asr/train-clean-360 --out data/audio/many-codes --speaker checkpoints/speaker-libri/ckpt_best.pt
scripts/audio.sh audiolm-many       # multi-speaker TTS on codec-many, voice from a reference clip (run 2026-11-20: 57% WER, own voice 37/40)
python -m aksharallm.audio speak checkpoints/audiolm-many/ckpt_best.pt "Any sentence." --voice logs/audio/speak/voice-1089-unseen.wav
python -m aksharallm.audio codec-transfer checkpoints/codec-many-content/ckpt_best.pt --judged 1,4,8   # does codebook 0 alone carry the words? (no better than codec-many's)
python -m aksharallm.audio speak checkpoints/audiolm-many/ckpt_best.pt "Any sentence." --prompt logs/audio/speak/voice-1089-unseen.wav --prompt-text "after early nightfall the yellow lamps would light up here and there the squalid quarter of the brothels"   # clone a voice by continuing a recording of it
python -m aksharallm.audio encode-many checkpoints/codec-many/ckpt_best.pt --corpus data/asr/test-clean --out data/audio/many-unseen-codes --speaker checkpoints/speaker-libri/ckpt_best.pt
python -m aksharallm.audio tts-report checkpoints/audiolm-many/ckpt_best.pt --codes data/audio/many-unseen-codes --val-clips 200 --prompt   # speakers it never heard, cloned
scripts/audio.sh audiolm-many-long  # audiolm-many continued to 60k steps (WER 57 -> 41%)
python -m aksharallm.audio tts-reports             # every TTS report; the Audio tab's TTS panel shows the same
python -m aksharallm.audio tts-compare logs/audio/tts-audiolm-many-step29000-own-promptitems.json logs/audio/tts-audiolm-many-step29000-own-prompt.json   # paired per sentence
python -m aksharallm.audio speaker-eval checkpoints/speaker-libri/ckpt_best.pt   # its EER on unseen speakers (0.42%)
python -m aksharallm.vision caption vision-shapes  # caption held-out images and score them
scripts/audio.sh asr-synth                         # a recogniser, no download, minutes
python -m aksharallm.asr fetch train-clean-100     # then pack it, and scripts/audio.sh asr-libri100
python -m aksharallm.asr eval asr-synth --corpus data/audio/synth-asr --split val --val-clips 40
python -m aksharallm.asr silence asr-synth         # day-two check 1: must print 0 characters
python -m aksharallm.asr lm fetch                  # the text a word LM is counted from (1.5 GB)
python -m aksharallm.asr lm build                  # a word LM for spelling
python -m aksharallm.asr tune asr-libri100         # choose the beam's weights on dev-clean only
scripts/experiment.sh punct                        # the punctuation tagger (~1 h on the card)
python -m aksharallm.asr daytwo asr-libri100       # every day-two check in one pass
python -m aksharallm.dictate daemon --bg           # load the models once, then...
python -m aksharallm.dictate install-shortcut      # ...<Super><Alt>d dictates into any app
python -m aksharallm.asr robust asr-libri100       # WER in a kitchen, cafe, street, car…
python -m aksharallm.asr myvoice record            # your own voice as a test set
python -m aksharallm.asr myvoice record --set train  # ...and 293 more sentences, then:
scripts/audio.sh asr-me                            # adapt the recogniser to your voice
scripts/audio.sh asr-libri460                      # 4.6x the speech, once train-clean-360 is packed
python -m aksharallm.diffusion tiny-diffusion infill \
    --prefix "Once upon a time" --suffix "and they all went home."
```

📖 [chapter 21 — audio](21-audio.md) · [chapter 22 — vision](22-vision.md) ·
[chapter 23 — speech recognition](23-speech-recognition.md) ·
[chapter 20 — diffusion](20-diffusion.md) · in the portal: the **Dictation** tab — dictate,
correct and see what it learned at the top, the desktop shortcut below that, and a *Run it
from here* panel that runs every `asr` command above with the same CLI

---

## Route 7 — know what you built

Not really a route: this is the thing you do at every milestone. There are seven
measurements, they answer different questions, and **none of them is a substitute for
another**. This section is what to run, when, and how to read the answer.

### When each one fires

```mermaid
flowchart TD
    P["pretraining finishes"] --> R["📄 run report"]
    P --> B["📊 benchmarks"]
    B --> C{"🔍 contamination"}
    C -->|clean| Q["numbers are quotable"]
    C -->|dirty| RS["re-score without<br/>the leaked items"]
    RS --> Q
    P --> D["🪓 per-domain loss"]
    P --> K["🎯 calibration"]

    Q --> SFT["SFT"]
    SFT --> D2["🪓 per-domain again<br/><i>did Python survive?</i>"]
    SFT --> DPO["DPO"]
    DPO --> K2["🎯 calibration again<br/><i>alignment usually breaks it</i>"]

    classDef s fill:#2d6cdf,stroke:#1a4a9e,color:#fff
    classDef m fill:#e8f0fe,stroke:#2d6cdf,color:#1a1a1a
    class P,SFT,DPO s
    class R,B,D,K,D2,K2,RS m
```

### The seven, and how to read each

Every command takes a checkpoint; a run name resolves to that run's best.

| # | What it answers | Run it | Portal |
|---|---|---|---|
| 1 | What happened in that run? | `python -m aksharallm.train.report small-code` | **Report** |
| 2 | Is it any good? | `python -m aksharallm.eval small-code --suite all --limit 0 --label base` | **Eval** |
| 3 | Are those scores honest? | `python -m aksharallm.eval contaminate --config configs/small-code.yaml --verify` | **Eval** |
| 4 | Is prose or code harder for it? | `python -m aksharallm.eval domains small-code` | **Eval** |
| 5 | Is its confidence honest? | `python -m aksharallm.eval calibrate small-code` | **Eval** |
| 6 | How much of the corpus was repeats? | `python -m aksharallm.data.dedup data/blend/codeparrot-python.bin` | **Eval** |
| 7 | What is it doing internally? | `python -m aksharallm.interp lens small-code` | **Interp** |
| — | What did the electricity cost? | `python -m aksharallm.portal.cost report` | **Cost** |

**1 · The run report.** Written automatically when a run finishes its budget. Read the
**findings** section first — it is the part that is not just a restatement of the log. It
measures loss spikes against the EMA rather than against the previous step, and a throughput
regression against the median session rather than the fastest, because both of the naive
versions cry wolf constantly.

**2 · Benchmarks.** *A single score means nothing.* Read every number against three things:
the chance line, its own error bar, and what the same suite scored earlier. `eval suites`
prints what to **expect** from each one before you run it, which is what stops 25.8% on MMLU
reading as a failure — 25% is chance, and a 300M model sitting on it is the correct result.
Suites that move at this scale are PIQA, ARC-Easy and HellaSwag; MMLU, ARC-Challenge, GSM8K
and HumanEval are not expected to leave the floor until an order of magnitude more
parameters. **Worry if** a suite is *below* chance by more than its error bar — that is a
scoring bug, not a weak model.

**3 · Contamination.** How much of the benchmark was already in the training data. Two
columns, counted separately and read differently: **`question` leaking is normal and mostly
harmless** — benchmark questions are public web text — while **`answered`** is the question
*with its answer*, which is what a contaminated corpus memorises. Watch the **`too short`**
column: items under 13 tokens cannot be checked at all, so "0% dirty" on a suite of
one-line questions can mean "0% checked". Then re-score rather than eyeballing the rate:

```bash
python -m aksharallm.eval contaminate --report logs/eval/<report>.json \
    --against logs/eval/<result>.json
```

A suite that is 1% dirty and scores the same either way is fine. One that gains points on
exactly the dirty items is telling you something. **Worry if** the clean score moves by more
than the suite's error bar.

**4 · Per-domain loss.** A blended run reports one validation number over 85% prose and 15%
Python, so the average is 85% prose by construction and the model's Python ability is nearly
invisible in it. Split, they are not alike: **prose 2.7696 (ppl 15.95) vs Python 1.2558
(ppl 3.51)**. Run it after pretraining for the record, and **again after SFT** — SFT is all
prose, so if Python loss climbs while the blended total barely moves, that is catastrophic
forgetting and the total is precisely the number that will not show it. The check that the
split is honest is that the parts blend back to the run's own val loss.

**5 · Calibration.** Everything else asks whether the model is *right*. This asks whether,
when it says it is 80% sure, it is right 80% of the time. A model can be accurate and
overconfident, or weak and perfectly honest, and accuracy cannot tell those apart. Read
**ECE** — average gap between confidence and correctness — but always beside accuracy, never
instead of it: a model that always predicts the base rate with the base rate's confidence
has near-perfect ECE and is useless. **ECE moves with bin count** (10 / 15 / 30 are all
reported for that reason), so only compare like with like. A fitted **temperature near 1.0**
means there is nothing a single scalar can fix — the model is already honest. Run it again
**after DPO**: alignment is where calibration usually degrades, and the base-model number is
what makes that visible.

**6 · Duplicates.** How much of the corpus is the same thing twice. Quote it **per offset**
and take at least two — the first sample came from the front of the file, which is not
representative. Measured here: fineweb-edu **0.014%** of tokens against codeparrot-python
**8.04%**, two hundred times apart, because FineWeb's own pipeline already deduplicates and
CodeParrot is full of vendored files and forks (largest cluster: 175 copies of one file).

**7 · Interpretability.** The only one that is about mechanism rather than score, and the
only one you run out of curiosity rather than duty. Its rule: **a picture that is wrong is
still a picture**, so every tool here is pinned to something unarguable — the last logit-lens
row equals the model's real prediction, a final-layer patch restores exactly 100%. This
project's 300M model only settles on the answer to "The capital of France is" at **block 20
of 24**, after eleven changes of mind. Three independent methods agree on block 20, which is
the only reason to believe any of them.

### If you have just finished pretraining, in order

```bash
python -m aksharallm.train.report small-code                     # what the run did
python -m aksharallm.eval small-code --suite all --limit 0 --label base
python -m aksharallm.eval contaminate --config configs/small-code.yaml --verify
python -m aksharallm.eval domains small-code                     # prose vs Python
python -m aksharallm.eval calibrate small-code                   # honest confidence?
```

Do all of it **before** SFT. Every one of these describes the base model, and SFT is the
point after which you can no longer measure what the base model was.

📖 [chapter 13 — evaluation](13-eval.md) ·
[chapter 18 — interpretability](18-interpretability.md) ·
[chapter 10 — the run report](10-running-and-watching.md)

---

## Learning it rather than running it

Every stage above has a lesson that makes you *break* the code and watch a real test go red.

```bash
python -m aksharallm.learn list          # all 21, with what is unlocked
python -m aksharallm.learn show data     # lesson ids are names, not numbers
python -m aksharallm.learn check data    # run its real pytest node
```

In the portal: the **Learn** tab, with a run-the-check button and prerequisites gated the
same way post-training is.

📖 [chapter 16 — the learning path](16-learning-path.md)

---

## The rules that apply to every route

Four things this project learned the expensive way, which are true no matter which route
you are on.

1. **One number is not a measurement.** A benchmark score needs a chance line, an error bar
   and a previous value. A loss curve needs the EMA it is being compared against.
2. **Stopping is free; guessing is not.** Every trainer here can be stopped and resumed
   bit-for-bit. There is no reason to let a run you doubt keep going.
3. **A picture that is wrong is still a picture.** Every diagnostic in this repo is pinned to
   something unarguable — the last logit-lens row equals the model's real prediction, a
   final-layer patch restores exactly 100%. Without a pin, a plausible chart is worse than
   no chart.
4. **The browser and the terminal must never disagree.** The portal shells out to the same
   scripts and reads the same files. It is a view, not a second system — which is why
   killing the portal never stops training.

---

## The code, in reading order

This chapter is a map rather than an implementation, so its reading order is the launchers —
the scripts that actually sequence the stages above.

1. [scripts/phase1.sh](../scripts/phase1.sh) — the whole pipeline, small enough to read in
   one sitting. Start here.
2. [scripts/phase2.sh](../scripts/phase2.sh) — the real base model: pre-flight, smoke test,
   the pid/log contract every other launcher copies.
3. [scripts/stage.sh](../scripts/stage.sh) — SFT, DPO and GRPO, with the prerequisite gating
   enforced in the script rather than in the browser.
4. [scripts/experiment.sh](../scripts/experiment.sh) — the Phase-1-scale experiments (MoE,
   diffusion), which are a different shape from a six-day run.
5. [scripts/audio.sh](../scripts/audio.sh) — the same contract again, for a model that is not
   a transformer over text.
6. [scripts/serve.sh](../scripts/serve.sh) and [scripts/stop.sh](../scripts/stop.sh) — the
   two ends of a run's life.
7. [aksharallm/portal/runs.py](../aksharallm/portal/runs.py) — how the browser drives all of
   the above without becoming a second system.

---

Next: [2. Data →](02-data.md)
