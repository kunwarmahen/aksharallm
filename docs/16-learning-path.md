# 16. The learning path: the repo as a course

Everything needed to teach this project already existed. `docs/00–14` explain the why, the
skill playbooks explain the how, seven hundred tests say what is true, the Playground runs a
real checkpoint and the Code tab explains any line back to you with a local model.

What was missing was **ordering, and something to do.**

A learning path that is only a reading order would add nothing — the docs are already
numbered. So every lesson here is a **triple**:

```mermaid
flowchart LR
  D["read<br/>docs/NN"] --> C["open the file<br/>in the Code tab"]
  C --> E["break it<br/>(the exercise)"]
  E --> V["run the check<br/>red"]
  V --> F["put it back<br/>green"]
  F --> P["lesson complete"]
```

The third step is the point. Reading that a causal mask stops a model seeing the future is
not the same as deleting `is_causal=True`, watching `test_causality` fail, and seeing which
assertion catches it.

---

## Red, then green — or it does not count

A lesson completes only after its check has been seen **failing and then passing**.

Not "the test passes". The test passes on a clean checkout, so that rule would complete the
entire path for somebody who never opened a file. **The exercise is breaking the code**, and
requiring the red run is the only evidence this design can actually collect that it happened.

```
run 1: green   ->  attempted        "you have not broken it yet — that is the exercise"
run 2: RED     ->  the exercise happened
run 3: green   ->  complete         "you broke it and put it back"
```

It fails in the safe direction: someone who did the work and reverted before pressing the
button simply presses it once more. And red is deliberately *not* styled as an error — it is
the middle of the exercise, and the panel says so.

## The forty-two lessons

Filename order is the curriculum; the prereq graph is the constraint.

| | lesson | what it teaches | the exercise |
|---|---|---|---|
| 1 | **data** | tokens on disk, and `x`/`y` one position apart | break the shift |
| 2 | **tokenizer** | BPE, and why the tokenizer fixes the embedding index forever | break the round trip |
| 3 | **attention** | queries, keys, values, and the causal mask | let the model see the future |
| 4 | **kv-cache** | why generation is linear, not quadratic | the real `is_causal` decode bug |
| 5 | **training-loop** | forward/backward, accumulation, LR warmup | remove the warmup |
| 6 | **stop-resume** | the STOP file contract | make an ambiguous stop not stop |
| 7 | **sampling** | temperature, top-k, top-p, and why repetition penalty is off | move the nucleus boundary |
| 8 | **sft-mask** | assistant-only loss | train on the question too |
| 9 | **quantization** | group scales, and a zero-point that must exist | fit the raw range |
| 10 | **lora** | why `B` starts at exactly zero | make it random |
| 11 | **eval** | scoring by log-likelihood, chance lines, error bars | tokenize the continuation with the context |
| 12 | **synthetic-data** | generating data, and checking it twice | accept a vacuous test |
| 13 | **moe** | routers, collapse, and upcycling as an identity | break identity-at-init |
| 14 | **flash-attention** | the online softmax, and why the routing decision matters more than the kernel | take the `usable()` guard off |
| 15 | **long-context** | position is an *angle*; RoPE scaling is training-free | turn NTK back into linear |
| 16 | **speculative** | guessing ahead, and the acceptance rule that keeps it exact | accept every draft token |
| 17 | **serving** | paged KV blocks and continuous batching | write the keys one slot along |
| 18 | **interp** | the logit lens, patching, and pinning a picture to an identity | drop RoPE from the recomputed map |
| 19 | **diffusion** | the other paradigm: fill in blanks, unmask by confidence | drop the `1/t` weight |
| 20 | **codec** | sound into integers, and the gradient that does not exist | reverse the straight-through lie |
| 21 | **delay-pattern** | eight integers per position, and the diagonal shift that keeps them honest | reverse which codebook leads |
| 22 | **distillation** | a student taught by the teacher's whole distribution, and the `T²` that keeps a temperature honest | take out the `T²` |
| 23 | **muon** | an optimizer that treats a weight matrix as a matrix, and the factor that lets it share AdamW's `lr` | take the scale away |
| 24 | **speaker** | a voice-identity score, and the equal error rate it is judged by | compute the EER backwards |
| 25 | **linear-attention** | a memory of fixed size instead of a KV cache, and what generation must carry between tokens | forget the convolution's tail |
| 26 | **world-model** | a model that predicts game frames, and a test a model can pass by watching the player | let the agent peek |
| 27 | **tool-use** | a call run in the middle of a completion, and the tokens never trained on | train on the tool's answer |
| 28 | **recall** | a task that is all lookup, and the off-by-one that would score it wrong | read from the wrong position |
| 29 | **pictures** | a picture as integers, and a judge that must be calibrated in both directions before it can judge | make the judge lenient |
| 30 | **guidance** | drawing from a sentence, and the one line of classifier-free guidance that makes it obey | swap the halves |
| 31 | **flow-matching** | drawing by moving noise to a picture along a straight line, and the subtraction that decides which way | reverse the direction |
| 32 | **latent** | the same flow in the image tokenizer's smaller space, and the normalising that has to be undone | forget to map it back |
| 33 | **held-out-phrasing** | a caption read by a frozen language model, and a held-out test that training must never see | let the held-out phrasings leak |
| 34 | **contrastive** | our own contrastive picture-caption model, a learned judge checked against the exact one | give its loss CLIP's diagonal, so pictures of the same fact count as mismatches |
| 35 | **padding** | COCO's 590,000 captions read in batches by a frozen causal model, and the side the padding goes on | pad at the front |
| 36 | **adversary** | sharper photos: a patch discriminator beside the autoencoder's pixel loss, and the sign that decides which way the decoder learns | drop the minus from the decoder's adversarial loss |
| 37 | **motion** | moving pictures: eight frames drawn at once, judged frame by frame plus the motion of the shapes' centre | read "up" the way a graph draws it, not the way a picture stores it |
| 38 | **physics** | bouncing shapes: six frames predicted from two, every shape held to where the simulator put it | let the judge only look, and a model that slides through the walls passes |
| 39 | **collisions** | shapes that bounce off each other too: an elastic swap found by sub-steps | drop the approach test, and a pair that has just collided swaps back and sticks |
| 40 | **bias-or-noise** | several draws per clip: is a miss the sampler's noise or the model's belief? | take the consensus from draw 0, and draws scattered around the answer fail like one draw |
| 41 | **state-head** | a head regressing each shape's centre and velocity beside the picture, scored under the best shape-to-slot assignment | pick the assignment frame by frame, and slots that swap shapes at a collision look right |
| 42 | **find-then-carry** | a per-patch reader finds each shape in the given frames (no two neighbouring patches), then a learned pairwise dynamics carries them forward | let the reader take neighbouring patches, and one shape is read twice while another goes missing |

Most of the exercises are **real bugs from this repo** — they are in `PLAN.md`'s "Bugs found
and fixed" list. `is_causal` during single-token decode masks away the entire KV cache: the
model trains perfectly and generates garbage. Nobody would invent that.

## The rot problem, and the two rules that solve it

A lesson is a second description of the code, and second descriptions drift. A stale lesson
is worse than stale prose: it sends someone to break a line that has moved, and they conclude
they have misunderstood.

1. **Lessons reference files, never line numbers.** A renamed file fails loudly; line 47
   silently becomes something else. There is a test that greps the lesson bodies for "line
   N" and fails.
2. **Every `verify` is a real pytest node id**, and `tests/test_lessons.py` collects every
   one of them. Rename a test out from under a lesson and the *suite* goes red — which is the
   earliest anyone could find out.

Plus `validate()`, which checks that every referenced doc and file exists, ids are unique,
prereqs resolve, and the graph has no cycle. The Learn tab shows its output at the top of
the list, because a drifted lesson is the one failure that tab must never hide.

---

## What writing the lessons found

Both worth recording, because they are the argument for this whole approach.

**Two of the first thirteen exercises did not work.** Every lesson promises a red check, so
every break was actually performed against the suite. Eleven went red. Two did not:

* **eval** — the existing test asserts the right property, but against a `FakeTokenizer` that
  is one byte per token. It has no merges, so both the correct and the buggy implementation
  look identical to it. A test that cannot fail is not a test. The fix was a new one that
  trains a real BPE tokenizer, picks a pair that provably merges across the boundary, and
  asserts *that* first.
* **quantization** — removing the "stretch the range to include zero" adjustment broke
  **nothing at all**. That invariant had a paragraph of comment explaining why it was
  load-bearing and not one test holding it in place. Now it has
  `test_the_zero_point_is_always_a_representable_code`.

Trying to break your own code on purpose is a better audit than reading it. The learning path
found two holes in a suite of seven hundred tests before a single reader used it.

## Using it

```bash
python -m aksharallm.learn                  # where you are, what is open next
python -m aksharallm.learn show kv-cache    # read one
python -m aksharallm.learn check kv-cache   # run its check, record the result
python -m aksharallm.learn validate         # would any lesson lie to a reader?
python -m aksharallm.learn reset [id]       # do one properly again
```

…or the portal's **Learn** tab, which is a view over exactly those functions and writes the
same `learning/progress.json`, so the terminal and the browser never disagree about what you
have done.

The tab opens on the first unfinished unlocked lesson rather than a list of forty-two, locked
lessons say what is missing rather than being merely greyed out, and three buttons hand off to
the rest of the portal: **read the doc** (Docs tab), **open the file** (Code tab, where a
local model will explain the lines before you break them), and **try it** (Playground, on the
probe the lesson is about).

## The code, in reading order

| # | file | what to look for |
|---|---|---|
| 1 | [`docs/lessons/01-data.md`](lessons/01-data.md) | one lesson, and the shape of all forty-two: frontmatter (`doc`, `files`, `verify`, `prereqs`, `minutes`), explanation, exercise. The `files:` list is this chapter's version of every other chapter's reading order |
| 2 | [`learn/lessons.py`](../aksharallm/learn/lessons.py) | `Lesson`, the frontmatter parser, the prereq graph, and `validate()` — every referenced doc and file exists, ids unique, no cycle |
| 3 | [`learn/progress.py`](../aksharallm/learn/progress.py) | `learning/progress.json`, and the red-then-green state machine: a lesson completes only after its check has been seen failing *and* then passing |
| 4 | [`learn/check.py`](../aksharallm/learn/check.py) | running one pytest node id and turning its output into something worth reading |
| 5 | [`learn/__main__.py`](../aksharallm/learn/__main__.py) | the terminal front end — `show`, `check`, `validate`, `reset` |
| 6 | [`portal/learn.py`](../aksharallm/portal/learn.py) | the tab's server side. Thin, because a check is inline rather than a job — the only panel in the portal that does not shell out |
| 7 | [`tests/test_lessons.py`](../tests/test_lessons.py) | the drift detector: every `verify` is collected as a real node, and lesson bodies are grepped for "line N" |
