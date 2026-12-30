# The decoder's first step

The reference engine **zero-pads the decoder input at position 0**. It builds the decoder
input by shifting the target embeddings right and zero-filling the vacated first slot, so at
the first step there is no previous token to embed — only the positional encoding.

fxtranslate instead seeded the first step with the EOS token and embedded it, the
begin-of-sequence convention other toolkits use. That is wrong for these models, and it was
wrong in a way that stayed hidden for a long time.

## Why it mattered so much

`Wemb[eos]` has 476 of its 512 entries non-zero. Scaled by `√512` its L2 norm is **30.5**,
against `PE(0)`'s **16.0**. The first decode step was therefore receiving a spurious vector
roughly **1.9× the magnitude of the only signal that says "this is the start of a
sentence."**

The reference trace confirms the intended behavior directly: the decoder's step-0 embedding
node is all 512 elements zero, and the step-0 positional-encoding node is exactly `PE(0)`.
The SSRU cell seeding was already correct — that start state is zeros too.

The symptom was systematic rather than random. Step-0 logits over the same shortlist
candidates:

```
reference    ▁Погода(18.79) ▁Сегодня(15.80) ▁По(13.83) ▁У(11.18) ▁На(11.06)
fxtranslate  ▁сегодня(15.22) ▁погода(11.78) ▁на(10.28)  ▁и(10.25)  ▁у(9.87)
```

The same words, in systematically the opposite case. The model picked the right word and the
wrong capitalization; once the first token differed, word order and agreement drifted
downstream, which is why affected sentences looked reordered or truncated rather than merely
lowercased.

## Impact of the fix

Greedy exact-match against the reference, shortlist off, over a 20-sentence corpus:

| pair | before | after |
|---|---:|---:|
| en→ru int8 | 0/20 | 18/20 |
| en→ru float32 | 0/20 | **20/20** |
| en→fr int8 | 15/20 | 19/20 |
| en→es int8 | 6/20 | 19/20 |

float32 reaching 20/20 is the clean confirmation: with seeding fixed, the engine reproduces
the reference exactly, and the few remaining int8 mismatches are legitimate near-tie
reshuffles from quantization — single-word synonym swaps that disappear at float32.

## Why three layers of verification all missed it

This is the durable lesson. Each existing gate had the same blind spot for different
reasons.

**Trace replay recomputes each node from its children in the trace.** The decoder's step-0
embedding and positional encoding are `const` leaf nodes, so they are passed through and
never recomputed. Replay reported 635 nodes recomputed and no divergence, with the bug fully
present.

**The numpy reference shared the same convention.** It seeded EOS too, so its agreement with
fxtranslate validated the ops and the weight layout but never the seeding. The ONNX and ggml
ports inherited the bug for exactly this reason — they were built against that reference.

**The end-to-end anchor test happened to be robust to the perturbation.** `Hello world.` →
`Bonjour le monde.` passed either way.

The general shape: a differential test is only as good as the independence of the two sides,
and a replay harness cannot check an input it treats as given. The bug lived precisely in
the gap all three shared.

What made it findable was ruling out the alternative. Adding float32 support eliminated
quantization as the cause in a single step, which left the driver loop as the only remaining
place to look. See `findings/float-models.md`.

A regression test now pins both the zero embedding and the resulting output; it fails on
both counts without the fix.
