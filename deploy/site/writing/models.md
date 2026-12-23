# Eight versions of a support agent, and what real customers said

An 8-billion-parameter model on one RTX 4090 went from resolving 66% of support cases to 94% in five fine-tunes, then resolved only 38–48% of real customers' messages. Two more versions, trained on how real customers actually write, took that to 80%, and the live one, v8, resolves 77% while handing over the customers who need a person. The untuned model manages 11%.

[![Real customer complaints resolved, by version](real-customers.png)](real-customers.png)

## The setup

Mini-kit is a support agent for an online shop. It answers from the shop's help centre, looks orders up in a real database (Olist, about 100,000 Brazilian orders) with fixed read-only queries, checks screenshots and product photos, and hands a conversation to a person when it should. The model is Qwen3-VL-8B in FP8 on a single RTX 4090. A larger cloud model, Gemini 3.8 Flash, does the same job as the reference and as the teacher.

Every change is judged by an eval: a list of cases, each with checks the answer must pass. A case counts as **resolved** only if all its checks pass: the right tools, the right hand-off decision, an acceptable help-centre article cited, dates and amounts matching the database, nothing invented, forged screenshots caught. No model judges the answers; the checks are code.

## The ladder: v1 to v4

The base model resolved 66.5% of the first dev set out of the box. It knew the language but not the job: it skipped lookups, cited nothing, or answered what it should have handed over.

Each fine-tune is a LoRA (rank 16, about 0.5% of the weights) trained on conversations the cloud teacher played out with the same tools and prompt. Each version added one kind of example:

| Version | What it added | Resolved |
| --- | --- | --- |
| Base 8B | nothing | 66.5% |
| v1 | single-turn questions: look up, search, cite | 81.3% |
| v2 | a second round of teacher conversations | 83.9% |
| v3 | multi-turn conversations | 88.7% |
| v4 | hand-over templates: when and how to pass to a person | 91.9% |
| v4 + guard | the loop makes the hand-off when the model promises one but forgets the call | 93.9% |
| Gemini 3.8 Flash (cloud) | – | 92.6–93.9% |

On 4 December the local model sat level with the cloud model on that eval. Run-to-run noise was about 1.3 points.

## A result that was too good

On 8 and 9 December the scores climbed further, to 97.4%. That was the warning. The provider's activity log showed 951 cloud calls during a run of 894 model calls: after a deployment change the eval could not reach the 4090, and the gateway quietly fell back to the cloud model. The 97% was Gemini's.

Those numbers were withdrawn and corrected in public. Since then every result records which model answered each case, evals use a route with no fallback at all, and a run that touches the cloud prints a warning. The local model's real score on the grown dev set (306 cases) was 86.9%.

## A harder test: real customers

The dev set has a weakness no amount of care removes: the same person wrote the cases, the training templates and the prompt, and prompt fixes were made by reading its failures. It measures whether something broke, and it flatters.

So a second set was built and sealed: 295 real messages from Olist's 1- and 2-star reviews, in the customers' own words (translated where needed). Each order is replayed as it was on the day of the review, not as it ended. The expected outcome of each case (answer or hand off, which tools, which articles are acceptable) was labelled by the teacher, checked by a second model (94% agreement on a sample of 50), with the author deciding the three disputes. Nothing is tuned on it; only aggregate rates are read.

v4 resolved **38%** of it. An early suspicion was the answer key: each case first named one expected article, and many failures were "cited a different, equally good article". Widening the key to every acceptable article moved the score from 37.0% to only 38.3%. The real causes were elsewhere: on real complaints the agent often doesn't search the help centre at all, and it hands off in the wrong places (one in ten of its hand-offs was expected).

## v5 and v6: the dev set and real customers disagree

v5 added 485 conversations for the situations the dev set showed as weak: the order gate (a customer proves the order with a code and postcode), distressed customers, Portuguese questions, unanswerable requests. On the dev set it barely moved. It also broke photo routing completely (0%): one field, the image's kind, was missing from the training targets while the prompt asked for it, and the model learned to leave it out.

v6 fixed that field, added 120 product photos and 15 angry-but-answerable conversations, and trained in 54 minutes. All three were then measured the same way, as served side by side, on both sets:

| | Base 8B | v4 | v5 | v6 |
| --- | --- | --- | --- | --- |
| Dev set (306 cases) | 66.3% (61–71) | 82.0% (77–86) | 82.7% (78–87) | **90.5% (87–93)** |
| Real customers (295) | 11.2% (8–15) | 38.3% (33–44) | **47.5% (42–53)** | 36.3% (31–42) |
| Hand-off decision right, real customers | 95% | 84% | **89%** | 69% |
| Product photos recognised | yes | yes | **no** | yes |

First, the fine-tuning is real: on real customers the untuned model resolves 11%, mostly because it rarely looks anything up (it used the right tools in 23% of cases) and cites an acceptable article 18% of the time. Its high hand-off score only means it almost never hands off. The LoRAs multiply that by three to four.

Second, the two sets point in opposite directions among the fine-tunes. On the dev set v6 is clearly best. On real customers v5 is best by nine points, cites an acceptable article 70% of the time against 48%, and does best on damaged and wrong-item complaints, while v6 gives that gain back and hands off about twice as often as v4.

Which of v6's additions cost the gain, the photo examples, the label fix or the angry conversations, is not known yet. Each version is a single training run, so part of the difference may be run-to-run noise; the next step measures that with a second seed before blaming any one change. An earlier reading of these numbers blamed v5's distress examples; v5's own result on real customers rules that out.

The rule set before training was that a new version replaces the old one only if it wins on both sets, photos included. v5 can't, because it doesn't recognise photos, and v6 doesn't win on real customers, so v4 stays the default. All three are available to try, each labelled with these numbers.

## What the gap meant

Forty to fifty points between the two sets is not noise, even though fine-tuning lifted real-customer resolution from 11% to as much as 48%. Everything the model learned came from templates one person wrote and a teacher played out: about 1,100 examples. That is enough to teach tools, formats and a shop's policies. It is not enough to teach how real customers write: long, angry, half off-topic, mixing three problems in one message.

Two smaller findings matter too. How a model is served changes its score: v4 as a LoRA adapter on a newer vLLM scored 82.0% on the dev set, against 86.9% as a merged FP8 model on the old one, so every published number names its serving setup. And the hand-off guard, a safety net, fired eight times for v6 against twice for v4: the model learned to promise a colleague more often than to call one.

## Twenty points from the seed alone

Before changing the data again, one question had to be answered: how much of the difference between versions is the data, and how much is luck? v6's exact data was trained once more with a different random seed. On the dev set the two runs were indistinguishable (90.2% against 90.5%). On real customers the second run resolved **56.3%** against v6's 36.3%: twenty points from the seed alone, intervals apart.

That changed the method. A single training run can't rank two data recipes, and the dev set can't choose between seeds, because it doesn't see the difference. From v7 on, every recipe is trained with three seeds; the seed is chosen on a separate set of held-out real reviews (never trained on, and never the sealed set), and only the chosen seed is run on the sealed set once.

## v7: the customers' own words

v7 kept v5's behaviour and the photo fix, and changed one thing: the training questions. Instead of templates, they were real messages from Olist reviews, labelled by the teacher exactly like the sealed set, with every sealed order and customer excluded, duplicates removed and any message sharing half its four-word sequences with a sealed message dropped. The teacher then played each one out with the tools, and only conversations that passed every check were kept.

The three seeds resolved 86%, 83% and 76% of the held-out real reviews. The best one, run once on the sealed set, resolved **80.3%** (75–84%). Earlier fine-tunes ranged from 36% to 56% on the same set, seed experiments included. There was no loss on the dev set (91.2%). Templates had taught the tools and the policies; real messages taught the model to read a long, angry, three-problems-at-once complaint and still find the order and the policy.

It also showed the next weakness clearly. Of the 15 sealed cases that need a person, v7 handed over only **2**.

## v8: knowing when to stop

v8 is v7 plus real messages that look like they need a person (lawyers, consumer-protection complaints, fraud, double charges, "I want to talk to someone"), kept only where the teacher itself hands them over. The teacher ran only on the new questions; v7's conversations were reused as they were.

The seed rule changed too: a seed that hands over fewer than half of the held-out cases needing a person loses to any seed that hands over more, whatever its resolution rate. The chosen seed resolves **76.9%** (72–81%) of the sealed set and hands over **9 of the 15**, against v7's 2. Its dev score is 91.8%. The price is false alarms: v8 handed over 31 cases in all, so 22 of them didn't need a person (v7: 12 in all, 10 of them needlessly).

So v8 resolves three points fewer real complaints than v7, and it is the one that's live. A support agent that misses an angry customer who wants a person costs a shop more than three points of automation; the demo still offers v7 next to it, labelled with both numbers.

## Around the model

Some problems are cheaper to fix with a few lines of code than with another fine-tune. In the live system, small deterministic layers sit around the model:

- **The selected order is looked up first.** v8 sometimes rewrote an order's id when typing it into a tool call; the server now reads the order the customer picked and replaces a mangled id. On those cases resolution went from 11% to 89%.
- **Short answers by default.** A length layer rewrites the answer to about 40 words and refuses its own rewrite if it drops a citation, the order's status or what a photo shows, or adds a number (it then tries once more, told why, or keeps the full answer). It costs nothing in accuracy: on the same 306 dev cases, full answers resolve 91.8% and short ones, with all the layers here, 92.5%, a difference within run-to-run noise.
- **No repeats.** A sentence the agent already said earlier in the conversation is left out and replaced with a pointer to where it said it.
- **The customer's language.** An answer that comes back in English to a Portuguese, Spanish, German or Galician customer is translated, with the same checks.

## Trying it

All versions run at once on the same GPU: vLLM serves the base model with the fine-tunes as adapters, and the demo has a model picker like a chat app's. It offers v8 (the default), v7 and the untuned base model, each labelled with its real-customer score and hand-off count, and every answer says which model wrote it.

## Next

- **Bring your own shop.** The agent learns how to do support, not one shop's rules. The next test is a shop it has never seen: its own help centre and orders, measured on day one and after one hour of fine-tuning on its cases.
- **Train on outcomes, not imitation.** Simulated customers and a judge, then reinforcement learning on whether the case was resolved, the way large support-model teams train on real resolution outcomes.
- **Cheaper boxes.** The same evals on smaller and cheaper hardware: a 4-bit model, a distilled 3B model, a Mac, a CPU, a second-hand GPU, each with its score, speed and cost per thousand answers.
