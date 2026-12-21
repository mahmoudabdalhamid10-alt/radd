# Radd (ردّ) — an Egyptian-Arabic reply desk that runs on the shop's own device

Small Egyptian shops live in their DMs. The same twelve questions arrive all day — *where is my
order*, *it arrived broken*, *can I pay cash*, *do you have a coupon* — and every answer has to be
typed by hand, in Egyptian Arabic, with the shop's own delivery and return policy in it.

Cloud AI reply tools do not fit that shop. They need a card in dollars, a monthly subscription and a
stable connection, and they send the shop's customer conversations to a server abroad.

**Radd drafts the reply inside the browser.** No server, no API key, no network request after the page
loads. The model is 90 KB of weights, and every prediction happens in the tab.

Live demo: https://mahmoudabdalhamid10-alt.github.io/radd/

## What it does

1. The seller picks their business type (10 verticals: clothes, electronics, pharmacy, furniture,
   online courses, restaurant, supermarket, mobiles, car parts, tutoring centre), types or keeps the
   policy sentence, and sets the order number.
2. They paste the customer's message.
3. Radd returns:
   - the **message type** (12 intents) with a confidence score and the runner-up types,
   - a **reply in Egyptian Arabic** built from a reply template + the shop's own policy + order number
     and customer name,
   - a **handoff decision**: if the model is not confident, or the thread involves money or a decision
     (refund, damaged item, warranty, payment), the app tells the seller a human should check it
     before sending,
   - a **reason panel**: the words that pushed the decision, so the seller can sanity-check a 90 KB
     model in two seconds.

## How it works

| Stage | What it is |
| --- | --- |
| Normalisation | NFKC, tatweel and diacritics stripped, alef/ya/ta-marbuta unified, Arabic-Indic digits mapped, Latin lowercased |
| Features | word unigrams, word bigrams, character trigrams of every padded word — 693 features kept (df ≥ 2) |
| Classifier | multinomial logistic regression, balanced class weights, C = 2, trained with 3× noise augmentation (elongation, dropped letters, politeness prefixes, emoji, `plz`) |
| Reply | 3 hand-written Egyptian-Arabic templates per intent from a reply library, `{name}` / `{order}` / `{fact}` slots filled from the shop profile |
| Gate | confidence < 0.45 or a money intent → "a human should look at this" |

`train.py` builds `model.json` from `dm_corpus.json`; `build.py` inlines `app.js` and `model.json` into a
single self-contained `index.html`. Nothing else is needed to run it.

## Results

Trained on 144 hand-written customer messages (12 per intent). 48 more messages — every fourth one,
never seen in training — are the test set, and the demo can re-run that test live in the browser.

| Metric | Value |
| --- | --- |
| 5-fold cross-validation accuracy (144 messages) | 0.868 |
| Held-out accuracy (48 messages) | 0.750 |
| Held-out macro-F1 | 0.748 |
| Classes | 12 |
| Features | 693 |
| Model size | ~90 KB JSON |

Per intent on the held-out set: bulk order, payment problem and warranty 1.00; cancel, cash-on-delivery,
late delivery, refund 0.75; damaged item, discount, order status, wrong item 0.50; exchange 1.00.
The confusion is where it should be — order status vs late delivery, wrong item vs exchange, damaged
item vs warranty — which is exactly why the app escalates those to a human instead of guessing.

## Honest limits

- The corpus is **hand-written by the author** (192 Egyptian-Arabic messages), not scraped real chats.
  It is small and it shows: three intents sit at 0.50 on held-out data.
- The model is a **linear classifier, not an LLM**. That is the point — it runs on any phone with a
  browser, at zero cost, offline — but it cannot write a reply to something it has never seen. The reply
  text comes from the shop's own template library, and the seller edits before sending.
- Reply templates and the per-vertical policy facts come from an earlier dataset the author built for a
  different competition (Masri Desk). The classifier, the corpus, the app and the composer are new work
  done during ForgeHacks.
- Ten verticals and twelve intents cover a lot of Egyptian shop DMs, not all of them.

## Run it

```bash
open index.html          # that is the whole app; no build step, no server
python3 train.py         # rebuild model.json from dm_corpus.json (needs numpy + scikit-learn)
python3 build.py         # re-inline app.js + model.json into dist/index.html
```

## Built with

Code written with an AI assistant (Claude) under the author's direction, which ForgeHacks allows;
the dataset, the intent set, the reply templates and the product decisions are the author's.
MIT licensed.
