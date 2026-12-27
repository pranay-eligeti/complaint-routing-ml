# Data card

**Source:** CFPB Consumer Complaint Database, narratives archive
(<https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/>).
The exact files, sizes and SHA-256 checksums are in [data/manifest.json](../data/manifest.json).
The data is not stored in this repository.

**Unit:** one complaint narrative, written by a consumer. **Label:** the product the complaint is
filed under, as recorded by the CFPB (11 classes).

**Period and size:** received 1 January to 11 August 2026. 121,394 narratives, 108,025 after removing
repeated texts.

| Split | Received | Rows |
|---|---|---|
| Train | 1 January to 30 April | 68,362 |
| Validation | May | 15,491 |
| Test | 1 June to 11 August | 24,172 |

**Cleaning:** rows without a narrative are dropped. Two texts count as the same when they differ only
in case, redacted spans, numbers, spacing or punctuation; the earliest copy is kept. The `XXXX` runs
that the publisher puts over personal details are removed before modelling.

**Things to know**

- Only complaints whose consumer agreed to publication have a narrative, so this is not a sample of
  all complaints.
- The product is picked when the complaint is filed and some are filed under the wrong one. Scores
  include that noise.
- Classes are uneven: the commonest is 28.7% of training rows, the rarest 1.0%.
- Narratives can still hold personal details that redaction missed. Do not republish them.
