# Exploratory analysis

CFPB consumer complaint narratives received January to 11 August 2026, after removing repeated
texts. Figures are computed on the training set unless the table says otherwise.

## Class balance by split

| Product | Train rows | Train | Validation | Test |
|---|---|---|---|---|
| Debt collection | 19649 | 28.7% | 26.9% | 24.3% |
| Checking or savings account | 12964 | 19.0% | 19.6% | 21.9% |
| Credit card | 12606 | 18.4% | 19.2% | 19.1% |
| Money transfer, virtual currency, or money service | 6208 | 9.1% | 9.2% | 8.7% |
| Mortgage | 4757 | 7.0% | 7.3% | 7.8% |
| Vehicle loan or lease | 3729 | 5.5% | 5.5% | 5.4% |
| Payday loan, title loan, personal loan, or advance loan | 2649 | 3.9% | 4.2% | 4.3% |
| Student loan | 2614 | 3.8% | 3.5% | 3.7% |
| Credit reporting or other personal consumer reports | 1588 | 2.3% | 2.2% | 2.6% |
| Prepaid card | 898 | 1.3% | 1.3% | 1.5% |
| Debt or credit management | 700 | 1.0% | 1.0% | 1.0% |

Commonest class: 28.7%; rarest: 1.0%. Scores are therefore reported as macro-F1, which weights every product equally.

## Does the mix change over time?

Chi-square test of product mix, train against test: p = 1.5e-47, Cramér's V = 0.052; population stability index 0.014.
With this many rows almost any difference is 'significant', so the effect size is what to read.

## Length in words by product (training set)

| Product | Median | 25th percentile | 75th percentile |
|---|---|---|---|
| Debt collection | 155 | 74 | 259 |
| Checking or savings account | 186 | 106 | 294 |
| Credit card | 206 | 119 | 315 |
| Money transfer, virtual currency, or money service | 183 | 106 | 285 |
| Mortgage | 241 | 149 | 371 |
| Vehicle loan or lease | 208 | 122 | 317 |
| Payday loan, title loan, personal loan, or advance loan | 179 | 100 | 283 |
| Student loan | 199 | 112 | 306 |
| Credit reporting or other personal consumer reports | 131 | 61 | 235 |
| Prepaid card | 153 | 81 | 239 |
| Debt or credit management | 143 | 56 | 262 |

Kruskal-Wallis H = 2,164, p < 1e-300, epsilon squared = 0.032.
Longer than 256 words: 31.6% of complaints, which matters for a model that reads a fixed number of tokens.

## Words that set each product apart

| Product | Terms |
|---|---|
| Debt collection | debt, collection, reporting, validation, credit, alleged, original, fair |
| Checking or savings account | bank, funds, transactions, check, deposit, checking, wells, money |
| Credit card | card, merchant, charge, credit, capital, charges, synchrony, billing |
| Money transfer, virtual currency, or money service | paypal, app, cash, funds, transaction, money, transfer, support |
| Mortgage | mortgage, loan, servicing, property, insurance, servicer, home, escrow |
| Vehicle loan or lease | vehicle, car, repossession, auto, loan, finance, title, dealership |
| Payday loan, title loan, personal loan, or advance loan | loan, affirm, solar, klarna, goodleap, financed, installment, financing |
| Student loan | loans, loan, student, repayment, forbearance, school, payments, discharge |
| Credit reporting or other personal consumer reports | report, fcra, inquiries, accounts, reporting, inquiry, section, experian |
| Prepaid card | card, gift, prepaid, cards, netspend, use, cash, money |
| Debt or credit management | program, settlement, enrolled, creditors, relief, fees, settlements, negotiated |
