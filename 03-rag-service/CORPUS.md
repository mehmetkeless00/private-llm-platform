# RAG corpus: candidate documents

38 public real-estate documents, all in English, PDF or HTML. Nothing has been downloaded
yet. Links, status and terms were checked on 2026-12-03.

## How to read the table

- **Pages:** a plain number was stated by the publisher or its search-indexed text.
  `~` is an estimate (HTML: about 400 words per page, including some menu text; PDF: a rough
  guess, not opened). Replace estimates with real counts after download.
- **Terms:** codes are explained under [Licenses](#licenses-and-terms).
- **Link check:** `OK` = the URL answered HTTP 200 with the expected file type to a request
  that did not save the file. `Browser` = found through web search, but the site refused the
  automated check (403/404), so open it by hand before relying on it.

## Documents

### England (11)

| # | Title | URL | Type | Lang | Pages | Terms | Link check | Why it is useful for QA |
|---|---|---|---|---|---|---|---|---|
| 1 | Guide to the Renters' Rights Act | [link](https://www.gov.uk/government/publications/guide-to-the-renters-rights-act/guide-to-the-renters-rights-act) | HTML, guide | EN | ~30 | OGL | OK | Main explanation of the current English rental law; long, so it tests retrieval inside one document |
| 2 | Renters' Rights Act overview for tenants | [link](https://www.gov.uk/guidance/renters-rights-act-overview-for-tenants) | HTML, renter guide | EN | ~4 | OGL | OK | Short, direct answers on tenant rights; overlaps with #1 and #3 |
| 3 | Renters' Rights Act: an overview for landlords | [link](https://www.gov.uk/guidance/renters-rights-act-an-overview-for-landlords) | HTML, landlord guide | EN | ~4 | OGL | OK | Same law from the landlord's side; tests whether the right audience is retrieved |
| 4 | The Renters' Rights Act Information Sheet 2026 | [link](https://assets.publishing.service.gov.uk/media/69bc04b8f7b1c24d8e23ce60/The_Renters__Rights_Act_Information_Sheet_2026.pdf) | PDF, renter notice | EN | 4 | OGL | OK | Small official summary; easy to verify gold answers by hand |
| 5 | Written information that must be given to tenants: landlord guidance | [link](https://assets.publishing.service.gov.uk/media/699d8cbec497bac082bc7562/Written_information_that_must_be_given_to_tenants-_landlord_guidance.pdf) | PDF, compliance guide | EN | ~10 | OGL | OK | "What must be in the agreement?" list questions |
| 6 | Tenant Fees Act 2019: guidance for tenants | [link](https://www.gov.uk/guidance/tenant-fees-act-2019-guidance-for-tenants) | HTML, consumer protection | EN | ~7 | OGL | OK | Exact caps and deadlines (deposit, holding deposit, fees) |
| 7 | Smoke and carbon monoxide alarm regulations: Q&A booklet | [link](https://www.gov.uk/government/publications/smoke-and-carbon-monoxide-alarms-explanatory-booklet-for-landlords/the-smoke-and-carbon-monoxide-alarm-england-regulations-2015-qa-booklet-for-the-private-rented-sector-landlords-and-tenants) | HTML, regulation guide | EN | ~9 | OGL | OK | Already question/answer shaped; helps write evaluation questions |
| 8 | How to buy a home | [link](https://assets.publishing.service.gov.uk/media/5d72293340f0b60926ca4cfc/6.5492_-_MHCLG_-_How_to_Buy_Guide_WEB.PDF) | PDF, buyer guide | EN | 20 | OGL | OK | Step-by-step buying process (2019 edition, still listed) |
| 9 | How to sell a home | [link](https://assets.publishing.service.gov.uk/media/5d72296740f0b6094e69564c/6.5492_-_MHCLG_-_How_to_Sell_Guide_WEB.PDF) | PDF, seller guide | EN | 20 | OGL | OK | Looks like #8 but for sellers; hard negative for retrieval (2019 edition) |
| 10 | How to lease | [link](https://www.gov.uk/government/publications/how-to-lease/how-to-lease) | HTML, leaseholder guide | EN | ~13 | OGL | OK | Leasehold vocabulary: service charge, ground rent (2022 edition; check against newer leasehold law) |
| 11 | Your Right to Buy Your Home: a guide | [link](https://assets.publishing.service.gov.uk/media/69d63d89430550b6c6f22820/Your_Right_to_Buy_Your_Home_A_Guide.pdf) | PDF, buyer guide | EN | ~35 | OGL | OK | Eligibility and discount questions with conditions |

### Scotland (1)

| # | Title | URL | Type | Lang | Pages | Terms | Link check | Why it is useful for QA |
|---|---|---|---|---|---|---|---|---|
| 12 | Private residential tenancy model agreement: easy read notes (October 2026) | [link](https://www.gov.scot/publications/private-residential-tenancy-model-agreement-easy-read-notes/documents/) (landing page with the PDF) | PDF, contract notes | EN | 52 | OGL | OK | Explains a model lease clause by clause in plain language |

### United States (15)

| # | Title | URL | Type | Lang | Pages | Terms | Link check | Why it is useful for QA |
|---|---|---|---|---|---|---|---|---|
| 13 | CFPB: Your home loan toolkit (2026-08) | [link](https://files.consumerfinance.gov/f/documents/cfpb_your-home-loan-toolkit_print_2026-08.pdf) | PDF, buyer guide | EN | ~28 | US-PD* | Browser | Mortgage basics, Loan Estimate, closing |
| 14 | CFPB: Consumer handbook on adjustable-rate mortgages (2026) | [link](https://files.consumerfinance.gov/f/documents/cfpb_charm-booklet-web.pdf_202610.pdf) | PDF, buyer guide | EN | ~18 | US-PD* | Browser | Terms and numeric examples (caps, index, margin) |
| 15 | CFPB: What you should know about HELOCs (2026) | [link](https://files.consumerfinance.gov/f/documents/cfpb_heloc-booklet-web.pdf_202610.pdf) | PDF, owner guide | EN | ~14 | US-PD* | Browser | Comparison questions (HELOC vs other loans) |
| 16 | CFPB: Your mortgage closing checklist | [link](https://files.consumerfinance.gov/f/documents/cfpb_buying-a-house_mortgage-closing_checklist.pdf) | PDF, checklist | EN | ~4 | US-PD* | Browser | Checklist layout; tests parsing of lists |
| 17 | HUD-52641: Housing Assistance Payments contract, Section 8 | [link](https://www.hud.gov/sites/dfiles/OCHCO/documents/52641ENG.pdf) | PDF, contract template | EN | ~12 | US-PD* | Browser | Real contract language with numbered sections |
| 18 | HUD: Resident Rights & Responsibilities | [link](https://www.hud.gov/sites/dfiles/Housing/documents/resident_rights_brochure_8.pdf) | PDF, renter guide | EN | ~4 | US-PD* | Browser | Short rights list, e.g. notice before entry |
| 19 | HUD Handbook 4350.3, chapter 6: Lease requirements | [link](https://www.hud.gov/sites/documents/43503c6hsgh.pdf) | PDF, regulation handbook | EN | ~45 | US-PD* | Browser | Dense rules; difficult multi-condition questions (2013 edition) |
| 20 | EPA: Protect Your Family From Lead in Your Home (2026) | [link](https://www.epa.gov/system/files/documents/2026-02/protectyourfamily_pamphlet_2026_3.pdf) | PDF, safety disclosure | EN | ~20 | EPA-NC | OK | Pre-1978 housing disclosure and thresholds |
| 21 | EPA: Home Buyer's and Seller's Guide to Radon (2024) | [link](https://www.epa.gov/system/files/documents/2024-11/2024-buying-a-new-home-how-to-protect-your-family-from-radon_0.pdf) | PDF, buyer guide | EN | ~39 (2018 edition: 39) | EPA-NC | OK | Numeric action levels and test steps |
| 22 | EPA: A Brief Guide to Mold, Moisture and Your Home | [link](https://www.epa.gov/sites/default/files/2016-10/documents/moldguide12.pdf) | PDF, home guide | EN | 20 | EPA-NC | OK | Practical facts (humidity range, drying time) |
| 23 | 24 CFR Part 100: Fair Housing Act discriminatory conduct (2025) | [link](https://www.govinfo.gov/content/pkg/CFR-2025-title24-vol1/pdf/CFR-2025-title24-vol1-part100.pdf) | PDF, regulation | EN | ~30 | US-PD | OK | Legal text with exact section numbers to cite; two-column layout |
| 24 | 12 CFR 1026.43: ability-to-repay rule (2025) | [link](https://www.govinfo.gov/content/pkg/CFR-2025-title12-vol9/pdf/CFR-2025-title12-vol9-sec1026-43.pdf) | PDF, regulation | EN | ~15 | US-PD | OK | Nested legal conditions; hard chunking case |
| 25 | FTC: Rental Listing Scams | [link](https://consumer.ftc.gov/articles/rental-listing-scams) | HTML, consumer protection | EN | ~3 | US-PD | Browser | Short consumer answers; clear scam signs |
| 26 | FTC: Mortgage Relief Scams | [link](https://consumer.ftc.gov/articles/mortgage-relief-scams) | HTML, consumer protection | EN | ~3 | US-PD | Browser | Similar wording to #25; hard negative |
| 27 | FTC: Tenant Background Checks and Your Rights | [link](https://consumer.ftc.gov/articles/tenant-background-checks-and-your-rights) | HTML, consumer protection | EN | ~4 | US-PD | Browser | Time limits (60 days, 30 days, 7 years) |

### Australia (6)

| # | Title | URL | Type | Lang | Pages | Terms | Link check | Why it is useful for QA |
|---|---|---|---|---|---|---|---|---|
| 28 | NSW residential tenancy agreement (September 2026) | [link](https://www.nsw.gov.au/sites/default/files/noindex/2025-06/residential-tenancy-agreement-form.pdf) | PDF, lease template | EN | 20 | CC BY 4.0 | OK | Full lease with numbered clauses |
| 29 | Queensland Form 18a: general tenancy agreement | [link](https://www.rta.qld.gov.au/sites/default/files/2021-06/Form-18a-General-tenancy-agreement.pdf) | PDF, lease template | EN | 12 | CC BY 3.0 AU | OK | Second lease; "compare clauses" questions with #28 |
| 30 | Queensland Form 17a: pocket guide for tenants | [link](https://www.rta.qld.gov.au/sites/default/files/2021-09/Form-17a-Pocket-guide-for-tenants-houses-and-units.pdf) | PDF, renter guide | EN | ~20 | CC BY 3.0 AU | OK | Plain-language partner of #29; multi-document questions |
| 31 | Managing general tenancies in Queensland | [link](https://www.rta.qld.gov.au/sites/default/files/media/Publications/Publications%20for%20managers/RTA_Managing%20general%20tenancies%20in%20Queensland.pdf) | PDF, landlord guide | EN | 21 | CC BY 3.0 AU | OK | Property manager view (check edition date) |
| 32 | Queensland fact sheet: general tenancy agreements | [link](https://www.rta.qld.gov.au/sites/default/files/2021-08/Fact-sheet-general-tenancy-agreements.pdf) | PDF, fact sheet | EN | 3 | CC BY 3.0 AU | OK | Small and simple; good first ingestion test (check edition date) |
| 33 | Victoria Renters Guide | [link](https://www.consumer.vic.gov.au/library/publications/housing-and-accommodation/renting/renters-guide.pdf) | PDF, renter guide | EN | ~30 | CC BY 3.0 AU | OK | Broad coverage: bonds, repairs, notices |

### New Zealand (5)

| # | Title | URL | Type | Lang | Pages | Terms | Link check | Why it is useful for QA |
|---|---|---|---|---|---|---|---|---|
| 34 | Residential tenancy agreement | [link](https://www.tenancy.govt.nz/assets/forms-templates/residential-tenancy-agreement.pdf) | PDF, lease template | EN | ~20 | NZ-NC | OK | Lease template with required statements |
| 35 | Flat/house-sharing agreement | [link](https://www.tenancy.govt.nz/assets/forms-templates/Flat-house-sharing-agreement.pdf) | PDF, contract template | EN | ~3 | NZ-NC | OK | Different contract type; tests not mixing it with #34 |
| 36 | Boarding house tenancy agreement | [link](https://www.tenancy.govt.nz/assets/forms-templates/boarding-house-tenancy-agreement.pdf) | PDF, lease template | EN | ~20 | NZ-NC | OK | Near-duplicate of #34; hard negative |
| 37 | Your guide to good renting | [link](https://www.tenancy.govt.nz/assets/forms-templates/guide-to-good-renting-11622.pdf) | PDF, renter/landlord guide | EN | ~30 | NZ-Crown | OK | Covers the whole tenancy life cycle (check edition date) |
| 38 | Healthy homes standards compliance statement | [link](https://www.tenancy.govt.nz/assets/Uploads/hhs-compliance-statement-8113.pdf) | PDF, compliance form | EN | ~10 | NZ-NC | OK | Heating, insulation and ventilation requirements; form layout |

## Licenses and terms

| Code | Meaning | Evidence |
|---|---|---|
| OGL | Open Government Licence v3.0: reuse with attribution | Site notice read on GOV.UK and gov.scot; GOV.UK PDFs not opened, so check inside each |
| US-PD | US federal government work, generally not under US copyright (17 U.S.C. § 105) | FTC policy seen in search results; govinfo: general rule only |
| US-PD* | Expected to be US-PD, but the agency's own reuse terms were **not verified** | CFPB and HUD refused the automated check |
| EPA-NC | May be freely distributed and used for non-commercial, scientific and educational purposes; individual documents may differ | EPA disclaimer page read |
| CC BY 4.0 | Reuse with attribution, logos and third-party content excluded | NSW copyright page read |
| CC BY 3.0 AU | Reuse with attribution, logos and third-party content excluded | RTA copyright page read; Victoria: notice in the guide, seen in search results (its website states CC BY 4.0) |
| NZ-NC | Crown copyright: personal or non-commercial use, with source credit and disclaimers kept; logos and images excluded | Tenancy Services copyright page read |
| NZ-Crown | May be reproduced free of charge, third-party material excluded | Notice in the guide, seen in search results |

Terms here are a practical check, not legal advice. Before each download, read the notice
inside the document, and skip any file that says something stricter. Do not commit the files
to the public repository; keep this list and a download script instead.
NZ-NC and EPA-NC documents must be dropped if the project ever becomes commercial.

## Deliberately excluded

- **Model agreement for a shorthold assured tenancy (England):** its GOV.UK page now returns
  HTTP 410 (removed).
- **How to rent / How to let (England):** marked "[Withdrawn]" on GOV.UK.
- **Renters' Rights Act 2025 full text and 12 CFR Part 1024:** very long; they would dominate
  the index. Possible later stress test.
- **Word-only templates** (Scotland model agreement, HUD 90105-A, Victoria Form 1): not
  PDF or HTML.
- **eCFR pages:** the site blocks automated access; govinfo PDFs are used instead.

## Known limits

- Laws differ by country and change. Store `jurisdiction`, `doc_type`, `publisher`,
  `edition_date` and `license` as metadata for every chunk.
- Evaluation questions must name the jurisdiction, because the correct answer depends on it.
- 10 of 38 links are `Browser`; without them the corpus is still 28 documents.
