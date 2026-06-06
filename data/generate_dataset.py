"""
Synthetic Contract Dataset Generator
Generates realistic legal contract snippets for 5 clause types.
"""

import pandas as pd
import random
import re

random.seed(42)

CLAUSE_TEMPLATES = {
    "Termination": [
        "Either party may terminate this Agreement upon {notice} written notice to the other party.",
        "This Agreement may be terminated by either party for any reason with {notice} prior written notice.",
        "The Company reserves the right to terminate this contract immediately upon {event}.",
        "Termination of this Agreement shall not relieve either party of obligations incurred prior to termination.",
        "In the event of material breach, the non-breaching party may terminate this Agreement after {days} days written notice.",
        "This contract shall automatically terminate upon the occurrence of {event} without further notice.",
        "Either party may terminate for convenience upon providing {notice} advance written notice to the other party.",
        "Termination shall become effective {days} days after receipt of termination notice.",
        "Upon termination, all licenses granted hereunder shall immediately cease and terminate.",
        "The Agreement may be terminated by mutual written consent of both parties at any time.",
        "Either party may terminate this Agreement without cause upon {notice} prior notice.",
        "Termination rights shall survive expiration or early termination of this Agreement.",
        "The right to terminate under this clause is in addition to any other rights available at law.",
        "Upon expiration or termination, each party shall promptly return all confidential materials.",
        "Either party may terminate this Agreement immediately upon written notice if the other party becomes insolvent.",
    ],
    "Payment": [
        "Payment shall be made within {days} days of receipt of invoice.",
        "The Client agrees to pay the Service Provider {amount} per month for the services rendered.",
        "All invoices are due and payable within {days} days of the invoice date.",
        "Late payments shall incur interest at a rate of {rate}% per month.",
        "The total contract value is {amount}, payable in {installments} equal installments.",
        "Payment must be made in full within {days} calendar days of delivery.",
        "Within {days} days, payment shall be made by electronic transfer to the designated account.",
        "The Service Provider shall issue invoices monthly, with payment due within {days} days.",
        "All fees are exclusive of applicable taxes, which shall be paid by the Client.",
        "Payments shall be made via wire transfer, check, or other mutually agreed payment method.",
        "The initial deposit of {amount} is due upon signing of this Agreement.",
        "Outstanding payments beyond {days} days may result in suspension of services.",
        "Pricing shall remain fixed for the first {months} months of the Agreement.",
        "The Client shall reimburse all pre-approved expenses within {days} days of submission.",
        "All amounts payable under this Agreement are non-refundable unless otherwise specified.",
    ],
    "Confidentiality": [
        "Each party agrees to maintain the confidentiality of the other party's proprietary information.",
        "The receiving party shall not disclose confidential information to any third party without prior written consent.",
        "All information shared under this Agreement shall be treated as strictly confidential.",
        "Confidential information shall be used solely for the purpose of performing obligations under this Agreement.",
        "The obligation of confidentiality shall survive termination of this Agreement for a period of {years} years.",
        "Neither party shall disclose trade secrets or proprietary business information to competitors.",
        "Employees with access to confidential information must sign individual non-disclosure agreements.",
        "The confidentiality obligations do not apply to information that is publicly available.",
        "Any breach of confidentiality shall entitle the disclosing party to seek injunctive relief.",
        "Confidential information shall be returned or destroyed upon termination of the Agreement.",
        "The receiving party must protect confidential information with at least the same degree of care used for its own.",
        "Disclosure of confidential information is permitted only on a need-to-know basis.",
        "This confidentiality clause shall remain binding notwithstanding expiration of the Agreement.",
        "No press release or public disclosure shall be made without mutual written consent of both parties.",
        "All confidential information shared shall be marked as such prior to disclosure.",
    ],
    "Liability": [
        "Neither party shall be liable for indirect, incidental, or consequential damages.",
        "The total liability of either party shall not exceed the total fees paid in the preceding {months} months.",
        "Each party shall indemnify and hold harmless the other from third-party claims arising from its breach.",
        "The Service Provider shall not be liable for any losses resulting from the Client's misuse of services.",
        "Liability for direct damages is limited to the amount paid by the Client under this Agreement.",
        "In no event shall either party be liable for loss of profits, data, or business opportunities.",
        "The limitations of liability set forth herein shall apply even if advised of the possibility of damages.",
        "Nothing in this Agreement limits liability for fraud, willful misconduct, or gross negligence.",
        "Each party's liability to the other is subject to the caps set forth in Schedule A.",
        "The Client assumes all responsibility and liability for use of the delivered services.",
        "Liability under this Agreement shall be proportional to each party's contribution to the breach.",
        "No claim may be brought more than {years} year(s) after the cause of action arose.",
        "The Service Provider's liability for data breach is limited to reasonable remediation costs.",
        "Force majeure events shall excuse performance and limit liability during the event.",
        "Each party waives any right to claim punitive or exemplary damages against the other.",
    ],
    "NonCompete": [
        "The Employee agrees not to compete with the Company for a period of {years} years after termination.",
        "During the term and for {months} months thereafter, the Contractor shall not solicit the Company's clients.",
        "The non-compete restriction applies within a {radius} mile radius of the Company's primary office.",
        "The Employee shall not engage in any business that directly competes with the Company's products or services.",
        "Non-solicitation provisions prevent the Employee from hiring former colleagues for {years} year(s).",
        "The Contractor agrees not to provide services to competitors listed in Exhibit B during the term.",
        "Violation of the non-compete clause entitles the Company to injunctive relief without bond.",
        "The non-compete obligation is limited to the geographic markets where the Company currently operates.",
        "This non-compete clause is enforceable only to the extent permitted by applicable law.",
        "The restricted period shall be tolled during any period the Employee is in breach of this clause.",
        "The Employee acknowledges that the non-compete restriction is reasonable and necessary to protect the Company.",
        "Any goodwill developed during employment shall remain exclusively with the Company post-termination.",
        "The Contractor shall not develop substantially similar products for competitors during the restricted period.",
        "Moonlighting or side work for competing entities is prohibited throughout the employment term.",
        "The scope of non-compete activities is defined in the attached Schedule of Restricted Activities.",
    ],
}

FILLERS = {
    "notice": ["30 days'", "60 days'", "90 days'", "15 days'", "45 days'"],
    "days": ["15", "30", "45", "60", "90", "7", "14"],
    "amount": ["$5,000", "$10,000", "$50,000", "$100,000", "$25,000"],
    "rate": ["1.5", "2", "1", "2.5"],
    "installments": ["3", "4", "6", "12", "2"],
    "months": ["6", "12", "24", "3"],
    "years": ["1", "2", "3", "5"],
    "radius": ["50", "100", "25", "75"],
    "event": ["insolvency", "bankruptcy", "a material breach", "force majeure"],
}


def fill_template(template: str) -> str:
    """Fill template placeholders with random values."""
    pattern = re.compile(r"\{(\w+)\}")
    matches = pattern.findall(template)
    for key in matches:
        if key in FILLERS:
            template = template.replace(f"{{{key}}}", random.choice(FILLERS[key]), 1)
    return template


def generate_dataset(n_per_class: int = 200) -> pd.DataFrame:
    """Generate synthetic contract dataset."""
    records = []
    label_map = {label: idx for idx, label in enumerate(CLAUSE_TEMPLATES)}

    for clause_type, templates in CLAUSE_TEMPLATES.items():
        for i in range(n_per_class):
            base = random.choice(templates)
            text = fill_template(base)

            # Add slight variations
            if random.random() > 0.5:
                prefix = random.choice([
                    "Section 12.1: ", "Article 5: ", "Clause 7: ",
                    "Pursuant to this Agreement, ", "As agreed by both parties, ",
                    "The parties hereby agree that ", ""
                ])
                text = prefix + text

            records.append({
                "text": text,
                "clause_type": clause_type,
                "label": label_map[clause_type],
                "word_count": len(text.split())
            })

    df = pd.DataFrame(records).sample(frac=1, random_state=42).reset_index(drop=True)
    return df


if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)
    df = generate_dataset(n_per_class=200)
    df.to_csv("data/contracts_dataset.csv", index=False)
    print(f"Dataset generated: {len(df)} records")
    print(df["clause_type"].value_counts())
    print(df.head())
