


# app/agents/nodes/schemas.py

# ─────────────────────────────────────────────────────────────────
# EXTRACTION SCHEMAS
#
# Each key is a doc_type (matches classifier output).
# Each value is a list of field names the LLM must extract.
#
# These are passed into extractor.py so the LLM knows exactly
# which fields to return — no guessing, no inconsistent key names.
# ─────────────────────────────────────────────────────────────────

SCHEMAS = {

    "agreement": [
        "parties",           # who are the two parties
        "rent",              # monthly rent / consideration amount
        "duration",          # lease term e.g. "11 months"
        "location",          # address of the property
        "start_date",        # agreement start date
        "end_date",          # agreement end date
        "security_deposit",  # advance / deposit amount
        "termination_clause" # notice period or exit conditions
    ],

    "tender": [
        "project_name",      # name of the project being tendered
        "tender_number",     # unique tender reference number
        "issuing_authority", # organization issuing the tender
        "emd_amount",        # earnest money deposit
        "deadline",          # last date for submission
        "eligibility",       # eligibility criteria for bidders
        "scope_of_work",     # brief description of work
        "contact_person"     # contact for queries
    ],

    "invoice": [
        "invoice_number",    # unique invoice ID
        "invoice_date",      # date of invoice
        "vendor_name",       # seller / supplier name
        "vendor_address",    # seller address
        "buyer_name",        # purchaser / client name
        "items",             # list of items/services billed
        "subtotal",          # amount before tax
        "gst_number",        # GST / tax registration number
        "tax_amount",        # total tax charged
        "total_amount",      # final payable amount
        "due_date",          # payment due date
        "bank_details"       # payment account info
    ],

    "resume": [
        "name",              # candidate full name
        "contact",           # phone and email
        "location",          # city / country
        "summary",           # professional summary if present
        "skills",            # list of technical and soft skills
        "experience",        # work history with company, role, dates
        "education",         # degrees with institution and year
        "certifications",    # any certifications listed
        "languages"          # languages known
    ],

    "research_paper": [
        "title",             # paper title
        "authors",           # list of authors
        "abstract",          # abstract text
        "keywords",          # keywords listed
        "methodology",       # research methodology used
        "findings",          # key findings or results
        "conclusion",        # conclusion
        "references_count",  # number of references cited
        "publication_year"   # year of publication
    ],

    "audit": [
        "company_name",      # audited company name
        "financial_year",    # FY e.g. "2023-24"
        "auditor_name",      # auditing firm or person
        "audit_opinion",     # unqualified / qualified / adverse
        "key_findings",      # major audit observations
        "compliance_status", # compliant / non-compliant areas
        "recommendations",   # auditor recommendations
        "date_of_report"     # date audit report was issued
    ],

    "legal_notice": [
        "sender",            # who sent the notice
        "recipient",         # who received the notice
        "subject",           # subject / title of the notice
        "legal_basis",       # which law / section invoked
        "demand",            # what is being demanded
        "response_deadline", # days to respond
        "consequences",      # consequences of non-compliance
        "date_of_notice"     # date the notice was sent
    ],

    "license": [
        "license_number",    # unique license / permit number
        "holder_name",       # licensee name
        "issuing_authority", # government body that issued it
        "license_type",      # type of license
        "validity_from",     # valid from date
        "validity_to",       # valid until date
        "conditions",        # conditions attached to the license
        "renewal_date"       # when it must be renewed
    ],

    "technical_document": [
        "title",             # document title
        "document_number",   # reference number
        "version",           # version / revision
        "date",              # issue date
        "scope",             # scope of the document
        "specifications",    # key technical specs
        "standards_referenced", # ISO / ASME / BIS standards cited
        "approved_by"        # approving authority
    ],

    "medical_report": [
        "patient_name",      # full name of patient
        "patient_id",        # hospital / patient ID
        "date",              # date of report
        "doctor_name",       # treating doctor
        "hospital_name",     # hospital or clinic
        "diagnosis",         # diagnosis / condition
        "tests_conducted",   # list of tests done
        "test_results",      # key test result values
        "prescription",      # medicines prescribed
        "follow_up"          # follow-up instructions
    ],

    "other": [
        "title",             # document title or heading
        "date",              # any date mentioned
        "parties",           # any entities / organizations named
        "subject_matter",    # what the document is about
        "key_points",        # main points
        "action_items"       # any actions or decisions required
    ]
}