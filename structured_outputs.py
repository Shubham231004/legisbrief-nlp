# Rule-based structured outputs for LegisBrief-NLP.

import re
from collections import OrderedDict


DISCLAIMER_TEXT = (
    "This output is for informational purposes "
    "only and is not legal advice."
)

ABBREVIATION_REPLACEMENTS = OrderedDict(
    {
        "U.S.": "U§S§",
        "U.S.C.": "U§S§C§",
        "No.": "No§",
        "Sec.": "Sec§",
        "Mr.": "Mr§",
        "Mrs.": "Mrs§",
        "Ms.": "Ms§",
        "Dr.": "Dr§",
        "e.g.": "e§g§",
        "i.e.": "i§e§"
    }
)

PLAIN_ENGLISH_REPLACEMENTS = [
    (r"\bit shall be unlawful for\b", "the law does not allow"),
    (r"\bit is unlawful for\b", "the law does not allow"),
    (r"\bshall be unlawful\b", "is not allowed"),
    (r"\bqualified divestiture\b", "approved sale or separation from the foreign owner"),
    (r"\bpursuant to\b", "under"),
    (r"\bprior to\b", "before"),
    (r"\bsubsequent to\b", "after"),
    (r"\bnotwithstanding\b", "despite"),
    (r"\bin accordance with\b", "under"),
    (r"\bwith respect to\b", "about"),
    (r"\bfor the purpose of\b", "to"),
    (r"\bin the event that\b", "if"),
    (r"\bshall not\b", "must not"),
    (r"\bshall\b", "must"),
    (r"\bmay not\b", "cannot"),
    (r"\bcommence\b", "start"),
    (r"\bterminate\b", "end"),
    (r"\butilize\b", "use"),
    (r"\bpromulgate\b", "issue"),
    (r"\bauthorizes\b", "allows"),
    (r"\bauthorize\b", "allow"),
    (r"\bprohibits\b", "does not allow"),
    (r"\bprohibit\b", "ban"),
    (r"\bestablishes\b", "creates"),
    (r"\bestablish\b", "create"),
    (r"\bamends\b", "changes"),
    (r"\bamend\b", "change"),
    (r"\brepeals\b", "removes"),
    (r"\brepeal\b", "remove"),
    (r"\bindividuals\b", "people"),
    (r"\bindividual\b", "person"),
    (r"\bentities\b", "organizations"),
    (r"\bentity\b", "organization"),
    (r"\bapproximately\b", "about"),
    (r"\badditional\b", "more"),
    (r"\bsubsequently\b", "later"),
    (r"\bthereafter\b", "after that"),
    (r"\btherein\b", "in it"),
    (r"\bthereof\b", "of it"),
    (r"\bherein\b", "in this bill"),
    (r"\bprovided that\b", "if"),
    (r"\bsubject to\b", "under"),
    (r"\bretain\b", "keep"),
    (r"\bdisclose\b", "share"),
    (r"\bdisclosure\b", "sharing"),
    (r"\bcompensation\b", "payment"),
    (r"\bexpenditure\b", "spending"),
    (r"\bimplementation\b", "use"),
    (r"\bimplement\b", "carry out")
]

CITATION_PARENTHETICAL_PATTERN = re.compile(
    r"\((?:[^()]|\([^()]*\)){0,120}"
    r"(?:U\.S\.C\.|section|subsection|paragraph)"
    r"(?:[^()]|\([^()]*\)){0,120}\)",
    flags=re.IGNORECASE
)

POLICY_ACTION_PATTERNS = OrderedDict(
    {
        "requires": r"\b(?:require|requires|required|must|mandate|mandates|mandated)\b",
        "prohibits": r"\b(?:prohibit|prohibits|prohibited|ban|bans|bar|bars|unlawful|illegal|shall not|must not)\b",
        "authorizes": r"\b(?:authorize|authorizes|authorized|allow|allows|permit|permits)\b",
        "creates": r"\b(?:create|creates|created|establish|establishes|established|form|forms)\b",
        "changes": r"\b(?:amend|amends|amended|change|changes|modify|modifies|revises|revision)\b",
        "removes": r"\b(?:repeal|repeals|remove|removes|eliminate|eliminates|terminate|terminates)\b",
        "expands": r"\b(?:expand|expands|extend|extends|increase|increases|broaden|broadens)\b",
        "limits": r"\b(?:limit|limits|restrict|restricts|reduce|reduces|cap|caps)\b",
        "funds": r"\b(?:appropriate|appropriates|fund|funds|funding|grant|grants|spending)\b",
        "directs": r"\b(?:direct|directs|instruct|instructs|order|orders)\b",
        "reports": r"\b(?:report|reports|study|studies|audit|audits|review|reviews)\b",
        "enforces": r"\b(?:penalty|penalties|fine|fines|enforce|enforces|violation|violations|civil action)\b"
    }
)

POLICY_ACTION_REGEX = {
    action_name: re.compile(
        pattern,
        flags=re.IGNORECASE
    )
    for action_name, pattern
    in POLICY_ACTION_PATTERNS.items()
}

DEFINITION_PATTERN = re.compile(
    r"\b(?:means|defined as|definition of|refers to)\b",
    flags=re.IGNORECASE
)

NUMBER_OR_DATE_PATTERN = re.compile(
    r"(?:\$\s?\d|\b\d+(?:\.\d+)?%|\b20\d{2}\b|\b\d+\s+(?:days?|years?|months?))",
    flags=re.IGNORECASE
)

HIGH_VALUE_POLICY_PATTERN = re.compile(
    r"\b(?:deadline|extension|divestiture|penalt(?:y|ies)|"
    r"enforcement|user data|account data|machine-readable|"
    r"application store|app store|hosting provider|"
    r"Attorney General|President|prohibited application)\b",
    flags=re.IGNORECASE
)

NEGATIVE_ACTION_PATTERN = re.compile(
    r"\b(?:shall not|must not|may not|cannot|"
    r"prohibit(?:s|ed)?|unlawful|illegal|ban(?:s|ned)?|"
    r"restrict(?:s|ed)?)\b",
    flags=re.IGNORECASE
)

POSITIVE_ALLOW_PATTERN = re.compile(
    r"\b(?:allow|allows|allowed|permit|permits|permitted|"
    r"authorize|authorizes|authorized)\b",
    flags=re.IGNORECASE
)

SUSPICIOUS_GRAMMAR_PATTERN = re.compile(
    r"\b(?:amends|changes)\s+(?:the\s+)?"
    r"(?:President|Attorney General|Secretary|Department|Agency)"
    r"\s+to\s+(?:allow|require|prohibit|ban)\b",
    flags=re.IGNORECASE
)

STAKEHOLDER_PATTERNS = OrderedDict(
    {
        "Foreign-controlled application companies": [
            r"\bforeign adversary controlled applications?\b",
            r"\bforeign-controlled applications?\b",
            r"\bByteDance\b",
            r"\bTikTok\b",
            r"\bforeign adversar(?:y|ies)\b"
        ],
        "Application stores": [
            r"\bapplication stores?\b",
            r"\bapp stores?\b",
            r"\bonline application stores?\b"
        ],
        "Internet hosting providers": [
            r"\binternet hosting services?\b",
            r"\binternet hosting providers?\b",
            r"\bhosting providers?\b",
            r"\bweb hosting providers?\b"
        ],
        "Application users and account holders": [
            r"\bapplication users?\b",
            r"\busers?\b",
            r"\baccount holders?\b",
            r"\buser account data\b"
        ],
        "The President": [
            r"\bthe President\b",
            r"\bPresident of the United States\b"
        ],
        "Attorney General and Justice Department": [
            r"\bAttorney General\b",
            r"\bDepartment of Justice\b",
            r"\bJustice Department\b"
        ],
        "Consumers": [
            r"\bconsumers?\b",
            r"\bcustomers?\b"
        ],
        "Children and families": [
            r"\bchildren\b",
            r"\bminors?\b",
            r"\bfamil(?:y|ies)\b",
            r"\bparents?\b"
        ],
        "Students": [
            r"\bstudents?\b",
            r"\bpupils?\b"
        ],
        "Schools and colleges": [
            r"\bschools?\b",
            r"\bcolleges?\b",
            r"\buniversit(?:y|ies)\b",
            r"\beducational institutions?\b"
        ],
        "Patients": [
            r"\bpatients?\b"
        ],
        "Health care providers": [
            r"\bhealth care providers?\b",
            r"\bhealthcare providers?\b",
            r"\bhospitals?\b",
            r"\bphysicians?\b",
            r"\bdoctors?\b",
            r"\bclinics?\b"
        ],
        "Veterans": [
            r"\bveterans?\b",
            r"\bformer service members?\b"
        ],
        "Workers and employees": [
            r"\bworkers?\b",
            r"\bemployees?\b",
            r"\blaborers?\b"
        ],
        "Employers": [
            r"\bemployers?\b"
        ],
        "Small businesses": [
            r"\bsmall businesses?\b"
        ],
        "Businesses and corporations": [
            r"\bbusinesses?\b",
            r"\bcompanies\b",
            r"\bcorporations?\b",
            r"\bcommercial entities\b"
        ],
        "Financial institutions": [
            r"\bfinancial institutions?\b",
            r"\bbanks?\b",
            r"\bcredit unions?\b",
            r"\blenders?\b"
        ],
        "Insurers": [
            r"\binsurers?\b",
            r"\binsurance companies\b"
        ],
        "Technology companies and online platforms": [
            r"\btechnology companies\b",
            r"\btechnology firms\b",
            r"\bonline platforms?\b",
            r"\bsoftware providers?\b",
            r"\bsocial media platforms?\b"
        ],
        "Internet and telecommunications providers": [
            r"\binternet service providers?\b",
            r"\btelecommunications providers?\b",
            r"\bwireless carriers?\b"
        ],
        "Federal agencies": [
            r"\bfederal agencies\b",
            r"\bfederal departments?\b"
        ],
        "State governments and agencies": [
            r"\bstate governments?\b",
            r"\bstate agencies\b",
            r"\bstate officials?\b",
            r"\bstates and territories\b"
        ],
        "Local governments": [
            r"\blocal governments?\b",
            r"\bmunicipalities\b",
            r"\bcities\b",
            r"\bcounties\b"
        ],
        "Tribal governments": [
            r"\btribal governments?\b",
            r"\bIndian tribes?\b",
            r"\bNative American tribes?\b"
        ],
        "Law enforcement agencies": [
            r"\blaw enforcement\b",
            r"\bpolice departments?\b",
            r"\bsheriffs?\b"
        ],
        "Courts and legal professionals": [
            r"\bcourts?\b",
            r"\bjudges?\b",
            r"\blawyers?\b",
            r"\blegal professionals?\b"
        ],
        "Taxpayers": [
            r"\btaxpayers?\b"
        ],
        "Benefit recipients": [
            r"\bbeneficiaries\b",
            r"\bbenefit recipients?\b",
            r"\bapplicants?\b"
        ],
        "Immigrants and noncitizens": [
            r"\bimmigrants?\b",
            r"\bnoncitizens?\b",
            r"\brefugees?\b"
        ],
        "Farmers and agricultural producers": [
            r"\bfarmers?\b",
            r"\bagricultural producers?\b",
            r"\branchers?\b"
        ],
        "Landlords, tenants, and property owners": [
            r"\blandlords?\b",
            r"\btenants?\b",
            r"\bproperty owners?\b",
            r"\blandowners?\b"
        ],
        "Contractors and suppliers": [
            r"\bcontractors?\b",
            r"\bsuppliers?\b",
            r"\bvendors?\b"
        ],
        "Nonprofit organizations": [
            r"\bnonprofit organizations?\b",
            r"\bnonprofits?\b"
        ],
        "Researchers": [
            r"\bresearchers?\b",
            r"\bscientists?\b"
        ],
        "Energy providers": [
            r"\butilities\b",
            r"\benergy providers?\b",
            r"\belectric companies\b"
        ],
        "Transportation providers": [
            r"\btransportation providers?\b",
            r"\bairlines?\b",
            r"\btransit agencies\b"
        ]
    }
)

COMPILED_STAKEHOLDER_PATTERNS = {
    stakeholder: [
        re.compile(
            pattern,
            flags=re.IGNORECASE
        )
        for pattern in patterns
    ]
    for stakeholder, patterns
    in STAKEHOLDER_PATTERNS.items()
}

AGENCY_PATTERN = re.compile(
    r"\b(?:Department of [A-Z][A-Za-z&'\-, ]{2,55}|"
    r"[A-Z][A-Za-z&'\-, ]{2,55} "
    r"(?:Department|Agency|Commission|Board|Administration|"
    r"Office|Bureau|Authority|Council))\b"
)

ROLE_BEFORE_ACTION_PATTERN = re.compile(
    r"\b(?:the|a|an)\s+([A-Za-z][A-Za-z0-9&'\- ]{2,55}?)\s+"
    r"(?:must|shall|may|is required to|are required to|"
    r"is prohibited from|are prohibited from)",
    flags=re.IGNORECASE
)

VAGUE_ROLE_TERMS = {
    "bill",
    "act",
    "section",
    "subsection",
    "paragraph",
    "person",
    "persons",
    "entity",
    "entities",
    "individual",
    "individuals",
    "recipient",
    "recipients",
    "application",
    "applications",
    "united states"
}


def normalize_text(value):
    if value is None:
        return ""

    text = str(value)
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n+\s*", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"([.!?])\1+", r"\1", text)
    return text.strip()


def count_words(value):
    if value is None:
        return 0

    return len(str(value).split())


def split_sentences(value):
    text = normalize_text(value)

    if not text:
        return []

    protected_text = text

    for original, protected in (
        ABBREVIATION_REPLACEMENTS.items()
    ):
        protected_text = protected_text.replace(
            original,
            protected
        )

    sentence_parts = re.split(
        r"(?<=[.!?])\s+(?=[\"'\(\[]?[A-Z0-9])|"
        r"(?<=;)\s+(?=[A-Z0-9])",
        protected_text
    )

    sentences = []
    seen = set()

    for sentence in sentence_parts:
        for original, protected in (
            ABBREVIATION_REPLACEMENTS.items()
        ):
            sentence = sentence.replace(
                protected,
                original
            )

        sentence = normalize_text(
            sentence
        ).strip(" -•\t")

        if len(sentence.split()) < 4:
            continue

        sentence_key = sentence.casefold()

        if sentence_key in seen:
            continue

        seen.add(sentence_key)
        sentences.append(sentence)

    return sentences


def match_case(replacement, matched_text):
    if (
        matched_text
        and matched_text[0].isupper()
    ):
        return (
            replacement[0].upper()
            + replacement[1:]
        )

    return replacement


def remove_title_prefix(
    sentence,
    title=""
):
    sentence = normalize_text(sentence)
    title = normalize_text(title)

    if title:
        title_pattern = re.compile(
            r"^"
            + re.escape(title)
            + r"\s*[-–—:]\s*",
            flags=re.IGNORECASE
        )

        sentence = title_pattern.sub(
            "",
            sentence
        )

    sentence = re.sub(
        r"^[^-–—:]{4,140}\s*[-–—]\s*"
        r"(?=(?:Requires?|Prohibits?|Allows?|"
        r"Authorizes?|Establishes?|Creates?|"
        r"Amends?|Changes?|Directs?|Makes?|"
        r"It\b|The\b))",
        "",
        sentence,
        flags=re.IGNORECASE
    )

    return normalize_text(sentence)


def apply_plain_english_replacements(text):
    updated_text = (
        CITATION_PARENTHETICAL_PATTERN.sub(
            "",
            normalize_text(text)
        )
    )

    updated_text = re.sub(
        r"\bThis (?:Act|bill|measure) would\b",
        "The bill",
        updated_text,
        flags=re.IGNORECASE
    )

    updated_text = re.sub(
        r"\bThis (?:Act|bill|measure)\b",
        "The bill",
        updated_text,
        flags=re.IGNORECASE
    )

    for pattern, replacement in (
        PLAIN_ENGLISH_REPLACEMENTS
    ):
        updated_text = re.sub(
            pattern,
            lambda match: match_case(
                replacement,
                match.group(0)
            ),
            updated_text,
            flags=re.IGNORECASE
        )

    updated_text = re.sub(
        r"\s+,",
        ",",
        updated_text
    )

    updated_text = re.sub(
        r"\s+([.;:])",
        r"\1",
        updated_text
    )

    updated_text = re.sub(
        r"\s+",
        " ",
        updated_text
    )

    return updated_text.strip()


def split_long_sentence(
    sentence,
    maximum_words=42
):
    if count_words(sentence) <= maximum_words:
        return [sentence]

    clause_parts = re.split(
        r";\s+|:\s+|,\s+"
        r"(?=(?:and|but|while|which|whereas)\b)",
        sentence,
        maxsplit=2,
        flags=re.IGNORECASE
    )

    cleaned_parts = []

    for part in clause_parts:
        part = normalize_text(part)

        part = re.sub(
            r"^(?:and|but|while|whereas)\s+",
            "",
            part,
            flags=re.IGNORECASE
        )

        if count_words(part) >= 4:
            cleaned_parts.append(part)

    return cleaned_parts or [sentence]


def sentence_word_set(sentence):
    return {
        word
        for word in re.findall(
            r"[A-Za-z0-9']+",
            sentence.casefold()
        )
        if len(word) > 2
    }


def sentence_jaccard(
    sentence_a,
    sentence_b
):
    words_a = sentence_word_set(
        sentence_a
    )

    words_b = sentence_word_set(
        sentence_b
    )

    if not words_a or not words_b:
        return 0.0

    return (
        len(words_a & words_b)
        / len(words_a | words_b)
    )


def clean_policy_change_sentence(
    sentence,
    title=""
):
    sentence = remove_title_prefix(
        sentence,
        title=title
    )

    sentence = re.sub(
        r"^(?:This|The) "
        r"(?:bill|Act|measure)\s+",
        "",
        sentence,
        flags=re.IGNORECASE
    )

    sentence = sentence.strip(
        " -•;:"
    )

    if sentence:
        sentence = (
            sentence[0].upper()
            + sentence[1:]
        )

    if (
        sentence
        and sentence[-1] not in ".!?"
    ):
        sentence += "."

    return sentence


def score_policy_sentence(
    sentence,
    source_name,
    source_position
):
    matched_actions = [
        action_name
        for action_name, action_regex
        in POLICY_ACTION_REGEX.items()
        if action_regex.search(sentence)
    ]

    if not matched_actions:
        return None

    word_count = count_words(sentence)

    if (
        word_count < 6
        or word_count > 100
    ):
        return None

    score = 3.0 * len(
        matched_actions
    )

    score += (
        2.0
        if source_name == "bill_text"
        else 1.5
    )

    if 10 <= word_count <= 45:
        score += 2.0

    elif word_count <= 70:
        score += 1.0

    if NUMBER_OR_DATE_PATTERN.search(
        sentence
    ):
        score += 1.5

    if HIGH_VALUE_POLICY_PATTERN.search(
        sentence
    ):
        score += 2.0

    if DEFINITION_PATTERN.search(
        sentence
    ):
        score -= 3.0

    score += max(
        0.0,
        1.0 - source_position * 0.01
    )

    return {
        "sentence": sentence,
        "source": source_name,
        "position": source_position,
        "actions": matched_actions,
        "score": score
    }


def extract_key_policy_changes(
    summary,
    bill_text="",
    maximum_items=5,
    title=""
):
    candidates = []
    summary_sentences = split_sentences(
        summary
    )

    for position, sentence in enumerate(
        summary_sentences
    ):
        scored = score_policy_sentence(
            sentence,
            "summary",
            position
        )

        if scored is not None:
            candidates.append(scored)

    bill_sentences = split_sentences(
        bill_text
    )

    for position, sentence in enumerate(
        bill_sentences[:1500]
    ):
        scored = score_policy_sentence(
            sentence,
            "bill_text",
            position
        )

        if scored is not None:
            candidates.append(scored)

    candidates.sort(
        key=lambda item: (
            -item["score"],
            item["position"]
        )
    )

    selected_items = []

    for candidate in candidates:
        cleaned_sentence = (
            clean_policy_change_sentence(
                candidate["sentence"],
                title=title
            )
        )

        if not cleaned_sentence:
            continue

        if any(
            sentence_jaccard(
                cleaned_sentence,
                existing_sentence
            ) >= 0.66
            for existing_sentence
            in selected_items
        ):
            continue

        selected_items.append(
            cleaned_sentence
        )

        if (
            len(selected_items)
            >= maximum_items
        ):
            break

    if not selected_items:
        selected_items = [
            clean_policy_change_sentence(
                sentence,
                title=title
            )
            for sentence
            in summary_sentences[
                :maximum_items
            ]
            if clean_policy_change_sentence(
                sentence,
                title=title
            )
        ]

    return selected_items


def build_extractive_summary(
    bill_text,
    title="",
    maximum_sentences=5,
    maximum_words=170
):
    bill_sentences = split_sentences(
        bill_text
    )

    candidates = []

    for position, sentence in enumerate(
        bill_sentences[:1500]
    ):
        word_count = count_words(
            sentence
        )

        if (
            word_count < 8
            or word_count > 90
        ):
            continue

        matched_actions = sum(
            bool(regex.search(sentence))
            for regex
            in POLICY_ACTION_REGEX.values()
        )

        score = matched_actions * 3.0

        if NUMBER_OR_DATE_PATTERN.search(
            sentence
        ):
            score += 1.5

        if HIGH_VALUE_POLICY_PATTERN.search(
            sentence
        ):
            score += 2.5

        if NEGATIVE_ACTION_PATTERN.search(
            sentence
        ):
            score += 1.5

        if DEFINITION_PATTERN.search(
            sentence
        ):
            score -= 3.0

        score += max(
            0.0,
            1.0 - position * 0.01
        )

        if score <= 0:
            continue

        candidates.append(
            {
                "sentence": sentence,
                "position": position,
                "score": score
            }
        )

    candidates.sort(
        key=lambda item: (
            -item["score"],
            item["position"]
        )
    )

    selected = []
    used_words = 0

    for candidate in candidates:
        cleaned_sentence = (
            clean_policy_change_sentence(
                candidate["sentence"],
                title=title
            )
        )

        if not cleaned_sentence:
            continue

        if any(
            sentence_jaccard(
                cleaned_sentence,
                existing["sentence"]
            ) >= 0.65
            for existing in selected
        ):
            continue

        sentence_words = count_words(
            cleaned_sentence
        )

        if (
            selected
            and used_words + sentence_words
            > maximum_words
        ):
            continue

        selected.append(
            {
                "sentence": cleaned_sentence,
                "position": candidate[
                    "position"
                ]
            }
        )

        used_words += sentence_words

        if (
            len(selected)
            >= maximum_sentences
        ):
            break

    selected.sort(
        key=lambda item: item["position"]
    )

    if selected:
        return " ".join(
            item["sentence"]
            for item in selected
        )

    fallback_sentences = [
        clean_policy_change_sentence(
            sentence,
            title=title
        )
        for sentence in bill_sentences[:3]
    ]

    return " ".join(
        sentence
        for sentence in fallback_sentences
        if sentence
    )


def detect_summary_contradiction(
    summary,
    bill_text
):
    summary_sentences = split_sentences(
        summary
    )

    bill_sentences = split_sentences(
        bill_text
    )

    for summary_sentence in summary_sentences:
        summary_is_positive = bool(
            POSITIVE_ALLOW_PATTERN.search(
                summary_sentence
            )
        )

        summary_is_negative = bool(
            NEGATIVE_ACTION_PATTERN.search(
                summary_sentence
            )
        )

        for bill_sentence in bill_sentences:
            overlap = sentence_jaccard(
                summary_sentence,
                bill_sentence
            )

            if overlap < 0.22:
                continue

            shared_words = (
                sentence_word_set(
                    summary_sentence
                )
                & sentence_word_set(
                    bill_sentence
                )
            )

            if len(shared_words) < 4:
                continue

            bill_is_positive = bool(
                POSITIVE_ALLOW_PATTERN.search(
                    bill_sentence
                )
            )

            bill_is_negative = bool(
                NEGATIVE_ACTION_PATTERN.search(
                    bill_sentence
                )
            )

            if (
                summary_is_positive
                and not summary_is_negative
                and bill_is_negative
            ):
                return {
                    "has_conflict": True,
                    "reason": (
                        "The generated summary appears "
                        "to allow an action that the "
                        "bill prohibits."
                    )
                }

            if (
                summary_is_negative
                and not summary_is_positive
                and bill_is_positive
                and not bill_is_negative
            ):
                return {
                    "has_conflict": True,
                    "reason": (
                        "The generated summary appears "
                        "to prohibit an action that the "
                        "bill allows."
                    )
                }

    return {
        "has_conflict": False,
        "reason": ""
    }


def select_safe_summary(
    generated_summary,
    bill_text,
    title=""
):
    generated_summary = normalize_text(
        generated_summary
    )

    bill_text = normalize_text(
        bill_text
    )

    fallback_reasons = []

    if count_words(generated_summary) < 12:
        fallback_reasons.append(
            "The generated summary was too short."
        )

    contradiction_result = (
        detect_summary_contradiction(
            generated_summary,
            bill_text
        )
    )

    if contradiction_result[
        "has_conflict"
    ]:
        fallback_reasons.append(
            contradiction_result["reason"]
        )

    if SUSPICIOUS_GRAMMAR_PATTERN.search(
        generated_summary
    ):
        fallback_reasons.append(
            "The generated summary contained "
            "an implausible legal action phrase."
        )

    if fallback_reasons:
        safe_summary = build_extractive_summary(
            bill_text=bill_text,
            title=title
        )

        if safe_summary:
            return safe_summary, {
                "summary_source": (
                    "extractive_fallback"
                ),
                "fallback_used": True,
                "fallback_reason": " ".join(
                    fallback_reasons
                )
            }

    return generated_summary, {
        "summary_source": "fine_tuned_t5",
        "fallback_used": False,
        "fallback_reason": ""
    }


def make_plain_english_explanation(
    summary,
    bill_text="",
    title="",
    maximum_sentences=4,
    maximum_words=150
):
    summary_sentences = split_sentences(
        summary
    )

    policy_changes = (
        extract_key_policy_changes(
            summary=summary,
            bill_text=bill_text,
            maximum_items=4,
            title=title
        )
    )

    candidate_sentences = (
        summary_sentences
        + policy_changes
    )

    output_sentences = []
    seen = set()
    used_words = 0

    for source_sentence in (
        candidate_sentences
    ):
        source_sentence = remove_title_prefix(
            source_sentence,
            title=title
        )

        simplified_sentence = (
            apply_plain_english_replacements(
                source_sentence
            )
        )

        for sentence_part in (
            split_long_sentence(
                simplified_sentence
            )
        ):
            sentence_part = normalize_text(
                sentence_part
            )

            if not sentence_part:
                continue

            if sentence_part[-1] not in ".!?":
                sentence_part += "."

            sentence_key = re.sub(
                r"\W+",
                " ",
                sentence_part.casefold()
            ).strip()

            if sentence_key in seen:
                continue

            if any(
                sentence_jaccard(
                    sentence_part,
                    existing
                ) >= 0.75
                for existing in output_sentences
            ):
                continue

            sentence_words = count_words(
                sentence_part
            )

            if (
                output_sentences
                and used_words + sentence_words
                > maximum_words
            ):
                continue

            seen.add(sentence_key)
            output_sentences.append(
                sentence_part
            )

            used_words += sentence_words

            if (
                len(output_sentences)
                >= maximum_sentences
            ):
                break

        if (
            len(output_sentences)
            >= maximum_sentences
        ):
            break

    if not output_sentences:
        return ""

    first_sentence = output_sentences[0]

    if not first_sentence.lower().startswith(
        "in simple terms"
    ):
        first_sentence = (
            "In simple terms, "
            + first_sentence[0].lower()
            + first_sentence[1:]
        )

    output_sentences[0] = first_sentence

    return " ".join(output_sentences)


def normalize_group_label(value):
    label = normalize_text(value)

    label = re.sub(
        r"^(?:the|a|an)\s+",
        "",
        label,
        flags=re.IGNORECASE
    ).strip(" ,.;:-")

    if (
        not label
        or label.casefold()
        in VAGUE_ROLE_TERMS
    ):
        return ""

    if count_words(label) > 9:
        return ""

    return (
        label[0].upper()
        + label[1:]
    )


def extract_affected_groups(
    summary,
    bill_text="",
    maximum_groups=8
):
    summary_text = normalize_text(
        summary
    )

    bill_text_value = normalize_text(
        bill_text
    )

    searchable_bill_text = (
        bill_text_value[:20000]
    )

    combined_text = (
        summary_text
        + " "
        + searchable_bill_text
    ).strip()

    scored_groups = {}

    for stakeholder, patterns in (
        COMPILED_STAKEHOLDER_PATTERNS.items()
    ):
        summary_matches = sum(
            len(
                pattern.findall(
                    summary_text
                )
            )
            for pattern in patterns
        )

        bill_matches = sum(
            len(
                pattern.findall(
                    searchable_bill_text
                )
            )
            for pattern in patterns
        )

        if (
            summary_matches
            or bill_matches
        ):
            scored_groups[
                stakeholder
            ] = (
                summary_matches * 5
                + min(
                    bill_matches,
                    6
                )
            )

    for agency_match in (
        AGENCY_PATTERN.findall(
            combined_text
        )
    ):
        agency_label = normalize_group_label(
            agency_match
        )

        if agency_label:
            scored_groups[
                agency_label
            ] = max(
                scored_groups.get(
                    agency_label,
                    0
                ),
                3
            )

    for role_match in (
        ROLE_BEFORE_ACTION_PATTERN.findall(
            combined_text
        )
    ):
        role_label = normalize_group_label(
            role_match
        )

        if role_label:
            scored_groups[
                role_label
            ] = max(
                scored_groups.get(
                    role_label,
                    0
                ),
                2
            )

    ranked_groups = sorted(
        scored_groups.items(),
        key=lambda item: (
            -item[1],
            item[0].casefold()
        )
    )

    selected_groups = []

    for group_name, _ in ranked_groups:
        group_key = re.sub(
            r"\W+",
            " ",
            group_name.casefold()
        ).strip()

        if any(
            group_key
            == re.sub(
                r"\W+",
                " ",
                existing.casefold()
            ).strip()
            for existing
            in selected_groups
        ):
            continue

        selected_groups.append(
            group_name
        )

        if (
            len(selected_groups)
            >= maximum_groups
        ):
            break

    if not selected_groups:
        selected_groups = [
            "No specific affected group "
            "was identified"
        ]

    return selected_groups


def similar_bills_to_records(
    similar_bills_df
):
    if (
        similar_bills_df is None
        or similar_bills_df.empty
    ):
        return []

    records = []

    for row in similar_bills_df.to_dict(
        orient="records"
    ):
        records.append(
            {
                "rank": int(row["rank"]),
                "document_id": str(
                    row["document_id"]
                ),
                "title": str(
                    row["title"]
                ),
                "summary": str(
                    row["summary"]
                ),
                "prepared_split": str(
                    row["prepared_split"]
                ),
                "similarity_score": round(
                    float(
                        row[
                            "similarity_score"
                        ]
                    ),
                    4
                )
            }
        )

    return records


class StructuredOutputGenerator:
    def __init__(
        self,
        disclaimer=DISCLAIMER_TEXT
    ):
        self.disclaimer = disclaimer

    def create(
        self,
        title,
        bill_text,
        summary,
        similar_bills=None
    ):
        title = normalize_text(title)
        bill_text = normalize_text(
            bill_text
        )
        summary = normalize_text(summary)

        if not bill_text:
            raise ValueError(
                "Bill text is required."
            )

        if not summary:
            raise ValueError(
                "A generated summary is required."
            )

        return {
            "title": title,
            "summary": summary,
            "plain_english_explanation": (
                make_plain_english_explanation(
                    summary=summary,
                    bill_text=bill_text,
                    title=title
                )
            ),
            "key_policy_changes": (
                extract_key_policy_changes(
                    summary=summary,
                    bill_text=bill_text,
                    maximum_items=5,
                    title=title
                )
            ),
            "affected_groups": (
                extract_affected_groups(
                    summary=summary,
                    bill_text=bill_text,
                    maximum_groups=8
                )
            ),
            "similar_bills": (
                similar_bills_to_records(
                    similar_bills
                )
            ),
            "disclaimer": self.disclaimer
        }
