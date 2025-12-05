import re
from enum import Enum
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict
from thefuzz import fuzz

class ReturnType(Enum):
    POST_EXP_TAX = "Post Exp & Tax"
    POST_EXP_PRE_TAX = "Post Exp, Pre Tax"
    GROSS_RETURNS = "Gross Returns"
    POST_EXP_PRE_PERF_TAX = "Post Exp & Pre Perf. Fees & Tax"
    POST_EXP_TAX_PRE_PERF = "Post Exp & Tax and Pre Perf. Fee"
    UNKNOWN = "Unknown"

class SubYearMethodology(Enum):
    ABSOLUTE = "Absolute"
    ANNUALIZED = "Annualized" # Simple Annualized / CAGR
    AMBIGUOUS = "Ambiguous"

@dataclass
class ClassificationResult:
    return_type: ReturnType
    confidence: int
    evidence: str
    source_zone: str # Header, Footer, Body

class ReturnClassifier:
    """
    Classifies return types and sub-year methodologies based on strict logic 
    and fuzzy matching.
    """

    # Keyword definitions with weights/priorities could be added here
    # For now, we map keywords to types
    KEYWORDS = {
        ReturnType.POST_EXP_TAX: [
            "Net of fees and taxes", "Post-tax", "After tax", "SEBI standardized TWRR", 
            "Net of expenses and taxes"
        ],
        ReturnType.POST_EXP_PRE_TAX: [
            "Net of fees", "Pre-tax", "Gross of tax", "Net of expenses", 
            "Net of management fees"
        ],
        ReturnType.GROSS_RETURNS: [
            "Gross returns", "Model portfolio returns", "Before fees and taxes", 
            "Gross of expenses", "Gross of fees"
        ],
        ReturnType.POST_EXP_PRE_PERF_TAX: [
            "Net of fixed fees", "Gross of performance fees", "Pre-performance fee"
        ],
        ReturnType.POST_EXP_TAX_PRE_PERF: [
            "Post-tax but before performance fees"
        ]
    }

    SUB_YEAR_KEYWORDS = {
        SubYearMethodology.ANNUALIZED: ["Annualized", "CAGR", "Simple Annualized"],
        SubYearMethodology.ABSOLUTE: ["Absolute", "Not Annualized", "Point to Point"]
    }

    def __init__(self):
        pass

    def classify_return_type(self, text: str, zone: str = "Body") -> ClassificationResult:
        """
        Classifies the return type found in a text snippet.
        Uses strict regex boundaries and fuzzy matching for robustness.
        """
        best_match = None
        highest_score = 0
        best_evidence = ""

        # 1. Exact/Regex Match (High Confidence)
        for r_type, keywords in self.KEYWORDS.items():
            for keyword in keywords:
                # Regex with word boundaries to avoid partial matches
                # Escape keyword for regex safety
                pattern = r"\b" + re.escape(keyword) + r"\b"
                match = re.search(pattern, text, re.IGNORECASE)
                if match:
                    # Found a strong match
                    return ClassificationResult(
                        return_type=r_type,
                        confidence=100,
                        evidence=match.group(0),
                        source_zone=zone
                    )

        # 2. Fuzzy Match (Medium Confidence) - Handle OCR errors
        # Only if no exact match found
        for r_type, keywords in self.KEYWORDS.items():
            for keyword in keywords:
                # Partial ratio is good for finding the phrase inside a longer text
                score = fuzz.partial_ratio(keyword.lower(), text.lower())
                
                # Threshold for fuzzy match (e.g., 85)
                if score > 85:
                    if score > highest_score:
                        highest_score = score
                        best_match = r_type
                        best_evidence = f"Fuzzy match: '{keyword}' in '{text}'"

        if best_match:
            return ClassificationResult(
                return_type=best_match,
                confidence=highest_score,
                evidence=best_evidence,
                source_zone=zone
            )

        return ClassificationResult(
            return_type=ReturnType.UNKNOWN,
            confidence=0,
            evidence="No matching keywords found",
            source_zone=zone
        )

    def classify_sub_year_methodology(self, text: str, proximity_context: str = "") -> SubYearMethodology:
        """
        Determines if returns < 1 year are Absolute or Annualized.
        """
        # Combine text and context for search
        search_text = (text + " " + proximity_context).lower()

        has_annualized = any(k.lower() in search_text for k in self.SUB_YEAR_KEYWORDS[SubYearMethodology.ANNUALIZED])
        has_absolute = any(k.lower() in search_text for k in self.SUB_YEAR_KEYWORDS[SubYearMethodology.ABSOLUTE])

        if has_annualized and has_absolute:
            # Conflict! Need proximity check (simplified here, would be more complex in processor)
            # For now, flag as Ambiguous if both present in the same snippet
            return SubYearMethodology.AMBIGUOUS
        
        if has_annualized:
            return SubYearMethodology.ANNUALIZED
        
        if has_absolute:
            return SubYearMethodology.ABSOLUTE

        # Default fallback as per prompt: "If silent, flag as Ambiguous/Simple Annualized"
        # Let's return Ambiguous to be safe, or Annualized if that's the strict requirement.
        # Prompt says: "If silent, flag as Ambiguous/Simple Annualized."
        return SubYearMethodology.AMBIGUOUS
