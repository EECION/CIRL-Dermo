#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from typing import Dict, List
from dataclasses import dataclass

@dataclass
class VascularPattern:
    name: str
    description: str
    morphology: str
    common_conditions: List[str]

class VascularPatternRegistry:
    
    PATTERNS = [
        VascularPattern(
            name="Dots",
            description="Minute pinpoint vessels",
            morphology="Minute pinpoint vessels",
            common_conditions=[
                "Actinic keratosis", "Bowen's disease", "Squamous cell carcinoma",
                "Clear cell acanthoma", "Psoriasis", "Pityriasis rosea", 
                "Eczema", "Lichen planus", "Keratosis pilaris"
            ]
        ),
        VascularPattern(
            name="Clods",
            description="Red, red-blue, maroon or dark red to black, round or oval areas",
            morphology="Red, red-blue, maroon or dark red to black, round or oval areas with well-defined or sometimes indistinct borders, separated by fibrous septa, and lacking vessels within the lacunae",
            common_conditions=[
                "Hemangioma", "Port-wine stain", "Kaposi's sarcoma"
            ]
        ),
        VascularPattern(
            name="Straight",
            description="Predominantly short linear vessels",
            morphology="Predominantly short linear vessels",
            common_conditions=[
                "Eczema", "Lichen planus", "Transient acantholytic dermatosis"
            ]
        ),
        VascularPattern(
            name="Looped",
            description="Two parallel linear vessels forming a semicircular or hairpin-like structure",
            morphology="Two parallel linear vessels forming a semicircular or hairpin-like structure",
            common_conditions=[
                "Psoriasis", "Squamous cell carcinoma", "Seborrheic keratosis",
                "Intraepidermal carcinoma", "Basal cell carcinoma", "Keratoacanthoma",
                "Malignant melanoma", "Eccrine poroma"
            ]
        ),
        VascularPattern(
            name="Curved",
            description="Curved short linear vessels",
            morphology="Curved short linear vessels",
            common_conditions=[
                "Epidermal nevus", "Dysplastic nevus syndrome", "Malignant melanoma",
                "Basal cell carcinoma", "Dermatofibroma"
            ]
        ),
        VascularPattern(
            name="Serpentine",
            description="Slightly curved linear vessels, irregular when differing in size/shape",
            morphology="Slightly curved linear vessels; when differing in size, shape, or curvature and distributed randomly, they are defined as irregular. Multiple curved irregular linear vessels are also termed serpentine vessels",
            common_conditions=[
                "Keratoacanthoma", "Basal cell carcinoma", "Malignant melanoma",
                "Actinic keratosis", "Granuloma annulare"
            ]
        ),
        VascularPattern(
            name="Arborizing",
            description="Large-diameter vessels irregularly branching into fine terminal capillaries",
            morphology="Large-diameter vessels irregularly branching into very fine terminal capillaries",
            common_conditions=[
                "Basal cell carcinoma", "Photoaging"
            ]
        ),
        VascularPattern(
            name="Coiled",
            description="Glomerular-like tightly coiled vessels",
            morphology="Glomerular-like tightly coiled vessels",
            common_conditions=[
                "Bowen's disease", "Intraepidermal carcinoma", "Basal cell carcinoma",
                "Warts", "Scalp psoriasis", "Seborrheic dermatitis",
                "Prurigo nodularis", "Stasis dermatitis"
            ]
        )
    ]
    
    @classmethod
    def get_class_names(cls) -> List[str]:
        return [pattern.name for pattern in cls.PATTERNS]
    
    @classmethod
    def get_pattern_by_name(cls, name: str) -> VascularPattern:
        for pattern in cls.PATTERNS:
            if pattern.name == name:
                return pattern
        raise ValueError(f"Unknown vascular pattern: {name}")
    
    @classmethod
    def get_all_patterns(cls) -> List[VascularPattern]:
        return cls.PATTERNS
    
    @classmethod
    def get_pattern_descriptions(cls) -> Dict[str, str]:
        return {pattern.name: pattern.description for pattern in cls.PATTERNS}
    
    @classmethod
    def get_pattern_morphologies(cls) -> Dict[str, str]:
        return {pattern.name: pattern.morphology for pattern in cls.PATTERNS}
    
    @classmethod
    def get_common_conditions(cls) -> Dict[str, List[str]]:
        return {pattern.name: pattern.common_conditions for pattern in cls.PATTERNS}