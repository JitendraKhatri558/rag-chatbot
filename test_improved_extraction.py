#!/usr/bin/env python3
"""
Test script for the improved machine extraction logic.
Tests the problematic examples from the user's output.
"""

import re
from typing import List, Dict, Any

def extract_sub_components(full_name: str) -> List[str]:
    """Extract sub-components from a full machine name."""
    sub_components = []
    
    # Sub-component keywords
    sub_component_keywords = [
        "motor", "gear", "belt", "chain", "bearing", "shaft", "coupling",
        "clutch", "brake", "spring", "valve", "pump", "fan", "blower",
        "heater", "cooler", "radiator", "condenser", "evaporator",
        "filter", "screen", "mesh", "sieve", "separator", "cyclone",
        "sensor", "transmitter", "controller", "relay", "switch",
        "display", "indicator", "gauge", "meter", "panel", "cabinet",
        "frame", "housing", "casing", "cover", "guard", "shield",
        "base", "stand", "mount", "bracket", "support", "foundation"
    ]
    
    # Split by common separators
    parts = re.split(r'[,\-\–\—\s]+', full_name)
    
    for part in parts:
        part = part.strip()
        if len(part) < 2:  # Reduced minimum length for abbreviations
            continue
            
        # Check if part contains sub-component keywords
        part_lower = part.lower()
        if any(keyword in part_lower for keyword in sub_component_keywords):
            sub_components.append(part)
        # Also check for technical specifications that might be sub-components
        elif re.search(r'\d+[kKgGLl]', part):  # Capacity specs
            sub_components.append(part)
        elif re.search(r'[A-Z]{2,}', part):  # Abbreviations like "CT", "CJM"
            sub_components.append(part)
        # Check for power specifications
        elif re.search(r'\d+[Hh][Pp]', part):  # HP specifications
            sub_components.append(part)
    
    return sub_components

def clean_machine_name(name: str) -> str:
    """Clean and validate machine name."""
    if not name or len(name) < 4:
        return ""
    
    # Remove common prefixes
    prefixes_to_remove = ["the ", "this ", "our ", "a ", "name of machine:", "title:", "related machine:", "product name:"]
    for prefix in prefixes_to_remove:
        if name.lower().startswith(prefix):
            name = name[len(prefix):].strip()
    
    # Remove numbering at the beginning (e.g., "1.", "9.")
    name = re.sub(r'^\d+\.\s*', '', name)
    
    # Remove incomplete sentences (ending with dots or incomplete phrases)
    if name.endswith('.') or name.endswith(' is') or name.endswith(' are'):
        return ""
    
    # Remove sentences that are too descriptive rather than machine names
    if any(phrase in name.lower() for phrase in [
        "applied to", "it can improve", "the excellence of", "brand:", "denmark",
        "suitable for", "large-scale", "production environments", "new condition"
    ]):
        return ""
    
    # Remove trailing punctuation
    name = re.sub(r"[\:\;\-\—\–\*]$", "", name).strip()
    
    # Skip if too long or contains excluded phrases
    exclude_phrases = [
        "workshop", "raw material", "packing", "shipping", "bending", "shearing",
        "laser", "area", "section", "introduction", "company", "profile", "advantage",
        "faq", "certification", "patent", "price", "minimum order", "click here",
        "contact us", "export", "consult", "drive your business", "technical parameters",
        "important reminder", "showroom location", "video outgoing-inspection",
        "dimension", "voltage", "refrigeration", "outside dimensions", "the best",
        "largest molding rotate speed", "maximum capacity", "discharge tank power"
    ]
    
    if (len(name.split()) > 15 or 
        any(ex in name.lower() for ex in exclude_phrases)):
        return ""
    
    # Additional validation: must contain machine-related keywords
    machine_keywords = [
        "machine", "line", "equipment", "system", "unit", "device",
        "tempering", "melting", "coating", "conche", "refiner", "depositor",
        "conveyor", "mixer", "blender", "cooker", "dryer", "cooler",
        "pump", "tank", "valve", "sensor", "controller", "panel"
    ]
    
    if not any(keyword in name.lower() for keyword in machine_keywords):
        return ""
    
    return name if len(name) >= 4 else ""

def test_problematic_examples():
    """Test the problematic examples from the user's output."""
    
    print("🧪 Testing Improved Machine Extraction Logic")
    print("=" * 60)
    
    # Problematic examples from user's output
    problematic_examples = [
        "1.Applied to chocolate mass tempering .2.It can improve taste and flavor of chocolate .",
        "4.The excellence of this line is",
        "9. Water pump brand: Grundfos(Denmark)",
        "30L Chocolate Tempering Machine",
        "CJB25C Chocolate Delivery Pump",
        "Chocolate Beans Production Line Chocolate Making Machine",
        "Real Chocolate Tempering Machine",
        "main motor power(kw)",
        "500kg",
        "2000l"
    ]
    
    print("\n🔧 Testing Problematic Examples:")
    for i, example in enumerate(problematic_examples, 1):
        cleaned = clean_machine_name(example)
        sub_components = extract_sub_components(example)
        
        print(f"\n{i}. Original: {example}")
        print(f"   Cleaned: {cleaned if cleaned else 'REJECTED'}")
        print(f"   Sub-Components: {sub_components}")
        
        if cleaned:
            print(f"   ✅ ACCEPTED as machine")
        else:
            print(f"   ❌ REJECTED as noise")
    
    # Test the complete extraction logic
    print("\n🎯 Complete Extraction Test:")
    mock_products = [
        {
            "metadata": {"Title": "30L Chocolate Tempering Machine"},
            "text": "30L Chocolate Tempering Machine with Motor 5HP and Control Panel",
            "tables": [],
            "images": []
        },
        {
            "metadata": {"Title": "CJB25C Chocolate Delivery Pump"},
            "text": "CJB25C Chocolate Delivery Pump with 500kg capacity",
            "tables": [],
            "images": []
        }
    ]
    
    # Simulate the extraction logic
    machine_names = set()
    sub_names = set()
    
    for product in mock_products:
        metadata = product.get("metadata", {})
        raw_text = product.get("text", "")
        
        # Extract from metadata
        for key in ["Title", "Product name", "Related machine"]:
            if key in metadata:
                name = str(metadata[key]).strip()
                cleaned_name = clean_machine_name(name)
                if cleaned_name:
                    machine_names.add(cleaned_name)
                    sub_components = extract_sub_components(cleaned_name)
                    sub_names.update(sub_components)
        
        # Extract from text
        for line in raw_text.splitlines():
            line = line.strip()
            if len(line) >= 4:
                cleaned_line = clean_machine_name(line)
                if cleaned_line:
                    machine_names.add(cleaned_line)
                    sub_components = extract_sub_components(cleaned_line)
                    sub_names.update(sub_components)
    
    print(f"\n🔧 Full Machines Found ({len(machine_names)}):")
    for machine in sorted(machine_names):
        print(f"   - {machine}")
    
    print(f"\n⚙️ Sub-Components Found ({len(sub_names)}):")
    for sub_name in sorted(sub_names):
        print(f"   - {sub_name}")

if __name__ == "__main__":
    test_problematic_examples() 