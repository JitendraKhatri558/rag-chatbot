"""
Utility functions for structured JSON extraction and schema mapping
from industrial machinery documents (e.g., Alibaba product listings).
"""
import json
import re
import logging
import jsonschema
from typing import Dict, Any, List, Optional
from copy import deepcopy

# Configure logging
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)


def extract_number(text: str) -> float:
    """Extract first number from string."""
    match = re.search(r"(\d+\.?\d*)", str(text))
    return float(match.group(1)) if match else 0.0


def clean_text(text: str) -> str:
    """Clean and strip text."""
    return re.sub(r'\s+', ' ', str(text).strip())


# --- DEFAULT SCHEMA ---
DEFAULT_FULL_SCHEMA_BASE = {
    "IndustryType": {"id": 1, "name": "", "description": ""},
    "PlantCapacity": {"id": 1, "industry_type_id": 1, "capacity_label": "", "description": ""},
    "ProcessFlow": [],
    "Product": {"id": 1, "industry_type_id": 1, "name": "", "description": "", "image_url": ""},
    "ProductRecipe": [],
    "Machine": [],
    "Manufacturer": {
        "id": 1,
        "name": "",
        "country": "",
        "website": "",
        "email": "",
        "phone": "",
        "address": "",
        "logo_url": ""
    },
    "MachineManufacturerMap": []
}

DEFAULT_FULL_SCHEMA = deepcopy(DEFAULT_FULL_SCHEMA_BASE)
DEFAULT_FULL_SCHEMA.update({
    "Inquiry": {
        "id": None,
        "machine_id": None,
        "user_name": "",
        "user_email": "",
        "user_phone": "",
        "user_message": "",
        "inquiry_status": "",
        "timestamp": ""
    },
    "User": {
        "id": None,
        "name": "",
        "email": "",
        "password_hash": "",
        "role": "",
        "industry_focus": "",
        "created_at": ""
    },
    "SearchHistory": {
        "id": None,
        "user_id": None,
        "search_term": "",
        "filters_applied": "",
        "timestamp": ""
    },
    "ComparisonList": {
        "id": None,
        "user_id": None,
        "machine_id": None
    },
    "AIRecommendations": {
        "id": None,
        "user_id": None,
        "industry_type_id": None,
        "input_params": "",
        "recommended_machine_ids": "",
        "timestamp": ""
    }
})


# --- JSON SCHEMA FOR VALIDATION ---
MACHINE_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "IndustryType": {
            "type": "object",
            "properties": {
                "id": {"type": ["integer", "null"]},
                "name": {"type": "string"},
                "description": {"type": "string"}
            },
            "required": ["id", "name"]
        },
        "PlantCapacity": {
            "type": "object",
            "properties": {
                "id": {"type": ["integer", "null"]},
                "industry_type_id": {"type": ["integer", "null"]},
                "capacity_label": {"type": "string"},
                "description": {"type": "string"}
            },
            "required": ["id", "capacity_label"]
        },
        "ProcessFlow": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": ["integer", "null"]},
                    "plant_capacity_id": {"type": ["integer", "null"]},
                    "step_number": {"type": ["integer", "null"]},
                    "step_name": {"type": "string"},
                    "description": {"type": "string"}
                },
                "required": ["id", "step_name"]
            }
        },
        "Product": {
            "type": "object",
            "properties": {
                "id": {"type": ["integer", "null"]},
                "industry_type_id": {"type": ["integer", "null"]},
                "name": {"type": "string"},
                "description": {"type": "string"},
                "image_url": {"type": "string"}
            },
            "required": ["id", "name", "image_url"]
        },
        "ProductRecipe": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": ["integer", "null"]},
                    "product_id": {"type": ["integer", "null"]},
                    "step_number": {"type": ["integer", "null"]},
                    "ingredient": {"type": "string"},
                    "quantity": {"type": "string"},
                    "unit": {"type": "string"},
                    "process_flow_step_id": {"type": ["integer", "null"]}
                },
                "required": ["id", "ingredient"]
            }
        },
        "Machine": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": ["integer", "null"]},
                    "process_flow_id": {"type": ["integer", "null"]},
                    "industry_type_id": {"type": ["integer", "null"]},
                    "name": {"type": "string"},
                    "type": {"type": "string"},
                    "model_number": {"type": "string"},
                    "output_capacity_kg_hr": {"type": ["number", "null"]},
                    "power_kw": {"type": ["number", "null"]},
                    "dimensions_mm": {"type": "string"},
                    "weight_kg": {"type": ["number", "null"]},
                    "automation_level": {"type": "string"},
                    "price_usd": {"type": ["number", "null"]},
                    "material": {"type": "string"},
                    "control_type": {"type": "string"},
                    "image_url": {"type": "string"},
                    "video_url": {"type": "string"},
                    "spec_sheet_pdf_url": {"type": "string"},
                    "description": {"type": "string"}
                },
                "required": ["id", "name"]
            }
        },
        "Manufacturer": {
            "type": "object",
            "properties": {
                "id": {"type": ["integer", "null"]},
                "name": {"type": "string"},
                "country": {"type": "string"},
                "website": {"type": "string"},
                "email": {"type": "string"},
                "phone": {"type": "string"},
                "address": {"type": "string"},
                "logo_url": {"type": "string"}
            },
            "required": ["id", "name"]
        }
    },
    "required": ["IndustryType", "PlantCapacity", "ProcessFlow", "Product", "ProductRecipe", "Machine", "Manufacturer"]
}


def validate_reversejson_structure(json_data: Dict) -> (bool, str):
    """
    Validates a JSON object against the machine schema.
    Returns (is_valid, error_message)
    """
    try:
        jsonschema.validate(instance=json_data, schema=MACHINE_JSON_SCHEMA)
        return True, ""
    except jsonschema.exceptions.ValidationError as e:
        return False, str(e)


# --- HELPER FUNCTIONS ---
def get_metadata_value(metadata: Dict, candidates: List[str]) -> str:
    """
    Retrieve value from metadata using case-insensitive key matching.
    """
    if not isinstance(metadata, dict):
        return ""
    for key in metadata:
        key_str = str(key).lower()
        if any(candidate.lower() in key_str for candidate in candidates):
            value = metadata[key]
            return str(value).strip() if value is not None else ""
    return ""


def extract_process_flow_from_table(table) -> List[Dict]:
    """Extract process steps from a table."""
    flow = []
    headers = []
    rows = []

    if isinstance(table, list) and len(table) > 0 and isinstance(table[0], dict):
        headers = list(table[0].keys())
        rows = table
    elif isinstance(table, dict):
        headers = list(table.keys())
        rows = [table]

    step_cols = [h for h in headers if "step" in h.lower() or "process" in h.lower()]
    desc_cols = [h for h in headers if "desc" in h.lower() or "function" in h.lower()]

    if not step_cols:
        return []

    for idx, row in enumerate(rows):
        step_name = ""
        for col in step_cols:
            if row.get(col):
                step_name = clean_text(row[col])
                break
        if not step_name:
            continue
        description = ""
        for col in desc_cols:
            if row.get(col):
                description = clean_text(row[col])
                break
        flow.append({
            "id": idx + 1,
            "plant_capacity_id": 1,
            "step_number": idx + 1,
            "step_name": step_name,
            "description": description
        })
    return flow


def extract_recipe_from_table(table) -> List[Dict]:
    """Extract recipe from a table."""
    recipe = []
    if isinstance(table, dict):
        table = [table]
    if not isinstance(table, list):
        return []

    for idx, row in enumerate(table):
        if not isinstance(row, dict):
            continue
        ingredient = get_metadata_value(row, ["ingredient", "material", "component"])
        if not ingredient:
            continue
        quantity = get_metadata_value(row, ["quantity", "amount"])
        unit = get_metadata_value(row, ["unit", "uom"])
        recipe.append({
            "id": idx + 1,
            "product_id": 1,
            "step_number": idx + 1,
            "ingredient": ingredient,
            "quantity": quantity,
            "unit": unit,
            "process_flow_step_id": None
        })
    return recipe


def extract_machines_from_table(table) -> List[Dict]:
    """Extract machines from a table."""
    machines = []
    if isinstance(table, dict):
        table = [table]
    if not isinstance(table, list) or len(table) == 0:
        return []

    first_row = table[0]
    if isinstance(first_row, dict):
        keys = [k.lower() for k in first_row.keys()]
        if any(k in keys for k in ["model", "capacity", "voltage", "power", "weight", "condition"]):
            name = get_metadata_value(table[0], ["Title", "Product", "Machine", "Item"])
            if not name:
                first_key = next(iter(first_row.keys()), "")
                if "machine" in first_key.lower() or "model" not in first_key.lower():
                    name = clean_text(first_key)
            if not name:
                name = "Unknown Machine"

            model = get_metadata_value(table[0], ["Model", "Model Number"])
            capacity = extract_number(get_metadata_value(table[0], ["Capacity", "Output"]))
            power = extract_number(get_metadata_value(table[0], ["Power", "Power (kw)", "kw"]))
            dimensions = get_metadata_value(table[0], ["Dimension", "Size", "Dimensions (mm)"])
            weight = extract_number(get_metadata_value(table[0], ["Weight", "Weight (kg)"]))
            automation = get_metadata_value(table[0], ["Automation", "Automation Level"])
            material = get_metadata_value(table[0], ["Material", "Construction"])

            machines.append({
                "id": 1,
                "process_flow_id": None,
                "industry_type_id": 1,
                "name": name,
                "type": "",
                "model_number": model,
                "output_capacity_kg_hr": capacity,
                "power_kw": power,
                "dimensions_mm": dimensions or "",
                "weight_kg": weight,
                "automation_level": automation,
                "price_usd": None,
                "material": material,
                "control_type": "",
                "image_url": "",
                "video_url": "",
                "spec_sheet_pdf_url": "",
                "description": f"{name} with {model} model, {capacity} kg/hr capacity"
            })
            return machines

        name_cols = [k for k in first_row.keys() if "name" in k.lower() or "machine" in k.lower()]
        model_cols = [k for k in first_row.keys() if "model" in k.lower()]
        capacity_cols = [k for k in first_row.keys() if "capacity" in k.lower() or "output" in k.lower()]

        if not name_cols:
            return []

        for idx, row in enumerate(table):
            if not isinstance(row, dict):
                continue
            name = ""
            for col in name_cols:
                if row.get(col):
                    name = clean_text(row[col])
                    break
            if not name or any(x in name.lower() for x in ["model", "spec", "parameter", "key", "attribute", "item"]):
                continue

            model = ""
            for col in model_cols:
                if row.get(col):
                    model = clean_text(row[col])
                    break

            machines.append({
                "id": len(machines) + 1,
                "process_flow_id": None,
                "industry_type_id": 1,
                "name": name,
                "type": "",
                "model_number": model,
                "output_capacity_kg_hr": extract_number(get_metadata_value(row, capacity_cols)),
                "power_kw": extract_number(get_metadata_value(row, ["power", "kw"])),
                "dimensions_mm": get_metadata_value(row, ["dimension", "size"]),
                "weight_kg": extract_number(get_metadata_value(row, ["weight"])),
                "automation_level": get_metadata_value(row, ["automation", "level"]),
                "price_usd": None,
                "material": "",
                "control_type": "",
                "image_url": "",
                "video_url": "",
                "spec_sheet_pdf_url": "",
                "description": f"{name} model {model}"
            })
    return machines


# --- MAIN MAPPING FUNCTION ---
def map_document_to_full_schema(product: Dict, user_query: Optional[str] = None) -> Dict:
    """
    Map a product/document dict to the full relational schema.
    Always includes the original text as 'text'.
    Ensures all fields are present and correctly typed.
    """
    result = deepcopy(DEFAULT_FULL_SCHEMA)
    try:
        if not isinstance(product, dict):
            logger.warning("Invalid product: not a dict")
            return result

        metadata = product.get("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}

        raw_text = product.get("text", "")
        images = product.get("images", [])
        tables = product.get("tables", [])

        result['text'] = raw_text

        # --- IndustryType ---
        result["IndustryType"]["name"] = get_metadata_value(metadata, ["Industry", "Category"]) or "Chocolate"
        result["IndustryType"]["description"] = (
            "Production of chocolate from cocoa beans, including melting, refining, conching, tempering, and molding."
        )

        # --- PlantCapacity ---
        capacity_label = get_metadata_value(metadata, ["Capacity", "Output", "machinery capacity"])
        if not capacity_label:
            match = re.search(r"([0-9]+-[0-9]+\s*kg/hr|High Productivity)", raw_text)
            capacity_label = match.group(1) if match else "150-300 kg/hr"
        result["PlantCapacity"]["capacity_label"] = capacity_label
        result["PlantCapacity"]["description"] = "High-capacity chocolate production line suitable for commercial factories."
        result["PlantCapacity"]["id"] = 1
        result["PlantCapacity"]["industry_type_id"] = 1
        result["IndustryType"]["id"] = 1

        # --- Product ---
        product_name = get_metadata_value(metadata, ["Product Name", "Name of machine", "Title"])
        if not product_name:
            lines = [l.strip() for l in raw_text.splitlines() if len(l.strip()) > 10 and l[0].isupper()]
            for line in lines:
                if any(kw in line.lower() for kw in ["machine", "line", "system"]):
                    product_name = line
                    break
        result["Product"]["name"] = product_name or "Chocolate"
        result["Product"]["description"] = (
            get_metadata_value(metadata, ["Product Description", "Function"]) or
            "Smooth chocolate made from cocoa, sugar, and milk"
        )
        result["Product"]["id"] = 1
        result["Product"]["industry_type_id"] = 1
        if images:
            img = images[0]
            result["Product"]["image_url"] = img if isinstance(img, str) else img.get("path", "")

        # --- ProcessFlow ---
        process_flow = []
        for table in tables:
            steps = extract_process_flow_from_table(table)
            if steps:
                process_flow = steps
                break
        if not process_flow:
            flow_match = re.search(r"feeding\s*→[^.]+?", raw_text, re.IGNORECASE)
            if flow_match:
                steps = re.split(r"\s*→\s*", flow_match.group(0))
                for i, step in enumerate(steps):
                    step_clean = re.sub(r'^\d+\s*|\s*\d+$', '', step.strip())
                    step_clean = re.sub(r'[^a-zA-Z\s]', '', step_clean)
                    step_clean = step_clean.strip().title()
                    if step_clean:
                        process_flow.append({
                            "id": i + 1,
                            "plant_capacity_id": 1,
                            "step_number": i + 1,
                            "step_name": step_clean,
                            "description": f"Step {i + 1} in chocolate production"
                        })
        for i, step in enumerate(process_flow):
            step["id"] = i + 1
            step["plant_capacity_id"] = 1
            step["step_number"] = i + 1
        result["ProcessFlow"] = process_flow

        # --- ProductRecipe ---
        recipe = []
        for table in tables:
            items = extract_recipe_from_table(table)
            if items:
                recipe = items
                break
        if not recipe and ("cocoa mass" in raw_text.lower() or "chocolate" in raw_text.lower()):
            ingredients = [
                ("Cocoa Mass", "35", "kg"),
                ("Cocoa Butter", "10", "kg"),
                ("Sugar", "40", "kg"),
                ("Milk Powder", "15", "kg"),
                ("Lecithin", "1", "kg")
            ]
            for i, (ing, qty, unit) in enumerate(ingredients):
                recipe.append({
                    "id": i + 1,
                    "product_id": 1,
                    "step_number": 1,
                    "ingredient": ing,
                    "quantity": qty,
                    "unit": unit,
                    "process_flow_step_id": 1
                })
        result["ProductRecipe"] = recipe

        # --- Machine ---
        machines = []
        for table in tables:
            detected = extract_machines_from_table(table)
            if detected:
                machines = detected
                break
        if not machines:
            main_machine = {
                "id": 1,
                "process_flow_id": 5,
                "industry_type_id": 1,
                "name": result["Product"]["name"],
                "type": "Tempering",
                "model_number": get_metadata_value(metadata, ["Model", "Model Number"]),
                "output_capacity_kg_hr": extract_number(get_metadata_value(metadata, ["Capacity"])) or 250,
                "power_kw": extract_number(get_metadata_value(metadata, ["Power", "kw"])) or 1.95,
                "dimensions_mm": get_metadata_value(metadata, ["Dimension", "Size"]) or "4545*760*1735",
                "weight_kg": extract_number(get_metadata_value(metadata, ["Weight"])) or 480,
                "automation_level": "Fully Auto",
                "price_usd": None,
                "material": "304 Stainless Steel",
                "control_type": "Automatic Control",
                "image_url": result["Product"]["image_url"],
                "video_url": "",
                "spec_sheet_pdf_url": "",
                "description": "Vertical tempering machine with auger and refrigeration unit"
            }
            machines = [main_machine]
        for i, m in enumerate(machines):
            m["id"] = i + 1
        result["Machine"] = machines

        # --- Manufacturer ---
        manufacturer_name = get_metadata_value(metadata, ["Manufacturer", "Company", "Supplier"]) or "Shanghai Papa Industrial Co., Ltd."
        country = get_metadata_value(metadata, ["Country", "Origin"]) or "China"
        website = get_metadata_value(metadata, ["Website", "URL"]) or "https://www.alibaba.com"
        address = f"{get_metadata_value(metadata, ['place of origin'])}, {country}" if get_metadata_value(metadata, ['place of origin']) else country

        result["Manufacturer"] = {
            "id": 1,
            "name": manufacturer_name,
            "country": country,
            "website": website,
            "email": "",
            "phone": "",
            "address": address,
            "logo_url": ""
        }

        # --- MachineManufacturerMap ---
        result["MachineManufacturerMap"] = []
        for machine in result["Machine"]:
            result["MachineManufacturerMap"].append({
                "id": machine["id"],
                "machine_id": machine["id"],
                "manufacturer_id": 1
            })

        return result

    except Exception as e:
        logger.warning(f"map_document_to_full_schema: error extracting schema: {e}")
        return result


def validate_json_against_context(json_data: dict, context: str) -> dict:
    """
    Validate JSON output against the retrieved context to prevent hallucination.
    Replace fabricated values with actual context values or null.
    """
    context_lower = context.lower()

    def extract_from_context(field_name: str, possible_patterns: list) -> str:
        for pattern in possible_patterns:
            match = re.search(pattern, context, re.IGNORECASE)
            if match:
                return match.group(1).strip()
        return ""

    def validate_field(value: str, validation_patterns: list) -> str:
        if not value or value in ["", "null", None]:
            return ""
        value_lower = str(value).lower()
        for pattern in validation_patterns:
            if re.search(pattern.format(re.escape(value_lower)), context_lower):
                return value
        return ""

    validated_json = json_data.copy()

    if "Manufacturer" in validated_json:
        manufacturer = validated_json["Manufacturer"]
        company_patterns = [
            r"company:\s*([^,\n]+)",
            r"manufacturer:\s*([^,\n]+)",
            r"supplier:\s*([^,\n]+)",
            r"([A-Za-z\s]+(?:Co\.|Ltd\.|Inc\.|Corporation)[^,\n]*)"
        ]
        actual_company = extract_from_context("company", company_patterns)
        if actual_company:
            manufacturer["name"] = actual_company

        country_patterns = [
            r"country:\s*([A-Z]{2,3}|[A-Za-z\s]+)",
            r"place of origin:\s*([^,\n]+)",
            r"origin:\s*([^,\n]+)"
        ]
        actual_country = extract_from_context("country", country_patterns)
        if actual_country:
            manufacturer["country"] = actual_country

        manufacturer["website"] = validate_field(manufacturer.get("website", ""), [r"{}"])
        manufacturer["email"] = validate_field(manufacturer.get("email", ""), [r"{}"])
        manufacturer["phone"] = validate_field(manufacturer.get("phone", ""), [r"{}"])

    if "Machine" in validated_json:
        for machine in validated_json["Machine"]:
            name_patterns = [
                r"title:\s*([^,\n]+)",
                r"product name:\s*([^,\n]+)",
                r"name of machine:\s*([^,\n]+)"
            ]
            actual_name = extract_from_context("machine_name", name_patterns)
            if actual_name:
                machine["name"] = actual_name

            capacity_patterns = [r"capacity:\s*(\d+[^,\n]*)", r"(\d+\s*kg/h)"]
            actual_capacity = extract_from_context("capacity", capacity_patterns)
            if actual_capacity:
                capacity_num = re.search(r"(\d+)", actual_capacity)
                if capacity_num:
                    machine["output_capacity_kg_hr"] = int(capacity_num.group(1))

            power_patterns = [r"power:\s*([0-9.]+\s*kw)", r"([0-9.]+kw)"]
            actual_power = extract_from_context("power", power_patterns)
            if actual_power:
                power_num = re.search(r"([0-9.]+)", actual_power)
                if power_num:
                    machine["power_kw"] = float(power_num.group(1))

            model_patterns = [r"model:\s*([A-Za-z0-9\-]+)", r"model number:\s*([A-Za-z0-9\-]+)"]
            actual_model = extract_from_context("model", model_patterns)
            if actual_model:
                machine["model_number"] = actual_model
            else:
                machine["model_number"] = ""

    return validated_json


def extract_and_validate_json(response: Any) -> Dict:
    """
    Enhanced JSON extraction with fallback strategies.
    """
    try:
        if isinstance(response, dict):
            return normalize_keys(response, preserve_schema_keys=True)

        if not isinstance(response, str):
            response = str(response)

        text = response.strip()

        prefixes = [
            "Answer:", "JSON:", "Here is the JSON:", "```json", "```",
            "Based on the context", "The JSON output is:"
        ]
        for prefix in prefixes:
            if text.lower().startswith(prefix.lower()):
                text = text[len(prefix):].strip()
                break

        text = text.rstrip("` \n\r\t")

        start = text.find('{')
        end = text.rfind('}') + 1
        if start == -1 or end == 0:
            start = text.find('[')
            end = text.rfind(']') + 1
            if start == -1 or end == 0:
                return {"error": "No JSON object or array found", "raw": text[:500]}

        json_candidate = text[start:end]

        try:
            parsed = json.loads(json_candidate)
        except json.JSONDecodeError:
            parsed = repair_incomplete_json(json_candidate)
            if "error" in parsed:
                return parsed

        if isinstance(parsed, dict):
            parsed = normalize_keys(parsed, preserve_schema_keys=True)

        return parsed

    except Exception as e:
        return {"error": f"JSON extraction failed: {str(e)}", "raw": str(response)[:500]}


def repair_incomplete_json(incomplete_json: str) -> Dict:
    """
    Attempt to repair broken JSON using multiple strategies.
    """
    strategies = []

    def balance_braces(text):
        open_b = text.count('{') - text.count('}')
        close_b = text.count('}') - text.count('{')
        open_a = text.count('[') - text.count(']')
        close_a = text.count(']') - text.count('[')
        repaired = text
        if open_b > 0:
            repaired += '}' * open_b
        if open_a > 0:
            repaired += ']' * open_a
        return repaired

    strategies.append(("balanced", balance_braces(incomplete_json)))
    fixed_commas = re.sub(r',(\s*[}\]])', r'\1', incomplete_json)
    strategies.append(("fixed_commas", balance_braces(fixed_commas)))

    if incomplete_json.strip().startswith('{'):
        strategies.append(("wrapped", f"[{incomplete_json}]"))

    for label, candidate in strategies:
        try:
            result = json.loads(candidate)
            print(f"✅ JSON repaired using '{label}' strategy")
            return result
        except:
            continue

    return {"error": "Could not repair JSON", "raw": incomplete_json[:200]}


def normalize_keys(data: Any, preserve_schema_keys: bool = True) -> Any:
    """
    Recursively normalize dictionary keys.
    Preserves top-level PascalCase schema keys if preserve_schema_keys=True.
    """
    SCHEMA_KEYS = {
        "IndustryType", "PlantCapacity", "ProcessFlow", "Product",
        "ProductRecipe", "Machine", "Manufacturer", "MachineManufacturerMap"
    }

    if isinstance(data, dict):
        normalized = {}
        for k, v in data.items():
            new_key = k
            if isinstance(k, str):
                k_clean = k.strip()
                if preserve_schema_keys and k_clean in SCHEMA_KEYS:
                    new_key = k_clean
                else:
                    new_key = re.sub(r'[\s\-()/:]+', '_', k_clean.lower())
                    new_key = re.sub(r'_+', '_', new_key).strip('_')
                    if not new_key:
                        new_key = "unknown_field"
            normalized[new_key] = normalize_keys(v, False)
        return normalized
    elif isinstance(data, list):
        return [normalize_keys(item, False) for item in data]
    else:
        return data


def merge_with_default(parsed_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Pass through parsed data as-is. No merging with defaults.
    The LLM should generate complete JSON per prompt.
    """
    if not isinstance(parsed_data, dict):
        print("⚠️ Invalid JSON structure. Returning error object.")
        return {
            "error": "Invalid JSON structure",
            "raw": str(parsed_data)[:500]
        }

    if "_processing_metadata" not in parsed_data:
        parsed_data["_processing_metadata"] = {}
    meta = parsed_data["_processing_metadata"]
    meta["merge_strategy"] = "passthrough"
    meta["schema_compliance"] = "LLM-generated-complete"

    return parsed_data


def fix_product_recipe(data):
    """Ensure ProductRecipe is a list."""
    if 'ProductRecipe' in data:
        if not isinstance(data['ProductRecipe'], list):
            data['ProductRecipe'] = []
    return data


# --- VALIDATION ALIAS ---
validate_json_structure = validate_reversejson_structure