from document_processing import extract_products_from_docx, extract_machine_names_from_products
import mysql.connector

def map_product_to_db(product, industry_type_id=None):
    # Example mapping for Product table
    metadata = product.get("metadata", {}) if isinstance(product.get("metadata", {}), dict) else {}
    name = metadata.get("Title") or metadata.get("Product Name")
    description = metadata.get("Description") or product.get("text", "")
    image_url = product["images"][0]["path"] if product.get("images") else None
    return {
        "industry_type_id": industry_type_id,
        "name": name,
        "description": description,
        "image_url": image_url
    }

def insert_product(cursor, product_dict):
    cursor.execute("""
        INSERT INTO Product (industry_type_id, name, description, image_url)
        VALUES (%s, %s, %s, %s)
    """, (product_dict["industry_type_id"], product_dict["name"], product_dict["description"], product_dict["image_url"]))

def process_docx_and_insert(docx_path, db_config, industry_type_id=None):
    products = extract_products_from_docx(docx_path)
    conn = mysql.connector.connect(**db_config)
    cursor = conn.cursor()
    for product in products:
        prod_dict = map_product_to_db(product, industry_type_id)
        insert_product(cursor, prod_dict)
    conn.commit()
    cursor.close()
    conn.close()

# Usage example:
db_config = {
    "host": "localhost",
    "user": "youruser",
    "password": "yourpass",
    "database": "yourdb"
}
docx_path = "your_docx_file.docx"
process_docx_and_insert(docx_path, db_config, industry_type_id=1)