from pinecone import Pinecone

# Replace with your actual API key
api_key = "pcsk_aFSb4_R9GsLYBpMX3geJjybv8xkqQYfvMe8u6bpt8J9uXDpgn8r3xD8QmGgNTQeLsmDpz"

# Initialize Pinecone client
pc = Pinecone(api_key=api_key)

# Get list of existing indexes
indexes = pc.list_indexes()

# Print them out
print("📊 Existing Pinecone Indexes:")
for idx in indexes:
    print(f" - {idx}")