import json

# Load first file
with open('merged.json', 'r') as f1:
    data1 = json.load(f1)

# Load second file
with open('users_50_custom.json', 'r') as f2:
    data2 = json.load(f2)

# Merge the data
merged_data = data1 + data2

# Save to a new file
with open('Entirefile.json', 'w') as out:
    json.dump(merged_data, out, indent=4)
