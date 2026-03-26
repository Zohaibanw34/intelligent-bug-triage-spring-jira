from pymongo import MongoClient
import pandas as pd
from tqdm import tqdm
import json
import re
import os
from datetime import datetime

# ====================== CONFIG ======================
DB_NAME = "JiraDataset"
COLLECTION_NAME = "JiraReposAnon.Spring"
MIN_ISSUES_PER_ASSIGNEE = 50          # exactly as in your synopsis
OUTPUT_RAW = "spring_bug_triage_raw.csv"
OUTPUT_CLEAN = "spring_bug_triage_clean.csv"
OUTPUT_STATS = "assignee_distribution.json"
# ===================================================

client = MongoClient("mongodb://localhost:27017/")
db = client[DB_NAME]
collection = db[COLLECTION_NAME]

print(f"Connected to {DB_NAME}.{COLLECTION_NAME}")
total_issues = collection.count_documents({})
print(f"Total issues in Spring collection: {total_issues:,}")

data = []

print("Extracting issues... (this will take 3-8 minutes)")

cursor = collection.find({}, batch_size=1000)
for doc in tqdm(cursor, total=total_issues):
    fields = doc.get('fields', {})
    
    # --- Core fields ---
    summary = fields.get('summary')
    description = fields.get('description')
    
    # Handle description (sometimes dict in Jira, but here it's string)
    if isinstance(description, dict):
        # Fallback: extract text if it's Atlassian Document Format
        description = description.get('content', [{}])[0].get('text', '') if description.get('content') else ''
    elif not isinstance(description, str):
        description = str(description) if description else ''
    
    # Assignee (target variable) - use 'key' (anonymized UUID)
    assignee_obj = fields.get('assignee')
    assignee_key = None
    if isinstance(assignee_obj, dict):
        assignee_key = assignee_obj.get('key') or assignee_obj.get('name')
    
    created_str = fields.get('created')
    created_date = None
    if created_str:
        try:
            created_date = datetime.fromisoformat(created_str.replace('Z', '+00:00'))
        except:
            pass
    
    # Metadata
    components = [c.get('name') for c in fields.get('components', []) if isinstance(c, dict) and c.get('name')]
    labels = fields.get('labels', []) if isinstance(fields.get('labels'), list) else []
    issuetype = (fields.get('issuetype') or {}).get('name')
    priority = (fields.get('priority') or {}).get('name')
    
    # Only keep issues that have an assignee (valid for triage)
    if assignee_key and summary and description:
        data.append({
            'issue_key': doc.get('key'),
            'summary': summary,
            'description': description,
            'assignee_key': assignee_key,          # ← This is our prediction target
            'created': created_date,
            'components': json.dumps(components),
            'labels': json.dumps(labels),
            'issuetype': issuetype,
            'priority': priority
        })

print(f"\nExtracted {len(data):,} issues with valid assignee.")

# Convert to DataFrame
df = pd.DataFrame(data)

# --- Save raw data ---
df.to_csv(OUTPUT_RAW, index=False)
print(f"Raw data saved -> {OUTPUT_RAW} ({len(df):,} rows)")

# --- Filter assignees with ≥50 issues ---
assignee_counts = df['assignee_key'].value_counts()
valid_assignees = assignee_counts[assignee_counts >= MIN_ISSUES_PER_ASSIGNEE].index.tolist()

df_clean = df[df['assignee_key'].isin(valid_assignees)].copy()

print(f"After filtering (>={MIN_ISSUES_PER_ASSIGNEE} issues per assignee): {len(df_clean):,} issues")
print(f"Number of unique assignees: {df_clean['assignee_key'].nunique()}")

# Save clean dataset
df_clean.to_csv(OUTPUT_CLEAN, index=False)
print(f"Clean dataset saved -> {OUTPUT_CLEAN} (ready for modeling)")

# Save stats
stats = {
    "total_issues_extracted": len(df),
    "total_issues_after_filter": len(df_clean),
    "unique_assignees": int(df_clean['assignee_key'].nunique()),
    "min_issues_per_assignee": MIN_ISSUES_PER_ASSIGNEE,
    "temporal_range": {
        "oldest": str(df_clean['created'].min()) if not df_clean.empty else None,
        "newest": str(df_clean['created'].max()) if not df_clean.empty else None
    }
}

with open(OUTPUT_STATS, 'w') as f:
    json.dump(stats, f, indent=2, default=str)

print(f"Stats saved -> {OUTPUT_STATS}")
print("\nPhase 1 (Data Preparation) COMPLETE!")
print("Next step: Classical ML models (TF-IDF + XGBoost etc.)")