import os

# Must be set before `app` is imported: keys are read once at startup.
os.environ["API_KEYS"] = "test-key,second-key"

AUTH = {"Authorization": "Bearer test-key"}
