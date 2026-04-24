import urllib.request
import json

prompt = "Erkläre mir kurz, was eine venv ist."

data = {
    "model": "llama3",
    "prompt": prompt,
    "stream": False
}

req = urllib.request.Request(
    "http://localhost:11434/api/generate",
    data=json.dumps(data).encode("utf-8"),
    headers={"Content-Type": "application/json"}
)

response = urllib.request.urlopen(req)
result = json.loads(response.read().decode("utf-8"))

print(result["response"])