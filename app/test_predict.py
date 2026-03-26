import requests
from datetime import date, timedelta

base = date(2025, 3, 29)
history = [
    {"date": str(base + timedelta(days=i)), "day_usage": 10.0}
    for i in range(393)
]

response = requests.post("http://127.0.0.1:8000/predict/stream", json={
    "consumer_id": "MT_001",
    "history": history,
    "horizon": 7
})

print(response.status_code)
print(response.text)