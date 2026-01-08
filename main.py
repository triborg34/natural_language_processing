from pipeline import run_pipeline

if __name__ == "__main__":
    tweets = [
        {"id": 1, "text": "Bitcoin hits new ATH", "timestamp": "2026-01-07 10:00"},
        {"id": 2, "text": "BTC price correction coming?", "timestamp": "2026-01-07 11:00"},
        {"id": 3, "text": "ETH gas fees are insane", "timestamp": "2026-01-07 11:10"},
        {"id": 4, "text": "Presidential election debate tonight", "timestamp": "2026-01-07 10:20"},
    ]

    result = run_pipeline(tweets)

    print(result["data"][["text", "CRT_ID", "SUB_ID"]])
    print("\nCRT KEYWORDS:", result["crt_keywords"])
    print("\nTRENDS:", result["trends"])
