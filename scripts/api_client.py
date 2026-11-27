"""Exemple de client de l'API CyberRAG : ce que ferait une autre application.

Prérequis : le serveur tourne (uvicorn api.main:app --port 8000)
Usage :
    python scripts/api_client.py "Que faire en cas de rançongiciel ?"
    python scripts/api_client.py --search "À quoi sert le code IMEI ?"
"""

import sys

import httpx

API_URL = "http://localhost:8000"


def main() -> None:
    args = sys.argv[1:]
    route = "/search" if args[:1] == ["--search"] else "/ask"
    question = " ".join(a for a in args if a != "--search") or "Que faire en cas de rançongiciel ?"

    # httpx encode le JSON en UTF-8 : les accents passent sans problème.
    # timeout=300 : une génération sur processeur peut prendre 1 à 2 minutes.
    r = httpx.post(f"{API_URL}{route}", json={"question": question}, timeout=300)
    print(f"HTTP {r.status_code}")
    if r.status_code != 200:
        print(r.json())
        return
    data = r.json()

    print(f"❓ {data['question']}\n")
    if route == "/ask":
        print(data["answer"])
        print(f"\n🎯 score {data['best_score']} | refusée : {data['refused']} | "
              f"recherche {data['retrieval_seconds']} s | génération {data['generation_seconds']} s")
    else:
        print(f"⏱ {data['seconds']} s")
    for s in data["sources"]:
        print(f"  [{s['number']}] {s['title']}, page {s['page']}\n      « {s['excerpt'][:120]}… »")


if __name__ == "__main__":
    main()
